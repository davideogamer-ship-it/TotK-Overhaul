#!/usr/bin/env python3
"""Clean-room MIT Nintendo binary format library for TotK-Overhaul.

Supports:
  - ZstdCodec (Zstd + per-game ZsDic.pack.zs dictionary detection & re-compression)
  - SARC (little-endian reader & writer with SFAT hash sorting and payload alignment)
  - BYML v2-v7 (little-endian / big-endian recursive reader)
  - AAMP v2 (complete binary reader & serializer with CRC32 name lookup)
"""

from __future__ import annotations

import compression.zstd as zstd
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# SARC (Little-Endian)
# ---------------------------------------------------------------------------

def sarc_hash(name: str, mult: int = 0x65) -> int:
    h = 0
    for b in name.encode("utf-8"):
        h = (h * mult + b) & 0xFFFFFFFF
    return h


def parse_sarc(data: bytes) -> dict[str, bytes]:
    if len(data) < 20 or data[:4] != b"SARC":
        raise ValueError(f"Not a SARC archive (magic={data[:4]!r})")
    hdr_len, bom, _file_size, data_off, _ver = struct.unpack_from("<HHIII", data, 4)
    if bom != 0xFEFF:
        raise ValueError(f"Unsupported SARC BOM: {bom:#x}")
    sfat_off = hdr_len
    if data[sfat_off : sfat_off + 4] != b"SFAT":
        raise ValueError("Missing SFAT")
    sfat_hdr_len, node_count, _hash_key = struct.unpack_from("<HHI", data, sfat_off + 4)
    nodes_off = sfat_off + sfat_hdr_len
    sfnt_off = nodes_off + node_count * 16
    if data[sfnt_off : sfnt_off + 4] != b"SFNT":
        raise ValueError("Missing SFNT")
    sfnt_hdr_len = struct.unpack_from("<H", data, sfnt_off + 4)[0]
    names_base = sfnt_off + sfnt_hdr_len

    entries: dict[str, bytes] = {}
    for i in range(node_count):
        name_hash, name_attrs, node_begin, node_end = struct.unpack_from(
            "<IIII", data, nodes_off + i * 16
        )
        has_name = (name_attrs >> 24) & 0xFF
        if has_name:
            name_off = (name_attrs & 0xFFFFFF) * 4
            end = data.find(b"\x00", names_base + name_off)
            name = data[names_base + name_off : end].decode("utf-8", errors="replace")
        else:
            name = f"0x{name_hash:08x}"
        entries[name] = data[data_off + node_begin : data_off + node_end]
    return entries


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _entry_alignment(name: str, payload: bytes) -> int:
    if payload[:4] == b"FRES" or name.endswith((".skybin", ".bofx", ".genvres")):
        return 0x1000
    if payload[:4] == b"AAMP":
        return 0x8
    return 0x100


def pack_sarc(entries: dict[str, bytes], hash_mult: int = 0x65) -> bytes:
    """Serialize entries into a little-endian SARC with sorted SFAT hashes."""
    items = sorted(entries.items(), key=lambda kv: sarc_hash(kv[0], hash_mult))

    sfnt_buf = bytearray()
    name_offsets: list[int] = []
    for name, _ in items:
        while len(sfnt_buf) % 4 != 0:
            sfnt_buf.append(0)
        name_offsets.append(len(sfnt_buf) // 4)
        sfnt_buf.extend(name.encode("utf-8"))
        sfnt_buf.append(0)
    while len(sfnt_buf) % 4 != 0:
        sfnt_buf.append(0)

    sarc_hdr_len = 0x14
    sfat_hdr_len = 0x0C
    sfnt_hdr_len = 0x08
    header_end = sarc_hdr_len + sfat_hdr_len + len(items) * 16 + sfnt_hdr_len + len(sfnt_buf)
    data_off = _align_up(header_end, 0x1000)

    data_buf = bytearray()
    sfat_nodes = bytearray()
    for (name, payload), name_off_words in zip(items, name_offsets):
        align = _entry_alignment(name, payload)
        aligned = _align_up(len(data_buf), align)
        if aligned > len(data_buf):
            data_buf.extend(b"\x00" * (aligned - len(data_buf)))
        begin = len(data_buf)
        data_buf.extend(payload)
        end = len(data_buf)
        h = sarc_hash(name, hash_mult)
        attrs = (1 << 24) | (name_off_words & 0xFFFFFF)
        sfat_nodes.extend(struct.pack("<IIII", h, attrs, begin, end))

    file_size = data_off + len(data_buf)
    out = bytearray()
    out.extend(b"SARC")
    out.extend(struct.pack("<HHIII", sarc_hdr_len, 0xFEFF, file_size, data_off, 0x0100))
    out.extend(b"SFAT")
    out.extend(struct.pack("<HHI", sfat_hdr_len, len(items), hash_mult))
    out.extend(sfat_nodes)
    out.extend(b"SFNT")
    out.extend(struct.pack("<HH", sfnt_hdr_len, 0))
    out.extend(sfnt_buf)
    if len(out) < data_off:
        out.extend(b"\x00" * (data_off - len(out)))
    out.extend(data_buf)
    return bytes(out)


# ---------------------------------------------------------------------------
# Zstd + ZsDic Codec
# ---------------------------------------------------------------------------

class ZstdCodec:
    def __init__(self) -> None:
        self.dicts: dict[str, list[tuple[str, int, zstd.ZstdDict]]] = {}

    def load_zsdic_pack(self, domain: str, pack_zs: bytes) -> None:
        raw = zstd.decompress(pack_zs)
        sarc = parse_sarc(raw)
        bucket = self.dicts.setdefault(domain, [])
        for name, content in sarc.items():
            # Standard Zstd dict magic 0xEC30A437 followed by uint32 dict_id
            did = struct.unpack_from("<I", content, 4)[0] if len(content) >= 8 else 0
            bucket.append((name, did, zstd.ZstdDict(content)))

    def decompress(self, data: bytes, domain: str = "") -> tuple[bytes, str | None]:
        """Decompress Zstd data. Returns (decompressed_bytes, dict_name_or_None)."""
        if len(data) < 4 or data[:4] != b"\x28\xb5\x2f\xfd":
            return data, None
        try:
            return zstd.decompress(data), None
        except Exception:
            candidates: list[tuple[str, int, zstd.ZstdDict]] = []
            if domain and domain in self.dicts:
                candidates.extend(self.dicts[domain])
            for dom, items in self.dicts.items():
                if dom != domain:
                    candidates.extend(items)
            for name, _did, d in candidates:
                try:
                    return zstd.decompress(data, zstd_dict=d), name
                except Exception:
                    continue
            raise

    def compress(self, data: bytes, domain: str = "", dict_name: str | None = None, level: int = 12) -> bytes:
        if dict_name and domain in self.dicts:
            for name, _did, d in self.dicts[domain]:
                if name == dict_name:
                    return zstd.compress(data, level=level, zstd_dict=d)
        return zstd.compress(data, level=level)


# ---------------------------------------------------------------------------
# BYML v2-v7 Reader
# ---------------------------------------------------------------------------

def _read_string_table(data: bytes, offset: int, le: bool) -> list[str]:
    if offset == 0:
        return []
    node_type = data[offset]
    if node_type != 0xC2:
        raise ValueError(f"Expected BYML string table 0xC2 at {offset:#x}, got {node_type:#x}")
    count = int.from_bytes(data[offset + 1 : offset + 4], "little" if le else "big")
    fmt = "<I" if le else ">I"
    out: list[str] = []
    for i in range(count):
        rel = struct.unpack_from(fmt, data, offset + 4 + i * 4)[0]
        end = data.find(b"\x00", offset + rel)
        out.append(data[offset + rel : end].decode("utf-8", errors="replace"))
    return out


def parse_byml(data: bytes) -> Any:
    if len(data) < 16 or data[:2] not in (b"YB", b"BY"):
        raise ValueError(f"Not a BYML file (magic={data[:2]!r})")
    le = data[:2] == b"YB"
    endian = "<" if le else ">"
    _ver, hash_off, str_off, root_off = struct.unpack_from(f"{endian}HIII", data, 2)
    hash_table = _read_string_table(data, hash_off, le)
    str_table = _read_string_table(data, str_off, le)

    def read_val(ntype: int, raw_u32: int) -> Any:
        if ntype == 0xA0:  # String
            return str_table[raw_u32] if raw_u32 < len(str_table) else f"<str:{raw_u32}>"
        if ntype == 0xA1:  # Binary
            sz = struct.unpack_from(f"{endian}I", data, raw_u32)[0]
            return data[raw_u32 + 4 : raw_u32 + 4 + sz]
        if ntype == 0xC0:  # Array
            return read_node(raw_u32)
        if ntype == 0xC1:  # Hash / Dict
            return read_node(raw_u32)
        if ntype == 0xD0:  # Bool
            return raw_u32 != 0
        if ntype == 0xD1:  # Int32
            return struct.unpack(f"{endian}i", struct.pack(f"{endian}I", raw_u32))[0]
        if ntype == 0xD2:  # Float32
            return struct.unpack(f"{endian}f", struct.pack(f"{endian}I", raw_u32))[0]
        if ntype == 0xD3:  # UInt32
            return raw_u32
        if ntype == 0xD4:  # Int64
            return struct.unpack_from(f"{endian}q", data, raw_u32)[0]
        if ntype == 0xD5:  # UInt64
            return struct.unpack_from(f"{endian}Q", data, raw_u32)[0]
        if ntype == 0xD6:  # Float64
            return struct.unpack_from(f"{endian}d", data, raw_u32)[0]
        if ntype == 0xFF:  # Null
            return None
        return f"<byml_type:{ntype:#x}:{raw_u32:#x}>"

    def read_node(off: int) -> Any:
        ntype = data[off]
        count = int.from_bytes(data[off + 1 : off + 4], "little" if le else "big")
        if ntype == 0xC0:  # Array
            types = data[off + 4 : off + 4 + count]
            vals_off = _align_up(off + 4 + count, 4)
            arr = []
            for i in range(count):
                raw_u32 = struct.unpack_from(f"{endian}I", data, vals_off + i * 4)[0]
                arr.append(read_val(types[i], raw_u32))
            return arr
        if ntype == 0xC1:  # Dict
            d: dict[str, Any] = {}
            pos = off + 4
            for _ in range(count):
                name_idx = int.from_bytes(data[pos : pos + 3], "little" if le else "big")
                val_type = data[pos + 3]
                raw_u32 = struct.unpack_from(f"{endian}I", data, pos + 4)[0]
                key = hash_table[name_idx] if name_idx < len(hash_table) else f"<key:{name_idx}>"
                d[key] = read_val(val_type, raw_u32)
                pos += 8
            return d
        raise ValueError(f"Unsupported BYML container type {ntype:#x} at {off:#x}")

    return read_node(root_off)


# ---------------------------------------------------------------------------
# AAMP v2 Reader & Writer
# ---------------------------------------------------------------------------

AAMP_BOOL = 0
AAMP_F32 = 1
AAMP_INT = 2
AAMP_VEC2 = 3
AAMP_VEC3 = 4
AAMP_VEC4 = 5
AAMP_COLOR4F = 6
AAMP_STR32 = 7
AAMP_STR64 = 8
AAMP_CURVE1 = 9
AAMP_CURVE2 = 10
AAMP_CURVE3 = 11
AAMP_CURVE4 = 12
AAMP_BUF_INT = 13
AAMP_BUF_F32 = 14
AAMP_STR256 = 15
AAMP_QUAT = 16
AAMP_U32 = 17
AAMP_BUF_U32 = 18
AAMP_BUF_BIN = 19
AAMP_STR_REF = 20

STRING_TYPES = {AAMP_STR32, AAMP_STR64, AAMP_STR256, AAMP_STR_REF}
CURVE_COUNTS = {AAMP_CURVE1: 1, AAMP_CURVE2: 2, AAMP_CURVE3: 3, AAMP_CURVE4: 4}


@dataclass
class AampParam:
    name_hash: int
    ptype: int
    value: Any


@dataclass
class AampObject:
    name_hash: int
    params: list[AampParam] = field(default_factory=list)


@dataclass
class AampList:
    name_hash: int
    lists: list["AampList"] = field(default_factory=list)
    objects: list[AampObject] = field(default_factory=list)


@dataclass
class AampDoc:
    version: int
    flags: int
    pio_version: int
    format_name: str
    root: AampList


def aamp_crc32(name: str) -> int:
    return zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF


def parse_aamp(data: bytes) -> AampDoc:
    if len(data) < 48 or data[:4] != b"AAMP":
        raise ValueError(f"Not an AAMP file (magic={data[:4]!r})")
    (
        version,
        flags,
        _file_size,
        pio_version,
        pio_offset,
        _list_cnt,
        _obj_cnt,
        _param_cnt,
        _data_size,
        _str_size,
        _unk_size,
    ) = struct.unpack_from("<IIIIIIIIIII", data, 4)
    if version != 2:
        raise ValueError(f"Unsupported AAMP version {version}")

    fmt_raw = data[48 : 48 + pio_offset]
    fmt_end = fmt_raw.find(b"\x00")
    format_name = fmt_raw[: fmt_end if fmt_end != -1 else len(fmt_raw)].decode("utf-8", errors="replace")
    root_off = 48 + pio_offset

    def read_param(off: int) -> AampParam:
        name_hash, info = struct.unpack_from("<II", data, off)
        ptype = (info >> 24) & 0xFF
        data_off = off + (info & 0xFFFFFF) * 4

        if ptype == AAMP_BOOL:
            val: Any = struct.unpack_from("<I", data, data_off)[0] != 0
        elif ptype == AAMP_F32:
            val = struct.unpack_from("<f", data, data_off)[0]
        elif ptype == AAMP_INT:
            val = struct.unpack_from("<i", data, data_off)[0]
        elif ptype == AAMP_U32:
            val = struct.unpack_from("<I", data, data_off)[0]
        elif ptype == AAMP_VEC2:
            val = struct.unpack_from("<2f", data, data_off)
        elif ptype == AAMP_VEC3:
            val = struct.unpack_from("<3f", data, data_off)
        elif ptype in (AAMP_VEC4, AAMP_COLOR4F, AAMP_QUAT):
            val = struct.unpack_from("<4f", data, data_off)
        elif ptype in STRING_TYPES:
            end = data.find(b"\x00", data_off)
            val = data[data_off : end if end != -1 else len(data)].decode("utf-8", errors="replace")
        elif ptype in CURVE_COUNTS:
            n = CURVE_COUNTS[ptype]
            # Each curve is 2 uint32 + 30 float32 = 128 bytes
            val = data[data_off : data_off + n * 128]
        elif ptype == AAMP_BUF_INT:
            cnt = struct.unpack_from("<I", data, data_off - 4)[0]
            val = struct.unpack_from(f"<{cnt}i", data, data_off)
        elif ptype == AAMP_BUF_F32:
            cnt = struct.unpack_from("<I", data, data_off - 4)[0]
            val = struct.unpack_from(f"<{cnt}f", data, data_off)
        elif ptype == AAMP_BUF_U32:
            cnt = struct.unpack_from("<I", data, data_off - 4)[0]
            val = struct.unpack_from(f"<{cnt}I", data, data_off)
        elif ptype == AAMP_BUF_BIN:
            cnt = struct.unpack_from("<I", data, data_off - 4)[0]
            val = data[data_off : data_off + cnt]
        else:
            raise ValueError(f"Unsupported AAMP param type {ptype} at {off:#x}")
        return AampParam(name_hash=name_hash, ptype=ptype, value=val)

    def read_obj(off: int) -> AampObject:
        name_hash, params_rel, param_cnt = struct.unpack_from("<IHH", data, off)
        params_base = off + params_rel * 4
        params = [read_param(params_base + i * 8) for i in range(param_cnt)]
        return AampObject(name_hash=name_hash, params=params)

    def read_list(off: int) -> AampList:
        name_hash, lists_rel, list_cnt, objs_rel, obj_cnt = struct.unpack_from("<IHHHH", data, off)
        lists_base = off + lists_rel * 4
        objs_base = off + objs_rel * 4
        sublists = [read_list(lists_base + i * 12) for i in range(list_cnt)]
        objs = [read_obj(objs_base + i * 8) for i in range(obj_cnt)]
        return AampList(name_hash=name_hash, lists=sublists, objects=objs)

    return AampDoc(
        version=version,
        flags=flags,
        pio_version=pio_version,
        format_name=format_name,
        root=read_list(root_off),
    )


def pack_aamp(doc: AampDoc) -> bytes:
    """Serialize an AampDoc back to binary AAMP v2."""
    fmt_bytes = doc.format_name.encode("utf-8") + b"\x00"
    while len(fmt_bytes) % 4 != 0:
        fmt_bytes += b"\x00"
    pio_offset = len(fmt_bytes)

    # Flatten lists, objects, and params in deterministic breadth/depth order
    all_lists: list[AampList] = []
    all_objs: list[AampObject] = []
    all_params: list[AampParam] = []

    list_idx_map: dict[int, int] = {}
    obj_idx_map: dict[int, int] = {}
    param_idx_map: dict[int, int] = {}

    def collect_list(lst: AampList) -> None:
        list_idx_map[id(lst)] = len(all_lists)
        all_lists.append(lst)
        for sub in lst.lists:
            collect_list(sub)

    # Reserve root first, then BFS/contiguous children so siblings are contiguous!
    # In AAMP v2, a list's child lists MUST be contiguous, its objects MUST be contiguous,
    # and an object's params MUST be contiguous.
    queue: list[AampList] = [doc.root]
    all_lists.append(doc.root)
    list_idx_map[id(doc.root)] = 0
    qi = 0
    while qi < len(queue):
        cur = queue[qi]
        qi += 1
        for sub in cur.lists:
            list_idx_map[id(sub)] = len(all_lists)
            all_lists.append(sub)
            queue.append(sub)

    for lst in all_lists:
        for obj in lst.objects:
            obj_idx_map[id(obj)] = len(all_objs)
            all_objs.append(obj)

    for obj in all_objs:
        for prm in obj.params:
            param_idx_map[id(prm)] = len(all_params)
            all_params.append(prm)

    root_off = 48 + pio_offset
    lists_off = root_off
    objs_off = lists_off + len(all_lists) * 12
    params_off = objs_off + len(all_objs) * 8
    data_sec_off = params_off + len(all_params) * 8

    data_buf = bytearray()
    str_buf = bytearray()
    str_cache: dict[str, int] = {}
    param_data_offsets: dict[int, int] = {}

    # First pass: non-string data into data_buf
    for prm in all_params:
        if prm.ptype in STRING_TYPES:
            continue
        while len(data_buf) % 4 != 0:
            data_buf.append(0)
        if prm.ptype in (AAMP_BUF_INT, AAMP_BUF_F32, AAMP_BUF_U32, AAMP_BUF_BIN):
            # Buffer count precedes data_off by 4 bytes
            cnt = len(prm.value)
            data_buf.extend(struct.pack("<I", cnt))
            param_data_offsets[id(prm)] = data_sec_off + len(data_buf)
            if prm.ptype == AAMP_BUF_INT:
                data_buf.extend(struct.pack(f"<{cnt}i", *prm.value))
            elif prm.ptype == AAMP_BUF_F32:
                data_buf.extend(struct.pack(f"<{cnt}f", *prm.value))
            elif prm.ptype == AAMP_BUF_U32:
                data_buf.extend(struct.pack(f"<{cnt}I", *prm.value))
            elif prm.ptype == AAMP_BUF_BIN:
                data_buf.extend(prm.value)
            while len(data_buf) % 4 != 0:
                data_buf.append(0)
        else:
            param_data_offsets[id(prm)] = data_sec_off + len(data_buf)
            if prm.ptype == AAMP_BOOL:
                data_buf.extend(struct.pack("<I", 1 if prm.value else 0))
            elif prm.ptype == AAMP_F32:
                data_buf.extend(struct.pack("<f", prm.value))
            elif prm.ptype == AAMP_INT:
                data_buf.extend(struct.pack("<i", prm.value))
            elif prm.ptype == AAMP_U32:
                data_buf.extend(struct.pack("<I", prm.value))
            elif prm.ptype == AAMP_VEC2:
                data_buf.extend(struct.pack("<2f", *prm.value))
            elif prm.ptype == AAMP_VEC3:
                data_buf.extend(struct.pack("<3f", *prm.value))
            elif prm.ptype in (AAMP_VEC4, AAMP_COLOR4F, AAMP_QUAT):
                data_buf.extend(struct.pack("<4f", *prm.value))
            elif prm.ptype in CURVE_COUNTS:
                data_buf.extend(prm.value)
            else:
                raise ValueError(f"Unsupported AAMP type {prm.ptype}")

    str_sec_off = data_sec_off + len(data_buf)
    for prm in all_params:
        if prm.ptype not in STRING_TYPES:
            continue
        s = prm.value
        if s not in str_cache:
            while len(str_buf) % 4 != 0:
                str_buf.append(0)
            str_cache[s] = str_sec_off + len(str_buf)
            str_buf.extend(s.encode("utf-8") + b"\x00")
            while len(str_buf) % 4 != 0:
                str_buf.append(0)
        param_data_offsets[id(prm)] = str_cache[s]

    file_size = str_sec_off + len(str_buf)

    out = bytearray()
    out.extend(b"AAMP")
    out.extend(
        struct.pack(
            "<IIIIIIIIIII",
            doc.version,
            doc.flags,
            file_size,
            doc.pio_version,
            pio_offset,
            len(all_lists),
            len(all_objs),
            len(all_params),
            len(data_buf),
            len(str_buf),
            0,
        )
    )
    out.extend(fmt_bytes)

    for i, lst in enumerate(all_lists):
        my_off = lists_off + i * 12
        if lst.lists:
            first_sub_off = lists_off + list_idx_map[id(lst.lists[0])] * 12
            lists_rel = (first_sub_off - my_off) // 4
        else:
            lists_rel = 0
        if lst.objects:
            first_obj_off = objs_off + obj_idx_map[id(lst.objects[0])] * 8
            objs_rel = (first_obj_off - my_off) // 4
        else:
            objs_rel = 0
        out.extend(struct.pack("<IHHHH", lst.name_hash, lists_rel, len(lst.lists), objs_rel, len(lst.objects)))

    for i, obj in enumerate(all_objs):
        my_off = objs_off + i * 8
        if obj.params:
            first_prm_off = params_off + param_idx_map[id(obj.params[0])] * 8
            params_rel = (first_prm_off - my_off) // 4
        else:
            params_rel = 0
        out.extend(struct.pack("<IHH", obj.name_hash, params_rel, len(obj.params)))

    for i, prm in enumerate(all_params):
        my_off = params_off + i * 8
        data_rel = (param_data_offsets[id(prm)] - my_off) // 4
        info = ((prm.ptype & 0xFF) << 24) | (data_rel & 0xFFFFFF)
        out.extend(struct.pack("<II", prm.name_hash, info))

    out.extend(data_buf)
    out.extend(str_buf)
    return bytes(out)


def pascal_to_snake(name: str) -> str:
    return "".join(("_" + c.lower() if c.isupper() else c) for c in name).lstrip("_")


def build_crc_map_from_oot_agl(oot_agl_dir: Path) -> dict[int, str]:
    """Harvest all BYML keys from OoT romfs/agl/ to decode AAMP CRC32 hashes."""
    cmap: dict[int, str] = {}
    extra = [
        "param_root", "Sky", "Bloom", "ColorCorrection", "DepthOfField",
        "ShadowPrePass", "EnvObj", "Light", "Fog", "Sun", "Moon",
    ]
    for k in extra:
        for cand in (k, k.lower(), pascal_to_snake(k)):
            cmap[aamp_crc32(cand)] = cand
    if oot_agl_dir.is_dir():
        for bgyml in oot_agl_dir.rglob("*.bgyml"):
            try:
                obj = parse_byml(bgyml.read_bytes())
                _harvest_keys(obj, cmap)
            except Exception:
                continue
    return cmap


def _harvest_keys(node: Any, cmap: dict[int, str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            for cand in (k, k.lower(), pascal_to_snake(k)):
                cmap[aamp_crc32(cand)] = cand
            _harvest_keys(v, cmap)
    elif isinstance(node, list):
        for item in node:
            _harvest_keys(item, cmap)


# ---------------------------------------------------------------------------
# Self-Test (--test)
# ---------------------------------------------------------------------------

def _aamp_equal(a: AampList, b: AampList) -> bool:
    if a.name_hash != b.name_hash or len(a.lists) != len(b.lists) or len(a.objects) != len(b.objects):
        return False
    for la, lb in zip(a.lists, b.lists):
        if not _aamp_equal(la, lb):
            return False
    for oa, ob in zip(a.objects, b.objects):
        if oa.name_hash != ob.name_hash or len(oa.params) != len(ob.params):
            return False
        for pa, pb in zip(oa.params, ob.params):
            if pa.name_hash != pb.name_hash or pa.ptype != pb.ptype or pa.value != pb.value:
                return False
    return True


def run_self_test() -> int:
    idx = json.loads(Path(r"F:\Games\TOTK\romfs\index.json").read_text(encoding="utf-8"))
    files = {e["path"]: (e["offset"], e["size"]) for e in idx["files"]}
    with open(r"F:\Games\TOTK\romfs\romfs.bin", "rb") as f:
        def read_t(p: str) -> bytes:
            o, s = files[p]
            f.seek(o)
            return f.read(s)

        codec = ZstdCodec()
        codec.load_zsdic_pack("totk", read_t("Pack/ZsDic.pack.zs"))
        genvb_zs = read_t("Env/GameScene.Nin_NX_NVN.genvb.zs")
        genvb_raw, dict_used = codec.decompress(genvb_zs, "totk")
        print(f"[test] TotK GameScene.genvb.zs: dict={dict_used!r}, raw={len(genvb_raw):,} B")

        sarc = parse_sarc(genvb_raw)
        repacked_sarc = pack_sarc(sarc)
        sarc2 = parse_sarc(repacked_sarc)
        assert set(sarc.keys()) == set(sarc2.keys()), "SARC key mismatch"
        for k in sarc:
            assert sarc[k] == sarc2[k], f"SARC payload mismatch on {k}"
        print(f"[test] SARC round-trip PASS ({len(sarc)} entries, 100% byte-identical)")

        aamp_ok = 0
        for k, v in sarc.items():
            if v[:4] == b"AAMP":
                doc1 = parse_aamp(v)
                repacked = pack_aamp(doc1)
                doc2 = parse_aamp(repacked)
                assert _aamp_equal(doc1.root, doc2.root), f"AAMP round-trip mismatch on {k}"
                aamp_ok += 1
        print(f"[test] AAMP v2 round-trip PASS ({aamp_ok}/{aamp_ok} entries 100% structurally & value identical)")

        # BYML v7 smoke test on OoT SkyParam
        sky_bgyml = Path(r"E:\Games\ZELDA OOT\LongshotLauncher-data\builds\stable\v3.2.0\romfs\agl\SkyParam\MainField.agl__SkyParam.bgyml")
        parsed_sky = parse_byml(sky_bgyml.read_bytes())
        assert isinstance(parsed_sky, dict) and "MieScatteringCoeff" in parsed_sky
        print(f"[test] BYML v7 parse PASS (SkyParam keys={len(parsed_sky)})")
    return 0


if __name__ == "__main__":
    if "--test" in sys.argv:
        raise SystemExit(run_self_test())
    print("Use --test to run self-tests.")
