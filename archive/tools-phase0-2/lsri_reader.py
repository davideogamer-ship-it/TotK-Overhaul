#!/usr/bin/env python3
"""Read-only LSRI (Longshot v4) romfs reader for the OoT Switch 2 archive.

Longshot v4 no longer extracts a loose romfs/ tree. The build under
LongshotLauncher-data/versions/<id>/builds/default/data/ holds:
  - longshot_romfs.idx  ("LSRI" index: 184-byte header, 186,583 x 32-byte
    records {u64 offset, u64 size, u64 dup-size, u32 name_off, u32 name_len},
    then a concatenated names blob with no separators)
  - image.bin           (launcher-side cache; NOT the file store)
File bytes live at (offset, size) inside the original .nup in Downloads.
Entries carry an "AIB " container header; payloads are stored uncompressed
(plaintext strings verified). This reader is read-only and never writes to
the archive or the .nup.
"""
from __future__ import annotations

import struct
from pathlib import Path

LAUNCHER_DATA = Path(r"E:\Games\ZELDA OOT\LongshotLauncher-data")
DEFAULT_BUILD = LAUNCHER_DATA / "versions" / "fd8d744381967c7c" / "builds" / "default" / "data"
DEFAULT_NUP = Path(r"C:\Users\migue\Downloads\The Legend of Zelda\The Legend of Zelda Ocarina of Time [0400486024DEC000][v131072].nup")

_HDR = 184
_STRIDE = 32


class LsriRomfs:
    def __init__(self, idx_path: Path = DEFAULT_BUILD / "longshot_romfs.idx",
                 nup_path: Path = DEFAULT_NUP):
        self._idx = idx_path.read_bytes()
        magic, ver, count = struct.unpack_from("<4sIQ", self._idx, 0)
        if magic != b"LSRI":
            raise ValueError(f"bad LSRI magic: {magic!r}")
        self.count = count
        # strings blob starts right after the records
        self._strings = _HDR + count * _STRIDE
        self._nup = nup_path.open("rb")
        self._index: dict[str, tuple[int, int]] = {}
        for r in range(count):
            rec = self._idx[_HDR + r * _STRIDE: _HDR + (r + 1) * _STRIDE]
            off, size = struct.unpack_from("<QQ", rec, 0)
            nameoff, namelen = struct.unpack_from("<II", rec, 24)
            name = self._idx[self._strings + nameoff: self._strings + nameoff + namelen].decode("utf-8", "replace")
            self._index[name] = (off, size)

    def names(self) -> list[str]:
        return list(self._index)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def read(self, name: str) -> bytes:
        off, size = self._index[name]
        self._nup.seek(off)
        return self._nup.read(size)

    def glob(self, prefix: str) -> list[str]:
        return sorted(n for n in self._index if n.startswith(prefix))


if __name__ == "__main__":
    romfs = LsriRomfs()
    print(f"entries: {romfs.count}")
    for probe in ("agl/LocalExposureParam/MainField.agl__LocalExposureParam.bgyml",
                  "agl/BloomParam/MainField.agl__BloomParam.bgyml",
                  "Shader/ApplicationPackage.Nin_Ounce_NVN2.release.sarc.zs",
                  "Pack/ZsDic.pack.zs"):
        raw = romfs.read(probe)
        print(f"{probe}: {len(raw)} bytes, head={raw[:16]!r}")
