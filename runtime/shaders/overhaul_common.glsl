// Shared overhaul declarations: GiCam UBO prefix + world-space GI hash grid.
// Included by runtime/shaders/overhaul_*.comp. The GiCam layout must stay in
// sync with OvhGiUbo in runtime/vk_overhaul.c (256-byte ring stride); shaders
// that need sun_dir/env_tint declare them between OVERHAUL_GICAM_PREFIX(...) and
// the closing '} gi_ubo;' (the macro intentionally leaves the block open). GI cell
// format must stay identical
// between the writer (overhaul_gi_cache.comp) and every reader here.
#ifndef OVERHAUL_COMMON_GLSL
#define OVERHAUL_COMMON_GLSL

const uint GI_BUCKET_MASK = 524284u;
const uint GI_TTL_FRAMES = 1200u;
const uint GI_VFX_TTL_FRAMES = 12u;

// VFX cell reader envelope (6c cheap alternative): quadratic ease-out over the
// 12-frame TTL instead of a linear ramp. Same endpoints (1 at age 0, 0 at TTL)
// and same TTL, so persistence semantics are unchanged - only the death curve
// is smoother: the tail approaches zero gently instead of cutting off, which
// removes the visible pop when a dying fire's light expires. No cell-format
// change; writers still stamp frame*2|is_vfx exactly as before.
float gi_vfx_fade(uint age) {
    float t = clamp(1.0 - float(age) / float(GI_VFX_TTL_FRAMES), 0.0, 1.0);
    return t * t;
}

uint gi_pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint gi_lod_for_dist(float z) { return (z < 12.0) ? 0u : ((z < 28.0) ? 1u : 2u); }
float gi_cell_size(uint lod)  { return (lod == 0u) ? 0.35 : ((lod == 1u) ? 0.70 : 1.40); }

uint gi_hash_cell(ivec3 c, uint face, uint lod, out uint checksum) {
    uint h1 = gi_pcg_hash(uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u ^
                          (face * 2654435761u) ^ (lod * 2246822519u));
    uint h2 = gi_pcg_hash(h1 ^ (uint(c.z) * 1664525u + uint(c.x) * 1013904223u + face * 374761393u + lod * 3266489917u));
    checksum = h2 | 1u;
    return h1 & GI_BUCKET_MASK;
}

uint gi_face_bucket(vec3 nW) {
    vec3 a = abs(nW);
    if (a.x >= a.y && a.x >= a.z) return (nW.x >= 0.0) ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return (nW.y >= 0.0) ? 2u : 3u;
    return (nW.z >= 0.0) ? 4u : 5u;
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float puddle_mask_xz(vec2 xz) {
    float n = sin(xz.x * 0.65 + sin(xz.y * 0.45)) * cos(xz.y * 0.55 - cos(xz.x * 0.35));
    return smoothstep(-0.25, 0.55, n);
}

#define OVERHAUL_GICAM_PREFIX(BINDING)     layout(binding = BINDING, std140) uniform GiCam {         vec4 cam_right;         vec4 cam_up;         vec4 cam_back;         vec4 cam_pos;         vec4 proj_info;         uvec4 meta;         vec4 prev_vp[4];         vec4 p5_cfg;         vec4 proj_z;         vec4 proj_w;         vec4 p5_extra;

#endif // OVERHAUL_COMMON_GLSL
