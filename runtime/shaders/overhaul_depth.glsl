// Shared depth conversion helpers. Include AFTER the GiCam block
// (OVERHAUL_GICAM_PREFIX ... } gi_ubo;) in each shader: these reference gi_ubo.
#ifndef OVERHAUL_DEPTH_GLSL
#define OVERHAUL_DEPTH_GLSL

// Exact linear-depth -> view-Z conversion (Phase 12.1 z_near sawtooth fix).
float lin_to_z(float d) {
    return gi_ubo.proj_info.w + d * (gi_ubo.proj_info.z - gi_ubo.proj_info.w);
}

// Exact D32F -> view-Z linearization via c4 proj rows (proj_z/proj_w in GiCam).
float linearize_d32(float d) {
    float z_ndc = d * 2.0 - 1.0;
    float den = z_ndc * gi_ubo.proj_w.z - gi_ubo.proj_z.z;
    if (abs(den) < 1e-6) return gi_ubo.proj_info.z;
    float z = (z_ndc * gi_ubo.proj_w.w - gi_ubo.proj_z.w) / den;
    return clamp(z, 0.05, gi_ubo.proj_info.z);
}

vec3 decode_totk_normal(vec4 g3) {
    uint b = uint(clamp(round(g3.b * 255.0), 0.0, 255.0));
    float sx = ((b & 2u) != 0u) ? 1.0 : -1.0;
    float sy = ((b & 1u) != 0u) ? 1.0 : -1.0;
    vec2 p = vec2(sx * g3.r, sy * g3.g);
    float d = 2.0 / (1.0 + dot(p, p));
    return normalize(vec3(p * d, d - 1.0));
}

#ifdef OVERHAUL_HAS_VIEW_POS_PC   // shaders whose Params start with vec4 proj (pc.proj.xy = proj_info.xy)
vec3 view_pos(vec2 uv, float z) {
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * z / pc.proj.x, -ndc.y * z / pc.proj.y, -z);
}
#endif // OVERHAUL_HAS_VIEW_POS_PC

#ifdef OVERHAUL_HAS_VIEW_POS_GIUBO   // shaders whose view_pos unprojects via gi_ubo (others keep pc.proj variants)
vec3 view_pos(vec2 uv, float z) {
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * z / gi_ubo.proj_info.x, -ndc.y * z / gi_ubo.proj_info.y, -z);
}
#endif // OVERHAUL_HAS_VIEW_POS_GIUBO

#ifdef OVERHAUL_HAS_PROJECT_UV   // shaders without their own project_uv variant (water_ssr adds a jitter offset)
vec2 project_uv(vec3 vp) {
    float iz = 1.0 / max(-vp.z, 1e-4);
    vec2 ndc = vec2(vp.x * gi_ubo.proj_info.x * iz, -vp.y * gi_ubo.proj_info.y * iz);
    return ndc * 0.5 + 0.5;
}
#endif // OVERHAUL_HAS_PROJECT_UV

#ifdef OVERHAUL_HAS_GI_GRID   // defined by shaders that declare the GiHashGrid SSBO before including this header
vec4 gi_lookup(vec3 wPos, vec3 faceDir, uint lod, uint frame) {
    float cellSize = gi_cell_size(lod);
    ivec3 c = ivec3(floor(wPos / cellSize));
    uint checksum;
    uint baseIdx = gi_hash_cell(c, gi_face_bucket(faceDir), lod, checksum);
    for (uint slot = 0u; slot < 4u; ++slot) {
        uvec4 e = gi.cells[baseIdx + slot];
        if (e.x == checksum) {
            uint slotFrame = e.w >> 1u;
            bool is_vfx = ((e.w & 1u) != 0u);
            uint age = (frame >= slotFrame) ? (frame - slotFrame) : 0u;
            uint ttl = is_vfx ? GI_VFX_TTL_FRAMES : GI_TTL_FRAMES;
            if (age <= ttl) {
                vec2 rg = unpackHalf2x16(e.y);
                vec2 bw = unpackHalf2x16(e.z);
                float fade = is_vfx ? gi_vfx_fade(age) : 1.0;
                return vec4(max(vec3(rg, bw.x), vec3(0.0)), bw.y * fade);
            }
        }
    }
    return vec4(0.0);
}
#endif // OVERHAUL_HAS_GI_GRID

#endif // OVERHAUL_DEPTH_GLSL
