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

#endif // OVERHAUL_DEPTH_GLSL
