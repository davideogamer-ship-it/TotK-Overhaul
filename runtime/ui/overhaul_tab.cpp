// Native F1 ImGui "Overhaul" tab for TotK-Overhaul.
#include "imgui.h"
#include "vk_overhaul.h"
extern "C" {
#include "cfg.h"
}

#include <algorithm>
#include <cstdio>
#include <cstdlib>

static const char *kPresetNames[] = {
    "Performance",
    "Balanced",
    "Ultra",
    "Max",
    "Cinematic",
};

static const char *kPresetDescs[] = {
    "~1.6 ms @ 1440p | Half-Res 3x5 AO/SSIL/GI + Water + VolFog | SSSR/Wet/Skin/DoF OFF | Stock shadows",
    "~1.9 ms @ 1440p | Half-Res 3x5 AO + Full Suite | DoF OFF | PCSS 40 stock radii, contact 50 soft, gate 75",
    "~2.9 ms @ 1440p (Default) | Full-Res 2x4 AO + Full Suite | DoF OFF | PCSS 60 s6/r7, contact 60 soft, gate 100",
    "~3.7 ms @ 1440p | Full-Res 3x5 AO + 20-Step SSSR | DoF OFF | PCSS 100 s8/r9, contact 80 soft, gate 100",
    "~3.9 ms @ 1440p | Max + Bokeh DoF ON | PCSS 120 s10/r11, contact 80 soft, gate 100",
};

static const char *kDebugNames[] = {
    "Off (Final HDR Composite)",
    "1: Visibility-Bitmask XeGTAO",
    "2: SSIL + World-Space GI Bounce",
    "3: G-Buffer Decoded View Normals",
    "4: Linear Depth",
    "5: Volumetric Fog / Sun Shafts",
    "6: Sun Visibility Mask",
    "7: World-Space GI Radiance Cache",
    "8: G-Buffer 0 (IDs / Material RGB)",
    "9: G-Buffer 1 (Diffuse Albedo Linear)",
    "10: G-Buffer 3 (Normals / Mat RGB)",
    "11: G-Buffer 3 (Alpha Channel)",
    "12: SSSR Reflections (Denoised)",
    "13: G-Buffer Roughness + Wet Mask",
    "14: Object Class & Skin/Wet Gate Mask",
    "15: Water Mask & Water SSR Reflections",
    "16: Unified Sun Visibility (lum=combined, R=contact, G=cascade shadow)",
    "17: Far-World / Sky HDR Cubemap Cache (equirectangular, magenta=unvisited)",
    "18: Reactive Fog Fluid Sim (top-down 256x256 + env telemetry)",
};

static void section_header(const char *title) {
    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.68f, 0.86f, 1.00f, 1.00f), "%s", title);
    ImGui::Separator();
}

static bool effect_row(const char *id, const char *label, int *on, int *val, int vmin, int vmax, const char *fmt) {
    bool ch = false;
    ImGui::PushID(id);
    bool b = (*on != 0);
    if (ImGui::Checkbox("##on", &b)) {
        *on = b ? 1 : 0;
        ch = true;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!b);
    if (ImGui::SliderInt(label, val, vmin, vmax, fmt)) {
        ch = true;
    }
    ImGui::EndDisabled();
    ImGui::PopID();
    return ch;
}

extern "C" void tab_overhaul(float scale) {
    (void)scale;
    VkOverhaulCfg cfg;
    VkOverhaulStats st;
    vk_overhaul_get_cfg(&cfg);
    // B5 sync: the Screen tab writes the canonical base-game keys directly,
    // while this tab edits overhaul mirrors. Refresh the mirrors from cfg
    // before drawing so a Screen-tab change is never displayed stale or
    // overwritten by the next struct commit. Guarded: effective canonical
    // strengths are zero while their feature toggle is off or INSERT has
    // disabled the overhaul; in those states the mirrors must keep the
    // stored slider values. Soft/radius keys are not gated by those zeroes.
    {
        const char *v;
        if (cfg.enabled && cfg.pcss_on && (v = cfg_get("TOTK_PCSS")) != NULL)
            cfg.pcss_strength = std::max(0, std::min(200, std::atoi(v)));
        if (cfg.enabled && cfg.contact_on && (v = cfg_get("TOTK_CONTACT_SHADOWS")) != NULL)
            cfg.contact_strength = std::max(0, std::min(100, std::atoi(v)));
        if ((v = cfg_get("TOTK_CONTACT_SOFT")) != NULL) cfg.contact_soft = atoi(v) != 0 ? 1 : 0;
        if ((v = cfg_get("TOTK_PCSS_MAXR")) != NULL) cfg.pcss_maxr = std::max(0, std::min(20, std::atoi(v)));
        if ((v = cfg_get("TOTK_PCSS_SEARCH")) != NULL) cfg.pcss_search = std::max(0, std::min(20, std::atoi(v)));
    }
    vk_overhaul_get_stats(&st);

    if (st.hook_active) {
        ImGui::TextColored(
            cfg.enabled ? ImVec4(0.45f, 0.95f, 0.55f, 1.0f) : ImVec4(0.95f, 0.70f, 0.35f, 1.0f),
            "Status: %s (AO %ux%u, SSSR %ux%u) | GPU: %.2f ms | GI 8MB: %s | SSSR: %s | INSERT",
            cfg.enabled ? "ACTIVE" : "BYPASSED",
            st.ao_w, st.ao_h, st.ssr_w, st.ssr_h, st.gpu_ms + st.water_ms + st.dof_ms + st.vfx_ms + st.lexp_ms,
            st.gi_active ? "ON" : "OFF",
            st.ssr_active ? "ON" : "OFF");
        ImGui::TextDisabled("GPU split: Main (AO/SSIL/GI/Fog/SSSR/Composite) %.2f | Water %.2f | DoF %.2f | VFX %.2f | LocalExp %.2f ms",
                            st.gpu_ms, st.water_ms, st.dof_ms, st.vfx_ms, st.lexp_ms);
        if (st.preset_auto) {
            ImGui::TextDisabled("Auto preset: %s (%.2f ms overhaul EMA, budget %.2f ms)",
                                kPresetNames[st.preset_auto_cur >= 0 && st.preset_auto_cur < 5 ? st.preset_auto_cur : cfg.preset],
                                (double)st.preset_auto_ms, (double)cfg.auto_budget_100 * 0.01);
        }
    } else {
        ImGui::TextDisabled("Status: Waiting for 3D G-Buffer...  |  Live A/B Hotkey: INSERT");
    }
    ImGui::Separator();

    bool changed = false;
    bool en = cfg.enabled != 0;
    if (ImGui::Checkbox("Enable Graphics Overhaul (Live A/B: INSERT)", &en)) {
        cfg.enabled = en ? 1 : 0;
        changed = true;
    }

    {
        bool imm = cfg.apply_mode != 0;
        if (ImGui::Checkbox("Apply preset/slider changes immediately (off = on next restart)", &imm)) {
            cfg.apply_mode = imm ? 1 : 0;
            changed = true;
        }
        ImGui::TextDisabled("Immediate is the default and the fast path: changes land this frame. "
                            "On-restart stages preset/slider edits in totk.ini and applies them at the next start "
                            "(debug view and INSERT still act live).");
    }

    ImGui::BeginDisabled(!en);

    ImGui::Spacing();
    ImGui::Text("Preset:");
    for (int i = 0; i < 5; i++) {
        ImGui::SameLine();
        if (ImGui::RadioButton(kPresetNames[i], cfg.preset == i)) {
            vk_overhaul_apply_preset(i, 1);
            ImGui::EndDisabled();
            return;
        }
    }
    int p_idx = (cfg.preset >= 0 && cfg.preset < 5) ? cfg.preset : 2;
    ImGui::TextDisabled("%s", kPresetDescs[p_idx]);
    {
        bool ap = cfg.auto_preset != 0;
        if (ImGui::Checkbox("Auto preset (steps preset to hold overhaul GPU budget)", &ap)) {
            cfg.auto_preset = ap ? 1 : 0;
            changed = true;
        }
        ImGui::BeginDisabled(!ap);
        ImGui::Indent(28.0f);
        if (ImGui::SliderInt("Auto budget", &cfg.auto_budget_100, 30, 1000, "%d (x0.01 ms)")) changed = true;
        ImGui::Unindent(28.0f);
        ImGui::EndDisabled();
        ImGui::TextDisabled("Ladder moves +-1 preset, max once per 90 frames; manual changes pause it for 60 frames.");
    }

    // --- Section 1: Lighting & Global Illumination ---
    section_header("Lighting & Global Illumination");
    if (effect_row("ao",   "XeGTAO Ambient Occlusion", &cfg.ao_on,   &cfg.ao_strength,   0, 100, "%d%%")) changed = true;
    ImGui::Indent(28.0f);
    ImGui::BeginDisabled(cfg.ao_on == 0);
    if (ImGui::SliderInt("XeGTAO Radius", &cfg.ao_radius_cm, 40, 200, "%d cm")) changed = true;
    ImGui::EndDisabled();
    ImGui::Unindent(28.0f);
    if (effect_row("ssil", "SSIL Colored Bounce",      &cfg.ssil_on, &cfg.ssil_strength, 0, 130, "%d%%")) changed = true;
    if (effect_row("gi",   "World-Space GI Cache",     &cfg.gi_on,   &cfg.gi_strength,   0, 130, "%d%%")) changed = true;
    {
        bool vfx = cfg.vfx_on != 0;
        if (ImGui::Checkbox("Dynamic VFX Lighting (Fire, Spells & Sparks GI)", &vfx)) {
            cfg.vfx_on = vfx ? 1 : 0;
            changed = true;
        }
    }

    // --- Section 2: Reflections & Surfaces ---
    section_header("Reflections & Surfaces");
    if (effect_row("ssr",   "Stochastic SSR",         &cfg.ssr_on,   &cfg.ssr_strength,   0, 120, "%d%%")) changed = true;
    if (effect_row("water", "Water Planar SSR",       &cfg.water_on, &cfg.water_strength, 0, 100, "%d%%")) changed = true;
    if (effect_row("wet",   "Wet Surface Polish",     &cfg.wet_on,   &cfg.wet_strength,   0, 100, "%d%%")) changed = true;
    if (effect_row("skin",  "Character Skin Scatter", &cfg.skin_on,  &cfg.skin_strength,  0, 100, "%d%%")) changed = true;

    // --- Section 3: Atmosphere & Post-Processing ---
    section_header("Atmosphere & Post-Processing");
    if (effect_row("fog", "Volumetric Fog & Shafts", &cfg.fog_on, &cfg.fog_strength, 0, 100, "%d%%")) changed = true;
    {
        bool rf = cfg.rfog_on != 0;
        ImGui::Indent(28.0f);
        ImGui::BeginDisabled(cfg.fog_on == 0);
        if (ImGui::Checkbox("Reactive Ground Mist (2D Fluid Sim, biome & cave aware)", &rf)) {
            cfg.rfog_on = rf ? 1 : 0;
            changed = true;
        }
        ImGui::EndDisabled();
        ImGui::Unindent(28.0f);
    }
    if (effect_row("motes", "Fluid-Advected Dust, Pollen & Embers", &cfg.motes_on, &cfg.motes_strength, 0, 100, "%d%%")) changed = true;
    if (effect_row("dof", "Cinematic Bokeh DoF",     &cfg.dof_on, &cfg.dof_strength, 0, 100, "%d%%")) changed = true;
    if (ImGui::SliderInt("Bloom Strength", &cfg.bloom_strength, 0, 200, "%d%% (100%% = vanilla)")) changed = true;
    ImGui::TextDisabled("Scales TotK's HDR bloom live pre-tonemap across MainField, Sky, Shrines, and Depths (0%% = off).");
    if (effect_row("lexp", "Local Exposure (post-DLAA)", &cfg.lexp_on, &cfg.lexp_strength, 0, 100, "%d%%")) changed = true;
    ImGui::TextDisabled("Bilateral local EV vs fixed mid-grey, +-1 EV clamp; off by default (OoT ships its version disabled).");
    if (ImGui::SliderInt("VFX light occlusion", &cfg.vfx_occl, 0, 100, "%d%%")) changed = true;
    ImGui::TextDisabled("Midpoint depth test stops fire/spell light leaking through walls; 0 = legacy unoccluded scatter.");

    // Close the overhaul-disabled block here: Shadows below are base-game
    // features (PCSS/contact run without the overhaul), so they must stay
    // clickable when INSERT has turned the overhaul off. Previously they sat
    // inside BeginDisabled(!en) and read as broken toggles.
    ImGui::EndDisabled();

    // --- Section 3b: Shadows (base-game PCSS/contact, live; mirrors the Screen tab keys) ---
    section_header("Shadows");
    ImGui::TextDisabled("PCSS and contact shadows are the game's own passes, mirrored here so they can be A/B'd "
                        "live next to the gate below. On/off preserves the slider value; 0%% also disables.");
    // Direct cfg_set writes (not via the cfg struct): the base-game readers
    // (pcss_params / vk_contact_strength) poll cfg_version live, and writing
    // here guarantees the toggle lands this frame regardless of apply-mode
    // staging or struct-copy races. The struct mirrors update via set_cfg.
    {
        char buf[16];
        bool p_on = cfg.pcss_on != 0;
        ImGui::PushID("pcss");
        if (ImGui::Checkbox("##on", &p_on)) { cfg.pcss_on = p_on ? 1 : 0; changed = true; }
        ImGui::SameLine();
        ImGui::BeginDisabled(!p_on);
        if (ImGui::SliderInt("Soft Shadows (PCSS)", &cfg.pcss_strength, 0, 200, "%d%%")) changed = true;
        ImGui::EndDisabled();
        ImGui::PopID();
        (void)buf;
        bool c_on = cfg.contact_on != 0;
        ImGui::PushID("contact");
        if (ImGui::Checkbox("##on", &c_on)) { cfg.contact_on = c_on ? 1 : 0; changed = true; }
        ImGui::SameLine();
        ImGui::BeginDisabled(!c_on);
        if (ImGui::SliderInt("Contact Shadows", &cfg.contact_strength, 0, 100, "%d%%")) changed = true;
        ImGui::EndDisabled();
        ImGui::PopID();
    }
    {
        bool soft = cfg.contact_soft != 0;
        ImGui::BeginDisabled(cfg.contact_on == 0);
        if (ImGui::Checkbox("Contact: soft occupancy + G-buffer normals (off = legacy binary march)", &soft)) {
            cfg.contact_soft = soft ? 1 : 0;
            changed = true;
        }
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(cfg.pcss_on == 0);
    if (ImGui::SliderInt("PCSS widest radius (0 = stock 5 tex)", &cfg.pcss_maxr, 0, 20, "%d tex")) changed = true;
    if (ImGui::SliderInt("PCSS blocker search (0 = stock 4 tex)", &cfg.pcss_search, 0, 20, "%d tex")) changed = true;
    ImGui::EndDisabled();
    if (ImGui::SliderInt("Shadow integration (sun gate)", &cfg.shadow_gate, 0, 100, "%d%%")) changed = true;
    ImGui::TextDisabled("Scales overhaul SSIL/SSR/transmission/skin by the game sun visibility; 0 = off.");
    {
        bool vm = cfg.vis_mode != 0;
        if (ImGui::Checkbox("Unified visibility buffer (full-res gate + soft contact)", &vm)) {
            cfg.vis_mode = vm ? 1 : 0;
            changed = true;
        }
    }
    if (ImGui::SliderInt("Visibility contact factor", &cfg.vis_contact, 0, 100, "%d%%")) changed = true;
    ImGui::TextDisabled("Soft screen-space contact term folded into the unified gate; 0 = cascade visibility only.");
    {
        float lod_f = (float)cfg.lod_bias_100 * 0.01f;
        if (ImGui::SliderFloat("Texture Mip LOD Bias (next start)", &lod_f, -1.00f, 0.00f, "%.2f")) {
            cfg.lod_bias_100 = (int)(lod_f * 100.0f - (lod_f < 0 ? 0.5f : -0.5f));
            changed = true;
        }
    }


    // --- Section 4: Diagnostics & Maintenance (Collapsible) ---
    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Diagnostics & Maintenance")) {
        if (ImGui::Combo("Debug Buffer View", &cfg.debug_view, kDebugNames, 19)) {
            vk_overhaul_set_cfg(&cfg, 0); // don't persist debug view to totk.ini
        }
        ImGui::Spacing();
        if (ImGui::Button("Reset Defaults (Ultra)")) {
            vk_overhaul_reset_defaults(1);
            return;
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear GI Cache")) {
            vk_overhaul_clear_gi_cache();
        }
        ImGui::Spacing();
        if (ImGui::Button("Run Test (Dump Frame)")) {
            vk_overhaul_run_test();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Dumps this frame's passes and targets to dump/ as PNGs; check totk.log");
    }

    if (changed) {
        vk_overhaul_set_cfg(&cfg, 1);
    }
}
