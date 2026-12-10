# Phase 1 Numerical Optical Parameter Diff: TotK (1.4.3) vs. Switch 2 OoT Remake

- TotK `GameScene.Nin_NX_NVN.genvb.zs` Zstd dict: `zs.zsdic`
- OoT `GameScene.Nin_Ounce_NVN2.genvb.zs` Zstd dict: `zs.zsdic`

---

## SkyParam (`postfx/master_field.baglsky` vs. `SkyParam/MainField`)

- Matched `34` parameters (`8` differ).

| Parameter | TotK Value | OoT Switch 2 Value | Status |
| :--- | :--- | :--- | :---: |
| `adhoc_fog_atten_grd` (`AdhocFogAttenGrd`) | `4` | `4` | same |
| `adhoc_fog_atten_minscale_sky` (`AdhocFogAttenMinscaleSky`) | `0.3` | `0.3` | same |
| `adhoc_fog_atten_sky` (`AdhocFogAttenSky`) | `0.764295` | `0.764295` | same |
| `adhoc_fog_color` (`AdhocFogColor`) | `(0.585, 1, 0.806, 0.15923)` | `(0.26404, 0.38148, 0.23314, 0)` | **DIFF** |
| `adhoc_fog_far` (`AdhocFogFar`) | `300` | `300` | same |
| `adhoc_fog_near` (`AdhocFogNear`) | `0` | `0` | same |
| `dynamic_color` (`DynamicColor`) | `(1, 0.92157, 0.85, 18)` | `(0.81569, 0.93333, 1, 1)` | **DIFF** |
| `dynamic_mie_amplifier` (`DynamicMieAmplifier`) | `12` | `1800` | **DIFF** |
| `dynamic_mie_symmetrical_prop` (`DynamicMieSymmetricalProp`) | `0.75` | `0.75` | same |
| `dynamic_rayleigh_amplifier` (`DynamicRayleighAmplifier`) | `1` | `1` | same |
| `flg` (`Flg`) | `100` | `100` | same |
| `ground_color` (`GroundColor`) | `(0.5, 0.4, 0.3, 0)` | `(0.5, 0.4, 0.3, 1)` | **DIFF** |
| `mie_amplifier_rendering` (`MieAmplifierRendering`) | `8` | `8` | same |
| `mie_base_height` (`MieBaseHeight`) | `2` | `2` | same |
| `mie_scattering_coeff` (`MieScatteringCoeff`) | `0.00183` | `0.00183` | same |
| `mie_symmetrical_prop` (`MieSymmetricalProp`) | `0.8` | `0.8` | same |
| `mie_symmetrical_prop_rendering` (`MieSymmetricalPropRendering`) | `0.85` | `0.85` | same |
| `rayleigh_amplifier_rendering` (`RayleighAmplifierRendering`) | `1` | `1` | same |
| `rayleigh_base_height` (`RayleighBaseHeight`) | `24` | `24` | same |
| `render_sun_intensity` (`RenderSunIntensity`) | `100` | `100` | same |
| `render_sun_lerp` (`RenderSunLerp`) | `1` | `1` | same |
| `render_sun_size` (`RenderSunSize`) | `1` | `1` | same |
| `scatter_fog_atten` (`ScatterFogAtten`) | `40` | `30` | **DIFF** |
| `scatter_fog_density` (`ScatterFogDensity`) | `0.85` | `0.85` | same |
| `scatter_fog_far` (`ScatterFogFar`) | `30000` | `15000` | **DIFF** |
| `scatter_fog_horz` (`ScatterFogHorz`) | `2.5` | `2.5` | same |
| `scatter_fog_near` (`ScatterFogNear`) | `0` | `0` | same |
| `static_mie_base_height` (`StaticMieBaseHeight`) | `1` | `1` | same |
| `static_mie_scattering_coeff` (`StaticMieScatteringCoeff`) | `0.0018` | `0.0018` | same |
| `static_mie_symmetrical_prop` (`StaticMieSymmetricalProp`) | `0.8` | `0.8` | same |
| `static_rayleigh_base_height` (`StaticRayleighBaseHeight`) | `15` | `5` | **DIFF** |
| `static_rayleigh_scattering_coeff` (`StaticRayleighScatteringCoeff`) | `(0.00411, 0.011275, 0.028364)` | `(0.00411, 0.011275, 0.028364)` | same |
| `sun_color` (`SunColor`) | `(1, 0.86, 0.68, 18)` | `(1, 0.86, 0.68, 18)` | same |
| `version` (`Version`) | `2` | `3` | **DIFF** |

## BloomParam (`postfx/master_field.baglblm` vs. `BloomParam/MainField`)

- Matched `40` parameters (`7` differ).

| Parameter | TotK Value | OoT Switch 2 Value | Status |
| :--- | :--- | :--- | :---: |
| `clamped_luminance` (`ClampedLuminance`) | `64` | `10` | **DIFF** |
| `color1` (`Color1`) | `(1, 1, 1, 0.5)` | `(1, 1, 1, 1)` | **DIFF** |
| `color2` (`Color2`) | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | same |
| `color3` (`Color3`) | `(1, 0.48, 0.3, 1)` | `(1, 1, 1, 1)` | **DIFF** |
| `color4` (`Color4`) | `(1, 0.48, 0.3, 0)` | `(1, 1, 1, 1)` | **DIFF** |
| `depth_gain_end` (`DepthGainEnd`) | `1000` | `1000` | same |
| `depth_gain_start` (`DepthGainStart`) | `0` | `0` | same |
| `depth_gain_value` (`DepthGainValue`) | `1` | `1` | same |
| `depth_gain_value_start` (`DepthGainValueStart`) | `1` | `1` | same |
| `depth_offset_end` (`DepthOffsetEnd`) | `20000` | `20000` | same |
| `depth_offset_start` (`DepthOffsetStart`) | `19999` | `19999` | same |
| `depth_offset_value` (`DepthOffsetValue`) | `0` | `0` | same |
| `depth_offset_value_start` (`DepthOffsetValueStart`) | `1` | `1` | same |
| `edit_type` (`EditType`) | `0` | `0` | same |
| `enable` (`Enable`) | `True` | `True` | same |
| `enable_clamped_luminance` (`EnableClampedLuminance`) | `True` | `True` | same |
| `enable_depth_clamp` (`EnableDepthClamp`) | `False` | `False` | same |
| `enable_depth_gain` (`EnableDepthGain`) | `False` | `False` | same |
| `enable_depth_offset` (`EnableDepthOffset`) | `False` | `False` | same |
| `enable_luminance_offset` (`EnableLuminanceOffset`) | `False` | `False` | same |
| `enable_shaft_d` (`EnableShaftD`) | `False` | `False` | same |
| `ex_iteration` (`ExIteration`) | `2` | `2` | same |
| `ex_type` (`ExType`) | `0` | `0` | same |
| `expand` (`Expand`) | `1` | `1` | same |
| `finalblend` (`Finalblend`) | `1` | `1` | same |
| `finalgather` (`Finalgather`) | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | same |
| `intensity` (`Intensity`) | `0.1` | `0.02` | **DIFF** |
| `luminance_intensity` (`LuminanceIntensity`) | `0` | `0` | same |
| `shaft_d_end` (`ShaftDEnd`) | `1000` | `1000` | same |
| `shaft_d_start` (`ShaftDStart`) | `0` | `0` | same |
| `shaft_d_value` (`ShaftDValue`) | `1` | `1` | same |
| `shaft_d_value_start` (`ShaftDValueStart`) | `1` | `1` | same |
| `shaft_expand` (`ShaftExpand`) | `1` | `1` | same |
| `shaft_finalgather` (`ShaftFinalgather`) | `(1, 0.935, 0.833, 1)` | `(1, 0.935, 0.833, 1)` | same |
| `shaft_intensity` (`ShaftIntensity`) | `0.1` | `0.1` | same |
| `shaft_threshhold` (`ShaftThreshhold`) | `2` | `2` | same |
| `shaft_threshold_range` (`ShaftThresholdRange`) | `0.1` | `0.1` | same |
| `threshhold` (`Threshhold`) | `2` | `3` | **DIFF** |
| `threshhold_balance` (`ThreshholdBalance`) | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | same |
| `threshold_range` (`ThresholdRange`) | `0.1` | `1` | **DIFF** |

## DepthOfFieldParam (`postfx/master_field.bagldof` vs. `DepthOfFieldParam/MainField`)

- Matched `30` parameters (`7` differ).

| Parameter | TotK Value | OoT Switch 2 Value | Status |
| :--- | :--- | :--- | :---: |
| `color_ctrl_depth` (`ColorCtrlDepth`) | `(1000, 2000, 3000, 4000)` | `[1000.0, 2000.0, 3000.0, 4000.0]` | **DIFF** |
| `depth_blur` (`DepthBlur`) | `True` | `True` | same |
| `depth_blur_add` (`DepthBlurAdd`) | `3` | `3` | same |
| `dof_far_max` (`DofFarMax`) | `24500` | `5600` | **DIFF** |
| `enable` (`Enable`) | `True` | `True` | same |
| `enable_color_control` (`EnableColorControl`) | `False` | `False` | same |
| `enable_color_reverse` (`EnableColorReverse`) | `True` | `True` | same |
| `enable_dof_far_max` (`EnableDofFarMax`) | `True` | `False` | **DIFF** |
| `enable_indirect_from_full` (`EnableIndirectFromFull`) | `False` | `False` | same |
| `enable_reduce_draw` (`EnableReduceDraw`) | `False` | `False` | same |
| `enable_vignetting_blur` (`EnableVignettingBlur`) | `False` | `False` | same |
| `enable_vignetting_color` (`EnableVignettingColor`) | `False` | `False` | same |
| `end` (`End`) | `6000` | `1000` | **DIFF** |
| `far_enable` (`FarEnable`) | `True` | `True` | same |
| `far_end` (`FarEnd`) | `3000` | `3000` | same |
| `far_mul_color` (`FarMulColor`) | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | same |
| `far_start` (`FarStart`) | `-70713.4` | `-70703.4` | **DIFF** |
| `indirect_depth_cancelenable` (`IndirectDepthCancelenable`) | `True` | `True` | same |
| `indirect_enable` (`IndirectEnable`) | `False` | `False` | same |
| `indirect_scale` (`IndirectScale`) | `0.2` | `0.2` | same |
| `indirect_tex_rotate` (`IndirectTexRotate`) | `0` | `0` | same |
| `indirect_tex_scale` (`IndirectTexScale`) | `(1, 1)` | `(1, 1)` | same |
| `indirect_tex_trans` (`IndirectTexTrans`) | `(0, 0)` | `(0, 0)` | same |
| `level` (`Level`) | `0.7` | `1` | **DIFF** |
| `near_enable` (`NearEnable`) | `False` | `False` | same |
| `saturate_min` (`SaturateMin`) | `1` | `1` | same |
| `start` (`Start`) | `4000` | `0` | **DIFF** |
| `vignetting_blend` (`VignettingBlend`) | `0` | `0` | same |
| `vignetting_blur` (`VignettingBlur`) | `1` | `1` | same |
| `vignetting_color` (`VignettingColor`) | `(0, 0, 0, 0.75)` | `(0, 0, 0, 0.75)` | same |

## ColorCorrectionParam (`postfx/master_field.baglccr` vs. `ColorCorrectionParam/MainField`)

- Matched `1` parameters (`1` differ).

| Parameter | TotK Value | OoT Switch 2 Value | Status |
| :--- | :--- | :--- | :---: |
| `enable` (`Enable`) | `True` | `False` | **DIFF** |

## ShadowPrePassParam (`postfx/common.baglshpp` vs. `ShadowPrePassParam/Common`)

- Matched `1` parameters (`0` differ).

| Parameter | TotK Value | OoT Switch 2 Value | Status |
| :--- | :--- | :--- | :---: |
| `is_enable` (`IsEnable`) | `True` | `True` | same |

## Precomputed Sky Scattering LUT (`res/Master_Field.skybin`)

- TotK `Master_Field.skybin == master_field.skybin`: `True`
- OoT `Master_Field.skybin == master_field.skybin`: `True`
- **Size:** `1,212,416` bytes (`606,208` float16 values)
- **TotK float16:** min=`0`, max=`3.998`, NaN/Inf=`0`
- **OoT float16:** min=`0`, max=`4.5664`, NaN/Inf=`0`
- **Diff:** `463,725` / `606,208` non-zero deltas, max_abs=`3.3574`, RMS=`0.27234`

