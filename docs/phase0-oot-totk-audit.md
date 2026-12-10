# Phase 0 Audit: Switch 2 OoT Remake (Longshot v3.2.0) vs. TotK (1.4.3)

Generated read-only by `archive/tools-phase0-2/oot_audit.py`.

- **TotK RomFS entries:** 304,243
- **Loaded Zstd dictionaries:** 7

---

## 1. Layer A — `Env/GameScene.*.genvb.zs` & `agl` Parameters

### TotK `Env/GameScene.Nin_NX_NVN.genvb.zs`
- Compressed: `1,141,164` bytes -> Decompressed: `6,689,276` bytes, magic: `b'SARC'` (`53415243`)
- SARC entry count: `73`
- Sample entries: `postfx/viewer.baglblm` (508 B), `postfx/viewer.baglccr` (772 B), `postfx/viewer.bagldof` (500 B), `envobj/pl_dragon.baglenv` (1,080 B), `envobj/pl_field.baglenv` (3,160 B), `res/master_cdungeon.skybin` (1,212,416 B), `envobj/iconcapture.baglenv` (940 B), `envobj/d_frequentuse.baglenv` (1,016 B), `envobj/pl_rito.baglenv` (1,876 B), `envobj/pl_dangeon.baglenv` (41,132 B), `postfx/d_frequentuse.bgsdw` (540 B), `envobj/d_pl_test_group.baglenv` (2,808 B), `postfx/common.baglshpp` (368 B), `envobj/common.baglenvset` (524 B), `postfx/common.bgsdw` (400 B), `envobj/pl_stablehostel.baglenv` (1,008 B), `postfx/no_projectionshadow.bgsdw` (540 B), `envobj/charadirectorycapture.baglenv` (824 B), `envobj/common.baglcube` (272 B), `envobj/common.bagllmap` (8,004 B), `postfx/d_frequentuse.baglblm` (496 B), `postfx/d_frequentuse.baglccr` (772 B), `postfx/d_frequentuse.bagldof` (504 B), `postfx/d_frequentuse.baglsky` (500 B), `collect.genvres` (1,253,560 B)

### OoT `Env/GameScene.Nin_Ounce_NVN2.genvb.zs`
- Compressed: `605,223` bytes -> Decompressed: `2,425,984` bytes, magic: `b'SARC'` (`53415243`)
- SARC entry count: `3`
- Sample entries: `gamescene.bgenv` (1,000 B), `res/Master_Field.skybin` (1,212,416 B), `res/master_field.skybin` (1,212,416 B)

### OoT `romfs/agl/` Inventory
| Category | File Count | Sample File | BYML Ver | Key Count | Sample Keys |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `BloomParam` | 5 | `MainField.agl__BloomParam.bgyml` | 7 | 47 | `A`, `B`, `ClampedLuminance`, `Color1`, `Color2`, `Color3`, `Color4`, `ComposePower` |
| `ColorCorrectionParam` | 5 | `MainField.agl__ColorCorrectionParam.bgyml` | 7 | 9 | `$type`, `A`, `B`, `Color`, `Enable`, `G`, `R`, `Saturation` |
| `CubeMapMgrParam` | 3 | `Artwork.agl__CubeMapMgrParam.bgyml` | 7 | 12 | `Enable`, `Far`, `GaussianRepetitionNum`, `Illuminants`, `Name`, `Near`, `Position`, `RenderingRepetitionNum` |
| `DepthOfFieldParam` | 6 | `MainField.agl__DepthOfFieldParam.bgyml` | 7 | 54 | `A`, `B`, `ColorCtrlDepth`, `DepthBlur`, `DepthBlurAdd`, `DofFarMax`, `Doftype`, `Enable` |
| `DirectionalLightParam` | 23 | `dir_add_spec.agl__DirectionalLightParam.bgyml` | 7 | 9 | `Direction`, `Enable`, `Group`, `Intensity`, `Name`, `ViewCoordinate`, `X`, `Y` |
| `EnvObjMgrParam` | 16 | `DeathMountainTrail_Adult.agl__EnvObjMgrParam.bgyml` | 7 | 1 | `EnvObj` |
| `FilterAAParam` | 1 | `ActorCapture.agl__FilterAAParam.bgyml` | 7 | 19 | `AntialiasType`, `DepthMaskFunc`, `DepthMaskReference`, `Enable`, `FxaaDetectEdgeQa`, `FxaaFetchtQa`, `FxaaReprojection`, `FxaaReprojectionMoveLimit` |
| `HemisphereLightParam` | 10 | `dungeon_hemi.agl__HemisphereLightParam.bgyml` | 7 | 7 | `A`, `B`, `G`, `GroundColor`, `Intensity`, `R`, `SkyColor` |
| `LocalExposureParam` | 1 | `MainField.agl__LocalExposureParam.bgyml` | 7 | 6 | `AdaptationRangeExp`, `HighlightsContrast`, `IsEnabled`, `ShadowContrast`, `X`, `Y` |
| `OccludedEffectMgrParam` | 2 | `MainField.agl__OccludedEffectMgrParam.bgyml` | 7 | 3 | `OfxTextureInfos`, `Presets`, `RefTexName` |
| `OfxLensFlarePresetParam` | 1 | `Sun.agl__OfxLensFlarePresetParam.bgyml` | 7 | 58 | `A`, `AngleCenter`, `AnglePower`, `AngleWidth`, `B`, `BaseAxis`, `BlendMode`, `CenterPos` |
| `ProjectorParam` | 7 | `cloud_proj.agl__ProjectorParam.bgyml` | 7 | 15 | `Aspect`, `Enable`, `Far`, `Fovy`, `Group`, `Height`, `Name`, `Near` |
| `ShadowPrePassParam` | 6 | `MainField.agl__ShadowPrePassParam.bgyml` | 7 | 30 | `DynamicShadowFarFadeEnd`, `DynamicShadowFarFadeStart`, `FaceNormalBias`, `IsEnable`, `IsFarDepthTestDist`, `IsPcfSampleNum`, `IsPcfShaderType`, `IsUseDecalAo` |
| `SkyParam` | 2 | `MainField.agl__SkyParam.bgyml` | 7 | 48 | `A`, `AdhocFogAttenGrd`, `AdhocFogAttenMinscaleSky`, `AdhocFogAttenSky`, `AdhocFogColor`, `AdhocFogFar`, `AdhocFogNear`, `AltitudeOffset` |
| `StarParam` | 1 | `MainField.agl__StarParam.bgyml` | 7 | 11 | `ColorRndVariance`, `Enable`, `IntensityMax`, `IntensityRndVariance`, `PointSizeMax`, `SizeRndVariance`, `Star`, `StarNum` |

### TotK Top-Level RomFS Directories (Graphics-Relevant)
- `Env/`: `1` files
- `agl/`: `0` files
- `Shader/`: `13` files
- `Effect/`: `1976` files
- `Bake/`: `10943` files
- `WorldMgr/`: `6` files
- `Foliage/`: `0` files
- `Pack/`: `15080` files

---

## 2. Layer B — `Shader/ApplicationPackage.*.release.sarc.zs` Diff

- **TotK `ApplicationPackage` entries:** `7`
- **OoT `ApplicationPackage` entries:** `10`
- **Shared:** `5` | **OoT-only (Switch 2 additions/renames):** `5` | **TotK-only:** `2`

### OoT-Only `ApplicationPackage` Entries (Potential Switch 2 Upgrades)
- `Foliage.Nin_Ounce_NVN2.bfsha` (1,957,224 B)
- `FoliageShader.sharcb` (5,320,704 B)
- `Model.Nin_Ounce_NVN2.bfsha` (8,014,424 B)
- `SceneMaterial.Nin_Ounce_NVN2.bfsha` (20,712 B)
- `TerrainGround.Nin_Ounce_NVN2.bfsha` (262,528 B)

### Shared `ApplicationPackage` Entries (Size Comparison: TotK vs. OoT)
| Entry | TotK (B) | OoT (B) | Delta |
| :--- | ---: | ---: | ---: |
| `AglShader.sharcb` | 692,224 | 6,377,472 | +5,685,248 |
| `gsys.bgapkginfo` | 140 | 144 | +4 |
| `gsys.bgapkglist` | 212 | 396 | +184 |
| `gsys.bgmsconf` | 4,972 | 5,940 | +968 |
| `gsys.bptclconf` | 352 | 356 | +4 |

### TotK-Only `ApplicationPackage` Entries (first 30)
- `AglLightShader.sharcb` (1,028,096 B)
- `GrassShader.sharcb` (69,632 B)

### Longshot `longshot_shaders.bin`
- Size: `539,080,716` bytes, header (first 32B): `484b5345454430319997000068a70000701f0923fd10f2a501000000d8000000` (`b'HKSEED01'`)

---

## 3. Layer C — `Effect` (`Vfx3`) & `Foliage` Compatibility

- **TotK sample Effect (`Effect/3760114415_1099557074_5044920_D_S.Nin_NX_NVN.esetb.byml.zs`):** BYML v5, size=538,508 B, keys=5
- **OoT `Foliage/` subfolders:** 24
- **TotK `Foliage/` files in `index.json`:** 0

