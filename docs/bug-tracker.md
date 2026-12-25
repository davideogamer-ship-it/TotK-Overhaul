# TotK-Overhaul bug tracker

Living list of known bugs, suspected issues, and verification debt for the
stability phase (feature development frozen 2026-12-11). Status key:
**open** = reproduced or code-confirmed, **verify** = needs in-game test,
**fixed** = landed (kept for history, pruned periodically).

## Open bugs

### B1 — Vis descriptor layout swap (fixed in code, needs soak) — `7d004b9` follow-up
`kPipes` declared vis as `SSSSIU` (image@4, UBO@5); shader has UBO@4 (GiCam),
image@5. Caught by `tools/check_overhaul_bindings.py`. The pass ran anyway
(driver tolerance / push-descriptor path), so impact was latent UB.
**Status:** host string corrected to `SSSSUI`. **Verified 2026-12-24** via `auto_qa.py sweep`: `debug16_sunvis.png` renders cleanly (`2.662 ms`), zero driver errors, expected open-field `contact=1.0` red/orange channel.

### B2 — Character stipple at night (historical, recheck)
Link-at-night stipple lattice. Wide char-pixel blur in composite was the
round-2 fix. ADR-002 notes it "confirmed fixed by user" in an earlier pass,
but the GI-cache sparse-cell mechanism may still bite in other scenes.
**Status:** **verified clean on Great Sky Island (11:05–11:10 PM, 2026-12-24)** — zero stipple lattice on Link, shield, tunic, hair, or rocks in both Native DLAA and DLSS Quality. Depths soak still optional.

### B3 — Water reflection bounce — RESOLVED (three mechanisms, all logged in ADR-002)
1. **Camera race (Phase 8):** live guest-memory camera read racing frame N+1
   under `sync_ahead` (~60px bounce in motion). Fixed: frozen submit-time
   snapshot via `vk_usnap_bytes`.
2. **Depth linearization sawtooth (still-camera 5Hz bounce):** `d_lin*z_far`
   without `z_near` sawtoothed `z_opaque` by 0.90m at 5Hz. Fixed: exact
   `lin_to_z()` in all 10 compute shaders + D32F `z_scene` in water shaders.
3. **Snapshot-mismatch flicker (6a restoration `5d42fde`):** main-hook and
   water-hook Hi-Z builds read *different* depth snapshots; water hook must
   always rebuild its own. A perf dedup guard (`8b28ea5`) briefly skipped the
   rebuild and was reverted — do not re-add without proving identical depth
   images per frame.
**Status:** resolved. Regression watch: any water flicker report → check
Hi-Z snapshot provenance first.

### B4 — PCSS 0019 cost at high `pcss_search` — CLOSED (won't verify)
Search-16/disc-8 rebuilt translator; user-reported Main-ms rise with the
original disc-12 build. **Status:** CLOSED 2026-12-12 by maintainer decision —
considered irrelevant: the shipping/default operating point is search 6, and
the search-10 cost delta is not a concern. The cascade-selective density idea
(SPIR-V branch on layer — per-fragment runtime value, needs a translator
branch, not a loop bound) is shelved; revisit only if a future report shows
Main-ms rises at default settings.

### B6 — Startup tonemapping / local-exposure colour flashes — RESOLVED (user report 2026-12-11, confirmed fixed 2026-12-12)
**Report (verbatim):** "when i enter the game the screen seems to change
tonemapping or local exposure randomly for about a minute or 2 while the
overhaul is turned on and after those initial minutes it remains stable but
it is random flashes of different color processing that happen in the whole
world, it started happening around the implementation of pcss and contact
shadows from the game to the overhaul so it might have to do with the pcss"

- **Window:** first ~1–2 minutes after entering the game; then stable.
- **Scope:** whole-world colour processing (tonemap-like), random flashes.
- **Gate:** overhaul ON (INSERT on). Not reported with overhaul off.
- **Onset correlation (user):** began around the PCSS/contact-shadows move
  into the Overhaul tab (live PCSS/contact keys, `support_in` PCSS params,
  translator 0019). User suspects PCSS; unproven.
- **Current user ini:** `hdr = 1`, `overhaul_lexp = 1`, strength 100 — both
  HDR tonemap swap and local exposure are live suspects (see below).

**Code-derived suspects to discriminate (not yet reproduced):**
1. **HDR tonemap shader swap (`vk_hdr.c`):** swap is per compiled variant;
   variants compiling during the first minutes can flip individual passes
   between game tonemap and `hdr_tonemap.frag`. Log line
   `hdr: the game's tonemap shader runs as shaders/hdr_tonemap.frag (N so far)`
   counts swaps — correlate timestamps with flashes.
2. **Local exposure arming (`vk_dlaa.c` LEX job):** LEX only arms on frames
   where `D.bloom` is detected; during startup bloom detection/DLSS feature
   creation can step in/out, toggling the EV pass frame-to-frame.
3. **PCSS support-buffer settle (`vk_exec_draw.c`):** `support_in` now carries
   PCSS params + per-cascade factors; refills occur while camera/cascade
   measurements settle after load. A wrong transient factor would change
   shadow darkness globally, not hue — less consistent with a tonemap look.
4. **DLSS feature recreation:** preset/mode recreation during startup resets
   DLSS history (`D.reset`), which can flash exposure/colour for a few frames
   per recreation.

**Discriminators to run:** (a) LEX off, HDR on → flashes? (b) LEX on, HDR off
→ flashes? (c) PCSS 0 + contact 0 (or INSERT off) → flashes? (d) capture log
timestamps of `hdr:` swap count, DLSS feature creation and LEX `LocalExp`
ms during the window. F8 flight dump during a flash would pin the pass.
**Evidence update (2026-12-12, code + latest log):** the LEX suspect is now
code-confirmed as a real arming gap. With `dlaa_effects_after = 1`, DLSS can
end the scene at `effects_point()` (`D.done = 1`) without `D.bloom` ever
being set; LEX was gated on `D.bloom`, so it was skipped on those frames and
toggled as `fx_steady` built/broke during startup — matching the 1–2 minute
whole-frame EV flash window. Latest log rules out the other suspects as
primary causes: HDR tonemap swap count stays at 1, DLSS feature creation
occurs once, no preset recreations. Fix landed: LEX now arms on
`D.armed && D.ended` (still after VFX-GI, still once per frame); bloom-path
ordering is unchanged because `D.bloom` is set before DLSS returns there.
Separate log-noise bug also fixed: PCSS log de-dup state now resets when
`pct == 0` (INSERT-off zeroing), so re-enable logs exactly once instead of
bursting on INSERT cycles.
**Status:** RESOLVED — user-confirmed fixed in-game 2026-12-12 (flashes gone,
image otherwise unchanged, stable). Full evidence chain + fix rationale in
ADR-002 Phase 16. Regression watch: if whole-frame EV flashes recur, check
LEX arming cadence first, then HDR swap count, then DLSS recreations.

### B5 — Toggle/INSERT interactions (recently reworked) — RESOLVED
INSERT now zeroes/restores PCSS+contact live; tab toggles write base keys
directly. **Status:** RESOLVED 2026-12-12 — the verification matrix
(INSERT off/on × tab toggle off/on × apply-mode staged/immediate) was soaked
in-game and passed (user-confirmed). Known-good path documented in
overhaul_tab.cpp. Static trace had found a mirror-sync hazard: Screen-tab
writes canonical keys while the Overhaul tab edited cached mirrors, so a
later struct commit could overwrite a Screen change. Fixed by refreshing
mirrors before drawing, guarded so effective zeroes (feature off / INSERT off)
do not erase stored slider values.

### B7 — DLSS Quality (1704x960) horizontal water reflection cutoff at y=512 + sub-native blur
At `1704x960` (DLSS Quality), water reflections cut off at a straight horizontal
line at `y = 512` (53.33% of height). Debug 15 shows the missing water band as
yellow (`|z_scene - z_opaque| <= 0.008` and `!is_gbuf_water`), whereas Native
`2560x1440` detects water all the way to the far shore. Sub-native DLSS also
appears overly blurry. Architectural difference: at sub-native DLSS
(`D.color.width < o[0]`), `vk_overhaul_water_exec` runs at the scaling pass
(after bloom/VFX/LEX) rather than at `bloom_start`.
**Status:** **RESOLVED** (2026-12-13) — water cutoff fixed (`7df6f54`: NVN physical pool aliasing of `gbuf3` rows `y=0..511` before the sub-native scaling pass prevented by snapshotting `gbuf3`/`gbuf0`/`lin_depth` during `vk_overhaul_exec` when `scene.width < out_w`; user-confirmed working down to DLSS Ultra Performance) and sub-native blur fixed (`78ff61d`: stacking `vk_overhaul_lod_bias()` in `sampler_for()` key alongside `dlss_bias`; user-confirmed).

### B8 — Sword-over-water ghosting persists on 0.5.2
User confirmed sword/Link fast-movement ghosting over water reflections (jumping,
unsheathing/swinging sword, independent of camera motion) still reproduced on
0.5.2. Root cause: when a fast-moving character/sword reflection vacated a water
pixel, `overhaul_water_apply.comp` gated its dilation on `abs(meta_x) < 0.05`
(skipping whenever a cliff/tree reflection was behind Link) and had no signal
for pixels vacated >2 px/frame, so `dlss_mask` stayed 0 and DLSS/DLAA blended
its stale internal history over zero-MV water. Fix: `overhaul_water_resolve.comp`
now encodes a 1-frame `just_vacated` flag (`2.0 + conf`) in `water_hist_out.a`
whenever `prev_was_char && !hit_is_char` (checked at both reprojected `puv` and
screen-space `px`), and `overhaul_water_apply.comp` sets `refl_reactive = 0.95`
on active char hits, `just_vacated` pixels, and an unconditional 3x3 dilation.
Follow-up (screenshot): foreground sword/body disocclusion over water also
caused a 12-frame dark reflection fade-in hole (`out_conf = cur_conf * 0.45`
when `!have_hist`) and a 35% leftover DLSS trail (`dlaa_mv.comp` `char_bias =
0.65`). Fixed by recovering solid disoccluded hits (`mean_conf > 0.55 &&
c_raw.a > 0.55`) at full `cur_conf` immediately and boosting `prev_m > 0.05`
water pixels to `0.95` in `dlss_mask`.
**Status:** **RESOLVED (2026-12-24)** — initial fix (`398b96c`, `ba66f47`, `f2ad793`) left residual vertical leg/elbow-disocclusion streaks on fast jumps/swings over water (`slot_01` 12-frame burst `cmp_pre_f11.png`). Root cause: when foreground geometry vacated a water pixel, `!is_water` had written `0.0` into `water_hist_out` so `prev_was_char` was false, and `overhaul_water_apply.comp`'s `3×3` dilation only checked `water_meta_in`. Fixed by flagging foreground disocclusion (`just_disoccl = hist_ok && abs(h_same_a) < 0.01 && z_w < 35.0`) as `2.0 + conf` in `overhaul_water_resolve.comp` and expanding reactive dilation in `overhaul_water_apply.comp` to a 12-tap 2-px diamond checking `water_ssr_in` (`< -0.005 || >= 1.5`) + inner `3×3` `water_meta_in`. Re-verified on exact `slot_01` boulder (`0295 -1565`) `Y → X → Y` 16-frame burst (`cmp_post_f11.png`): residual vertical ghost streaks eliminated, `water_ms` unchanged (`0.449 ms` vs `0.455 ms`). *(The curling white ring under Link's elbow in `f06.png` is vanilla TotK's unsheathe air-puff particle, identical at 1:10 AM and 5:40 AM.)*

### Frame dump 2026-12-12 (dawn field, 05:15–07:15, user-triggered, normal view + debug views)
Numeric pass analysis (`run/dump/`, 394 images): **no NaNs anywhere** (`nan 0`
on every `images.txt` line), HDR light-target maxima sane (pre-overhaul
10.75 → post-overhaul 3.78, i.e. the composite is compressing highlights, not
blowing out), and mean luminance decreases monotonically through the chain
(73.8 → 70.2 → 63.7 → 59.5 → 59.3 → 59.7 PNG-encoded units) — the overhaul is
darkening/occluding as designed, final sRGB pass healthy (126.5/117.3/82.5,
1.1% clipped whites = sky/sun only). Config at dump: Ultra preset, gate 100,
vis_mode 1, vis_contact 60, LEX on@50, HDR on, DLAA/K, effects_after on,
PCSS/contact 60.
Observations: (1) the screenshots' heavy fog wash at dawn is the VolFog look
(debug 5 territory), not a tonemap fault — whites are sky/sun, blacks are
unlit ground at 5 AM; (2) debug 16's red contact channel pinned ~1.0 is
expected in open field (contact only fires within ~2 m of sun-facing
geometry); (3) nothing in the dump contradicts B1's fix. No new bugs from
this dump. Still worth an in-game A/B: VolFog strength at dawn vs noon to
confirm the wash is authored fog, not over-injection.

## Verification debt (no known bug, unproven areas)

- **V1 — Night over-darkening:** **VERIFIED on GSI night (2026-12-24, `build/qa-verify-v`):** `dark_pct` (`luma < 12`) is `0.0128%` at `shadow_gate=100` vs `0.0216%` at `gate=0` — zero black crush. *Perf note:* `overhaul_vis.comp` (`gate=100` vs `0`) accounts for `~0.95 ms` (`2.934 → 1.984 ms`) at 1440p Native DLAA. Cave/Depths moonlight save still optional.
- **V2 — VFX occlusion:** live toggle `100 vs 0` stable (`2.960 vs 2.958 ms`, `0` errors, 2026-12-24); **needs a save with a torch/fire behind a wall** to verify occlusion darkening visually.
- **V3 — Volumetric 3D shafts:** night volumetric fog buffer (`v3_debug5_volfog.png`) verified clean (zero banding/NaNs, 2026-12-24); **daytime forest canopy shafts** still need a low-sun forest save.
- **V4 — Soft contact vs legacy:** **PASS (2026-12-24, `build/qa-verify-v`):** restart A/B (`TOTK_CONTACT_SOFT=0` vs `1`) 2× zoomed crops around Link's feet/grass/shield show zero acne and zero halos (`gpu_ms 2.934 ms` soft vs `3.148 ms` legacy).
- **V5 — Auto-preset ladder:** **PASS (2026-12-24, `build/qa-v5v6`):** with `auto_budget=100` (`1.00 ms`), ladder reported `preset_auto=1`, `preset_auto_ms=2.613 ms`, and cleanly stepped Ultra (`2`) → Balanced (`1`).
- **V6 — Apply-mode staged:** **PASS live toggle (2026-12-24, `build/qa-v5v6`):** `apply_mode=0` toggled cleanly without mutating `totk.ini` and restored `1`.
- **V7 — DLSS mode switching:** **PASS (2026-12-24, `build/qa-sweep`):** live `DLAA → Quality → DLAA` (`2560×1440 → 1704×960 → 2560×1440`) reused cached DLAA (`2` creates total), halved Overhaul cost (`gpu_ms 2.930 → 1.398`, `water_ms 0.426 → 0.175`), clean `debug15_quality.png`, and `415`-entry pass dump with **`0` NaNs, `0` Infs**.

### B9 — 60-second load-in transient shadow / black-artifact pop-in
**Report (2026-12-13):** During the first ~60 seconds after loading into the world, brief (1–2 frame) pop-in shadows or black artifacts appear on screen.
- **Gates:** Persists with Frame Generation OFF (independent of DLSS-G / FSR FG). Disappears when Overhaul is toggled OFF (`INSERT`). Becomes much subtler (but still slightly present) when PCSS, Contact Shadows, XeGTAO, and SSSR are toggled off individually.
- **Status:** **open (unreproduced, watch)** — tested across **3,693 automated in-world frames (2026-12-24)** using `watch_spikes` (`TOTK_AGENT_CTL`, every real frame checked for mean luma, dark %, and 8×8 tile drop):
  1. `build/qa-b9` (warm cache, static camera, Native DLAA, DLSS-G ON, SDR): `1,766` in-world frames, **`0` spikes**, `max_tile_drop = 5.992`.
  2. `build/qa-b9-cold` (`TOTK_PIPE_PREBUILD=0`, `TOTK_FRAME_GEN=off`, camera pan + walk, SDR): `1,809` frames, **`0` spikes**, `max_tile_drop = 8.67`, `draws skipped = 0`.
  3. `build/qa-b9-hdr` (`TOTK_PIPE_PREBUILD=0`, `TOTK_HDR=1`, `TOTK_FRAME_GEN=off`, camera pan, HDR10): `118` frames, **`0` spikes**, `max_tile_drop = 7.5`, `hdr_tonemap.frag (1 so far)`.
  Likely mitigated by `v0.5.3`/`v0.5.4` sync/pipeline improvements and the `B6` LEX fix, or requires a cold GPU driver shader cache / specific daytime geometry. *(Side note: Link's brief orange tint in `agent-test/shot1.png` was confirmed to be vanilla TotK's 1-heart low-health pulse — reproduced with Overhaul OFF.)*

## Fixed (history)

- **F1 (audit)** — `dep_mid` src masks lacked reader accesses (WAR hazard vs
  GI inject + composite). Fixed `7d004b9`.
- **F2 (audit)** — local-exposure storage-image format `rgba16f` vs bound
  B10G11R11 view (UB). Fixed `7d004b9`.
- **F4 (audit)** — UBO ring 32→64 slots. `7d004b9`.
- **F5 (audit)** — `ensure_target_fmt` reuse ignored format. `7d004b9`.
- **Water Hi-Z double-build** — guard added `8b28ea5`, **reverted**: the two
  hooks read different depth snapshots (see B3.3); unconditional rebuild is
  load-bearing. Image-scoped mip barriers from that batch kept.
- **`support_in` typo** — `in[0]` used `pass_h`; plus 4×/draw redundant
  calls memoised. `b64c749` / `8b28ea5`.
- **PCSS log spam** — float-equality de-dup flicker (105 identical lines).
  `b382870`.
- **Contact layout bindingCount=3 with 5 bindings** — soft-mode G-buffer
  bindings missing. Fixed in live-settings rework (`d93167e` batch).
- **Stale `run/` exe masking new builds** — build now auto-deploys with
  loud failure. `d93167e`.
- **B6 startup colour flashes** — LEX gated on `D.bloom` skipped frames where
  DLSS ended at the effects point; armed on `D.ended` instead (`f235eb9`,
  ADR-002 Phase 16). PCSS log de-dup reset on zero in the same commit.
- **Stale 0.5.1 lifted objects (version-string drift)** — source merged to
  0.5.2 on Dec 10 but the fast-relink cache (`F:/Games/TOTK/build-cache`)
  still held Dec 4 objects, so the overlay/log read `0.5.1+889da4e7`.
  Refreshed by re-lift + `build_game.py` v143 rebuild + fast relink
  2026-12-12 (backup in `build/backup-pre052/`, branch
  `backup/pre-052-refresh-20261212`). Overlay now reads 0.5.2. See
  ADR-002 Phase 17.
- **Descriptor drift guard** — `tools/check_overhaul_bindings.py` now runs in
  `build_overhaul.py`, `build_game.py`, the pre-commit hook and CI. It caught
  the vis layout swap and is regression-tested against the F2 format drift.
