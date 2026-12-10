# Fix 4 - pipelining CPU prep with GPU execution: analysis only, not started

Audience: the next agent. Nothing here is implemented; no code changed for fix 4.

## Measured state (2560x1440, RTX 4070, in-game overlay)
- Frame 17.6 ms = CPU prep 7.72 ms + GPU ~9 ms + gap. Segments serialize per frame:
  GPU 51% and CPU 33% (~2 of 6 threads pegged) are each ~half the frame, neither saturates.
- Replay spikes ride on the submit thread: worst frames 121.1 / 64.3 / 59.2 ms with replay
  105.1 / 38.1 / 44.5 ms inside them.
- Guest-visible read stalls: sync-ahead 237 waits / 1069.3 ms / longest 13.40 ms;
  queued-replay guest reads block the game thread on fences (vk_backend.c ~718-814,
  DR_READ_TEXELS / DR_GUEST_READ).
- DLSS Quality raises fps => the GPU segment is on the critical path (GPU-bound in the
  segment sense, not in the saturated-counter sense).

## The proposal
Let the guest thread record frame N+1 while frame N executes on the GPU; order presents
with a fence ring instead of draining per frame. Frame time would become
max(CPU, GPU) ~ 9-10 ms instead of the sum ~17.6 ms.

## Viability
- Pieces exist: timeline fences, the replay queue, frame-ahead, deferred copies
  (TOTK_SHADOW_DEFER). Missing: letting the guest run ahead of GPU completion.
- Expected gain: ~57 fps -> ~100-110 fps if prep and GPU overlap cleanly; 1% low also
  improves if replay moves off-thread (TOTK_REPLAY_ASYNC=1).
- Risks, in order of pain:
  1. Guest-visible reads become stale unless served from deferred copies (same class as
     #659 and TOTK_SHADOW_DEFER correctness questions).
  2. Input latency grows ~1 frame unless compensated (#659 complaint class).
  3. Present ordering with immediate presentation needs a careful fence ring.
  4. One more frame of in-flight command buffers/staging (upload scratch pool is 2x64 MiB).
  5. Determinism: capture-hash certification must stay pixel-identical.
- Verdict: viable but a high-risk multi-step refactor. Not worth starting before the cheap
  knobs are exhausted (DLSS Quality, GTAO/shadow/SSR quality, replay async opt-in).

## Steps for the next agent
1. Baseline with existing instrumentation: perf.c 60-frame window line ("render thread
   blocked: pacing/fence/drain/..."), overlay segments, frametime worst-frame fields.
2. Confirm which wait owns the 17.6 ms (pacing vs fence vs drain) before touching anything.
3. Prototype behind TOTK_PIPELINE_AHEAD=0 (default off): guest records N+1 while GPU runs N;
   serve guest reads from deferred copies (reuse the shadow-defer machinery).
4. Fence ring for presents; cap in-flight frames at 1; keep immediate presentation.
5. Certify with tools/capture_hash.py scripted poses: dumps must be pixel-identical.
6. Feel test (latency / uneven motion) before any default flip; rollback stays env-based.

## Changes made so far (short)
- 5301110 vk_dump: menu-test dumps skip _tm doubles and depth PNGs.
- 4d11579 vk_dump: PNG cap gate sized on PNG-scale bytes; test dumps now include the final
  screen pass.
- b6b6d02 overhaul_xegtao: 3x3 depth-weighted smoothing of the GI cache contribution;
  removed the quad-copy stipple lattice. Character stipple at night still open (suspect:
  per-frame jittered writes in overhaul_gi_cache.comp read back on sparse cells).
- Decisions: replay async stays an opt-in A/B (TOTK_REPLAY_ASYNC=1), not a default flip
  (#659 uneven-motion regression on headroom GPUs); shadow-defer rejected as default
  (stale reads); ASTC disk cache rejected (load-time only); wb_eager window widening
  rejected (marginal, ~120 ms/session).
- Pending user-side: overlay knob sweep (GTAO quality, shadow resolution/map size, SSR)
  to find where the GPU segment's mass is.
