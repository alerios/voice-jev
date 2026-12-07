# Local density measurement (Plan 2, Task 9)

Question: did the batched Silero VAD, the single playout clock per process and the W-worker launcher raise the number of
calls one voice-app core carries by 5x or more? **Verdict: below gate (about 1.4x at best).**

## Setup

- Hardware: 14 logical cores, 30 GB RAM, one host running everything (call-engine in docker, SIPp in docker, voice-app,
  Decision Engine). Other desktop load was present; the runs were capped by a memory-limited systemd scope.
- Calls: SIPp `voicejev` scenario with the `yes-book-it` clip, `-l N -r max(N/10,1) -m 3N`. TTS and the Decision Engine
  profile are mocks (`TTS_PROVIDER=mock`, `mock-confirm-yes`): no vendor is called.
- "Before": voice-jev at `59b0cf9` (main before Plan 2), one uvicorn process. "After": branch `feat/voice-app-density`.
- Metric: `calls / voice-app core` = N / (mean summed voice-app CPU% over the held phase / 100); voice-app CPU is the sum
  over its worker processes (pidstat, 1 s samples).
- call-engine image: rebuilt by the ladder on each run (the ladder always runs `compose up --build`).

## Commands

```
cd <media-engine>
LOAD_RESULTS_DIR=<out> VOICE_JEV_DIR=<voice-jev checkout or before-worktree> VOICEAPP_WORKERS=<1|4> \
  TTS_PROVIDER=mock E2E_SIP_PORT=15060 NO_BUILD=1 \
  bash tests/load/load_ladder.sh --no-stop-at-first-fail mock-confirm-yes <steps>
# steps: 25 50 100 150 for before and after W=1; 25 50 100 150 200 300 for after W=4
```

## Results

### Before (one process)

| N | started | completed | booked % | SIP rejects | playout dropped | first prompt p50/p95 ms | speech end->decision p50/p95 ms | call-engine CPU% p95 / RSS MB | voice-app CPU% p95 / RSS MB | decision-engine CPU% p95 / RSS MB | voice-app workers | calls / voice-app core | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 75 | 75 | 100.0 | 0 | 0 | 0 / 4 | 11 / 13 | 20 / 76 | 25 / 171 | 1 / 132 | 1 | 110.6 | PASS |
| 50 | 150 | 150 | 100.0 | 0 | 0 | 2 / 8 | 12 / 17 | 38 / 101 | 44 / 191 | 2 / 132 | 1 | 124.3 | PASS |
| 100 | 300 | 300 | 100.0 | 0 | 0 | 6 / 16 | 18 / 35 | 74 / 136 | 90 / 231 | 4 / 132 | 1 | 132.2 | FAIL: call-engine CPU 74% >= 70% |
| 150 | 450 | 450 | 100.0 | 0 | 0 | 24 / 157 | 74 / 797 | 115 / 170 | 100 / 227 | 7 / 132 | 1 | 151.0 | FAIL: call-engine CPU 115% >= 70% |

### After, one worker (batched VAD + one playout clock)

| N | started | completed | booked % | SIP rejects | playout dropped | first prompt p50/p95 ms | speech end->decision p50/p95 ms | call-engine CPU% p95 / RSS MB | voice-app CPU% p95 / RSS MB | decision-engine CPU% p95 / RSS MB | voice-app workers | calls / voice-app core | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 75 | 75 | 100.0 | 0 | 0 | 0 / 1 | 12 / 13 | 19 / 71 | 18 / 149 | 1 / 98 | 1 | 146.4 | PASS |
| 50 | 150 | 150 | 100.0 | 0 | 0 | 1 / 3 | 12 / 15 | 37 / 94 | 33 / 171 | 2 / 98 | 1 | 163.0 | PASS |
| 100 | 300 | 300 | 100.0 | 0 | 0 | 1 / 5 | 15 / 19 | 71 / 129 | 62 / 194 | 4 / 96 | 1 | 183.1 | FAIL: call-engine CPU 71% >= 70% |
| 150 | 450 | 450 | 100.0 | 0 | 0 | 1 / 9 | 20 / 30 | 124 / 169 | 100 / 210 | 6 / 97 | 1 | 168.3 | FAIL: call-engine CPU 124% >= 70% |

### After, four workers

| N | started | completed | booked % | SIP rejects | playout dropped | first prompt p50/p95 ms | speech end->decision p50/p95 ms | call-engine CPU% p95 / RSS MB | voice-app CPU% p95 / RSS MB | decision-engine CPU% p95 / RSS MB | voice-app workers | calls / voice-app core | result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 75 | 75 | 100.0 | 0 | 0 | 0 / 1 | 11 / 17 | 20 / 70 | 34 / 656 | 1 / 117 | 4 | 81.3 | PASS |
| 50 | 150 | 150 | 100.0 | 0 | 0 | 0 / 1 | 11 / 13 | 37 / 93 | 52 / 685 | 2 / 117 | 4 | 105.2 | PASS |
| 100 | 300 | 300 | 100.0 | 0 | 0 | 0 / 2 | 12 / 15 | 77 / 129 | 90 / 746 | 4 / 117 | 4 | 123.8 | FAIL: call-engine CPU 77% >= 70% |
| 150 | 450 | 450 | 100.0 | 0 | 0 | 0 / 3 | 14 / 18 | 138 / 168 | 143 / 781 | 6 / 118 | 4 | 119.4 | FAIL: call-engine CPU 138% >= 70% |
| 200 | 600 | 600 | 100.0 | 0 | 0 | 1 / 5 | 17 / 24 | 204 / 196 | 207 / 808 | 9 / 118 | 4 | 106.6 | FAIL: call-engine CPU 204% >= 70% |
| 300 | 900 | 900 | 100.0 | 0 | 0 | 2 / 17 | 28 / 63 | 298 / 249 | 266 / 840 | 16 / 119 | 4 | 119.6 | FAIL: call-engine CPU 298% >= 70% |

Criteria (Pass 1): booked >= 99% of started, no SIP rejects, no dropped playout frames, speech end to decision p95 under
800 ms, call-engine CPU p95 under 70% (100 = one core).

## Gain

| N | before | after W=1 | gain W=1 | after W=4 | gain W=4 |
|---|---|---|---|---|---|
| 25 | 110.6 | 146.4 | 1.32x | 81.3 | 0.74x |
| 50 | 124.3 | 163.0 | 1.31x | 105.2 | 0.85x |
| 100 | 132.2 | 183.1 | 1.39x | 123.8 | 0.94x |
| 150 | 151.0 | 168.3 | 1.11x | 119.4 | 0.79x |

Highest step that passed in all three runs: N=50, gain 1.31x (W=1) and 0.85x (W=4). N=100 and above fail the ladder
only on the call-engine CPU criterion (71-77% against the 70% limit at N=100; the engine passes every other criterion up
to N=300), not on voice-app, so the table also gives them: the best gain anywhere is 1.39x. The W=4 launcher is not
denser per core than W=1; it only spreads the same work over more cores (voice-app RSS about 4x).

**Verdict: below gate** (needs >= 5x). No tuning was done.

## Where the voice-app CPU goes (py-spy, after, W=1, N=100)

`py-spy record --subprocesses -r 50` of the single voice-app process under the N=100 step (raw samples kept privately).
Shares of non-idle samples:

- About 23% in the batched ONNX `Session.run` on the VAD thread (17.6% in the call itself plus its worker-thread
  wrapper), so VAD inference is a quarter of the process, not the dominant cost.
- About 23% leaf time in the asyncio event loop run itself (select/callback dispatch) and 5% in the WebSocket send path
  (uvicorn sansio `send`), plus JSON encoding of the listen metadata and the per-frame `feed_media` / `TurnDetector`
  / `Pacer._tick` Python bookkeeping at 1-1.5% each.
- The rest is a long tail of per-frame Python (starlette/uvicorn websocket receive and send, middleware, JSON).

Reading: the per-call cost is dominated by per-20 ms-frame Python and WebSocket work (50 frames/s each way per call),
not by VAD. Batching removed the per-call ONNX cost but not that floor. At W=4 each worker holds a quarter of the calls,
so the batches are 4x smaller and the per-call figure drops (hypothesis, not separately measured). Next candidates are
reducing per-frame work (coalescing frames, a lighter WebSocket path) or moving frame handling out of Python; the
engine's own CPU (about 0.7 core per 100 calls) is the next ceiling on this host regardless.

## Caveats

- One host: SIPp, call-engine and voice-app compete for the same 14 cores.
- Held-phase means are from 1 s pidstat samples over a short (~20-40 s) window; single runs, no repeats.
- Mock TTS makes voice-app cheaper than with a real provider; the gain ratio is what matters.

# Engine VAD and paced playout

With the engine offering `capabilities.vad` and `capabilities.marks`, the engine runs Silero VAD (batched, in Rust) and
paces whole prompts, so voice-app receives speech events plus one clip per utterance and sends each prompt once with a
mark, instead of handling 50 frames/s in each direction.

## Setup

Same host, ladder, clip and mocks as above (`TTS_PROVIDER=mock`, `mock-confirm-yes`, SIPp `-l N -r max(N/10,1) -m 3N`),
one voice-app process (`VOICEAPP_WORKERS=1`, uvicorn), call-engine image from branch `feat/engine-vad` with the VAD model
and the default `VAD_THREADS` (3 on 14 cores). Three runs, steps 25 50 100 150 200 300. The ladder's pass criteria now
also require zero skipped VAD chunks, zero event-queue overflows and zero VAD errors, and the call-engine CPU limit is
70% of the box (980% on 14 cores).

## Results (median of three runs; every step passed in every run)

| N | calls / voice-app core: before | Plan 2, W=1 | engine VAD + playout | gain vs before | call-engine CPU% p95 (before -> now) |
|---|---|---|---|---|---|
| 25 | 110.6 | 146.4 | 631.6 | 5.7x | 20 -> 32 |
| 50 | 124.3 | 163.0 | 606.9 | 4.9x | 38 -> 57 |
| 100 | 132.2 | 183.1 | 623.1 | 4.7x | 74 -> 112 |
| 150 | 151.0 | 168.3 | 616.4 | 4.1x | 115 -> 179 |
| 200 | - | - | 576.1 | - | - -> 241 |
| 300 | - | - | 467.6 | - | - -> 448 |

Per-run values (calls / voice-app core): N=25 631.6 / 637.8 / 584.1, N=50 606.9 / 614.0 / 603.4, N=100 644.2 / 623.1 /
606.9, N=150 616.4 / 625.0 / 596.6, N=200 549.7 / 587.4 / 576.1, N=300 467.6 / 471.0 / 450.9. Booked 100%, no SIP
rejects, no dropped playout frames and no skipped VAD chunks at any step; speech end to decision p95 stays under 200 ms up
to N=300 (21 / 178 ms at N=300).

## Reading

- voice-app now carries about 600 calls per core up to N=150, 4-6x the original single process and 3.4-4.3x Plan 2. At
  N=300 the figure drops to about 470: SIPp, the engine and voice-app share the same 14 cores, and voice-app's own CPU is
  still under one core (p95 about 80%).
- The work moved to the engine: call-engine CPU p95 is about 1.1 cores per 100 calls at N=100 and about 1.5 at N=300
  (VAD inference, pacing and resampling), against about 0.7 per 100 before. Size the engine box for it, and size
  `VAD_THREADS` (about 350 always-armed calls per VAD thread on these cores).
- The real-model end to end (gemini-default, Cloudflare TTS) passes all inbound and outbound clips with the engine VAD
  and playout on.
- Not profiled again: where the remaining voice-app CPU goes with engine VAD on.
