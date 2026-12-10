# Self-hosted decision models on an AWS GPU

A disposable GPU box for testing self-hosted decision models through the Decision Engine's `http_generic` provider:
[Decagon Decibel-30B-A3B-v0](https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0) (`MODEL=decibel`, the default),
[Cloudflare Clef-omni](https://huggingface.co/Cloudflare/clef-omni) (`MODEL=clef-omni ./up.sh`, profile `clef-omni-aws`) or
[Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev) (`MODEL=qwen-audio-jev ./up.sh`, see below). It is built to be short-lived:
**it deletes itself**, and `down.sh` removes everything it created.

<p align="center">
  <img src="decision-aws-server-isometric.svg" alt="Isometric diagram of the self-hosted decision server: a private VPC with an app box (voice-app, Decision Engine, URL pool) and a g7e.48xlarge with one Clef-omni server per GPU, NVMe weights and an on-box TTL; SSM access with no open ports, a CloudWatch idle alarm and an EventBridge 24 h reaper outside" width="860">
</p>

The scaled-out form used for the load test: one server per GPU (`CLEF_GPUS`) on a multi-GPU box, reached from the Decision
Engine's URL pool. A `g7e.4xlarge` is the same stack with one GPU. Dashed blocks are outside the VPC.

## What gets created

| Resource | Purpose | Removed by |
|---|---|---|
| EC2 `g7e.4xlarge` (1× 96 GB GPU, 128 GB RAM, ≈ $4.00/h on demand in us-west-2) | Runs the model | any off-switch below, or `down.sh` |
| 200 GB encrypted gp3 root volume | OS, Python env | deleted with the instance |
| Security group with **no inbound rules** | Egress only (model download through NAT) | `down.sh` |
| CloudWatch alarm `voice-jev-gpu-idle-<id>` | Idle guard | `down.sh` |
| EventBridge rule `voice-jev-gpu-reaper-<id>` | 24 h backstop | `down.sh` |
| IAM role + instance profile `voice-jev-gpu-ssm` (AmazonSSMManagedInstanceCore only) | Session Manager access | `down.sh --all` |
| IAM role `voice-jev-gpu-reaper` (may only terminate instances tagged `project=voice-jev`) | Lets the backstop rule terminate | `down.sh --all` |

Everything is tagged `project=voice-jev`. IDs of the current run are in `.state` (gitignored).

## Off-switches (three, independent)

1. **Hard time limit on the box.** The first line of the boot script runs `shutdown -h +TTL_MIN` (default 120 min).
   The instance's shutdown behaviour is `terminate`, so the instance **and its disk are deleted**, not just stopped.
   Move it with `./extend.sh 60` (60 more minutes from now).
2. **Idle alarm.** CloudWatch terminates the instance after 45 minutes with CPU below 2%.
3. **24 h backstop.** An EventBridge rule terminates the instance `REAPER_HOURS` (default 24) after launch,
   even if the box hangs and the other two fail.

Worst case with defaults: about 2 h × $4 ≈ $8 of compute. The backstop caps a total failure at about $100.

## Access

No ports are open. The model server listens on `127.0.0.1:8000` on the box, and you reach it through an
AWS Session Manager port-forwarding tunnel, so call audio never travels unencrypted.
You need the AWS CLI and the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html).

## Run a test session

```bash
cd infra/aws-gpu
cp config.env.example config.env     # fill in profile, region, VPC, private subnet(s)
./up.sh                              # launch; prints the expiry
./status.sh                          # repeat until "decibel active" and /healthz answers (~15–30 min)
./tunnel.sh                          # terminal 1: localhost:9100 -> box:8000
cd ../../engine                      # terminal 2:
uv run decide-smoke --profile decibel-aws --audio ../data/clips/amd/voicemail.wav --questions questions/amd.yaml   # or --profile clef-omni-aws
cd ../infra/aws-gpu && ./down.sh     # when done; ./down.sh --all also removes the IAM roles
```

`./down.sh` ends by listing any `project=voice-jev` instance still alive; that list should be empty.

## Checking nothing is left behind

```bash
aws ec2 describe-instances --filters Name=tag:project,Values=voice-jev \
  Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId'
aws cloudwatch describe-alarms --alarm-name-prefix voice-jev-gpu --query 'MetricAlarms[].AlarmName'
aws events list-rules --name-prefix voice-jev-gpu --query 'Rules[].Name'
```

## Notes

- The server (`decibel_server.py`) follows Decagon's `INFERENCE.md`: one resident model, batch one,
  FP32 option-only readout, requests serialised. It answers `choice` questions; the engine profile sets
  `native_types: [choice]`, so yes/no and score questions are converted by the engine.
- Clips longer than 30 s and prompts over 8,192 tokens are rejected, never truncated.
- Measured speed here is the publisher's plain Transformers path, not their faster grouped-expert runtime
  (121 ms on an H200), so expect slower numbers.

## MODEL=qwen-audio-jev

The full Qwen-Audio-3.1-Jev (about 35B MoE, A3B active, about 65 GiB BF16, licence CC BY-NC-SA 4.0) on one `g7e.4xlarge`.
Instead of a custom server the box runs **the model's own Hugging Face Space app** (`FunAudioLLM/qwen-audio-jev`) on
`127.0.0.1:7860`, so the engine's `qwen_audio_jev` adapter works unchanged: point its `space` param at
`http://127.0.0.1:7860` (the `qwen-audio-jev-hf` profile with `--param space=http://127.0.0.1:7860`).
The ZeroGPU decorators are no-ops off Spaces.

- Pinned: weights `be16029396113b809b8ca5212b7851152f67fda4`, Space `e435ffef93ec2f6cf9c24ec6db7f08fd30d4e8f4`
  (override with `QWEN_REVISION` / `QWEN_SPACE_REVISION`). Both repos are public: no Hugging Face token is used or sent.
- Patched on the box (two `sed` edits, see `user-data-qwen.sh.tpl`): the weights are loaded at the pinned revision, and the MCP endpoint is switched off.
- Stack: torch 2.10.0, gradio 6.32.0, transformers 5.3.0, spaces 0.52.1 (the Space's own pins). Same off-switches, no inbound ports, SSM only, TTL 120 min.
- Setup is longer than the other models (about 65 GiB of weights, then a load of several minutes into the GPU); `./status.sh` shows `qwen-app:200` when the app answers.
- Benchmarks are run on the box itself (the engine and clips are cloned there at `BENCH_BASE`, the branch code sent over SSM), so
  times are end to end on the box, not comparable to laptop-to-API times. Calls are served one at a time (Gradio queue), so the
  per-clip time is the sum of the 12 question calls.

## Clef-omni density spike (baseline, replicas, batching)

Question: how many decisions per second does one `g7e.4xlarge` (1x 96 GB GPU) give at **p95 <= 300 ms**, with the
real confirm and AMD question sets on the real clips, and do the answers stay within 0.01 of today's server?
Nothing here launches by itself; every step below is yours to run.

### What the server can do now (`MODEL=clef-omni`)

| Setting (config.env / env) | Meaning |
|---|---|
| `CLEF_MODE=lock` (default) | Today's server: one request at a time behind a lock, batch of one. Unchanged. |
| `CLEF_MODE=batch`, `CLEF_BATCH_MAX=8`, `CLEF_BATCH_WAIT_MS=15` | Requests are tokenised in a thread pool, queued, collected for up to 15 ms **from the first queued request** or until B rows, then scored in one padded forward pass on one GPU thread. The event loop never waits on a batch. A bad request gets its own 400/500; a failed batch is retried row by row. `CLEF_QUEUE_MAX` (256) bounds the queue (503 + `Retry-After: 1` when full), `CLEF_BATCH_TOKEN_BUDGET` (0 = off) splits a batch whose padded size gets too large. |
| `CLEF_REPLICAS=K` | K uvicorn processes on ports 8000..8000+K-1, started one at a time. A later replica starts only if the GPU has free memory for another copy (measured from replica 0), otherwise it is skipped and logged in `/var/log/voice-jev-setup.log`. `CLEF_REPLICAS_FORCE=1` skips the check. **Expect K = 1 on 96 GB:** the thinker is about 61 GB in bf16, so a second copy does not fit. Batching is the way to use the same weights for more rows. |
| `CLEF_GPUS=auto\|N` | One server process per GPU on a multi-GPU box (for example g7e.48xlarge, 8 GPUs): GPU i runs `decision-model@800i` with `CUDA_VISIBLE_DEVICES=i` (`/etc/voice-jev/gpu-<port>.env`), all from the same weights directory (downloaded once). `auto` = every GPU the box has, `N` = the first N. Started in waves of `CLEF_START_PARALLEL` (4). Exclusive with `CLEF_REPLICAS` > 1; no GPU-memory check (each GPU is empty). Use it with `CLEF_MODE=lock`, the spike result (batching fails the parity rule, a second copy does not fit in 96 GB). |
| `RIG_SG_ID=sg-...` | The servers bind `0.0.0.0` and the box's security group admits tcp 8000..8000+K-1 from that one security group. Without it nothing is open and the server stays on `127.0.0.1` (`CLEF_BIND`, default `127.0.0.1`). |

`GET /healthz` shows the mode, `GET /stats` the batch histogram and queue depth. Responses keep today's shape (including the
score rescale and `gpu_ms`); in batch mode `gpu_ms` is the time of the whole batch and an extra `batch: {size, queue_ms}` is added.
The Decision Engine already round-robins several servers: set `HTTP_GENERIC_URLS=http://host:8000,http://host:8001` and use the
`clef-omni-rig` profile (least in-flight URL first, a connect failure fails over once).

### Measure from a rig in the same VPC, not through the SSM tunnel

Bodies carry up to 30 s of 16 kHz audio (about 1.3 MB of base64 each), and the tunnel adds its own latency and bandwidth limit.
Run the tools below on a small instance in the same VPC that `RIG_SG_ID` names, with the engine environment
(`cd engine && uv sync`). Through the tunnel (`./tunnel.sh`, `http://localhost:9100`) they only work as a smoke test.

### Run it

```bash
cd infra/aws-gpu
# 1. Baseline = today's server (lock, batch 1). Wait for ./status.sh to show /healthz.
MODEL=clef-omni RIG_SG_ID=sg-RIG ./up.sh
BOX=http://<box private ip>
cd ../../engine
uv run python ../infra/aws-gpu/clef_bench.py run      --urls $BOX:8000 --mode closed --concurrency 1 --duration 60   # latency floor
uv run python ../infra/aws-gpu/clef_bench.py find-max --urls $BOX:8000 --p95-ms 300 --out baseline.json

# 1b. Save the baseline answers for parity while the server is still in lock mode (see Parity below):
uv run python ../infra/aws-gpu/clef_parity.py --baseline $BOX:8000 --save-baseline lock.json
cd ../infra/aws-gpu
# 2. Batching, same box and weights (reloads the model, a few minutes):
./reconfigure.sh CLEF_MODE=batch CLEF_BATCH_MAX=8 CLEF_BATCH_WAIT_MS=15   # then ./status.sh
cd ../../engine
uv run python ../infra/aws-gpu/clef_bench.py find-max --urls $BOX:8000 --out batch8.json
#    sweep B in 4, 8, 16, 32 and wait 5, 15, 30 ms; keep the best one at p95 <= 300 ms

# 3. Replicas (expect the second to be skipped on 96 GB; if it does start, compare):
cd ../infra/aws-gpu && ./reconfigure.sh CLEF_MODE=lock CLEF_REPLICAS=2
cd ../../engine
uv run python ../infra/aws-gpu/clef_bench.py find-max --urls $BOX:8000,$BOX:8001 --out replicas2.json
```

**Parity** needs the baseline answers (lock mode, today's server) and the candidate's. One box holds only one copy of the
weights, so save the baseline answers first, then compare after the reconfigure:

```bash
uv run python ../infra/aws-gpu/clef_parity.py --baseline $BOX:8000 --save-baseline lock.json     # while still in lock mode
# ... ./reconfigure.sh CLEF_MODE=batch ..., wait for /healthz ...
uv run python ../infra/aws-gpu/clef_parity.py --baseline-file lock.json --candidate $BOX:8000
```

(With two servers up at once, `--baseline URL --candidate URL` does it in one go.) It sends every clip x question set (7 clips x 4 sets) to the baseline one at a time, then to the candidate one at a time and
with all cases in flight together (3 shuffled rounds, so mixed, padded batches are formed), and exits 1 if any probability,
score or noul value differs by more than 0.01, the shapes differ, or a choice flips on a case that is not a near tie.
Run it again with the largest `CLEF_BATCH_MAX` you intend to use.

What to record per configuration: max decisions/s at p95 <= 300 ms (`find-max`), the p50/p95/p99 and errors at that rate,
`/stats` (mean batch size, mean `run_ms`), `nvidia-smi` memory and utilisation, and the parity verdict. Stop with `./down.sh`.

### Result (2026-12-08, one g7e.4xlarge, RTX PRO 6000 Blackwell 96 GB)

| Setup | Decisions/s (closed loop) | p95 latency | Parity vs lock (limit 0.01) |
|---|---:|---:|---|
| Lock, batch 1 (today) | 5.5 at concurrency 1 | 194 ms | baseline |
| Batch B=8, 15 ms | 9.8 / 13.3 / 16.2 at concurrency 4 / 8 / 16 | 425 / 617 / 1012 ms | **fails**: up to 0.11 in mixed batches (rows alone match) |
| 2 replicas on one GPU | - | - | does not fit: one model uses 62.6 GB of the 96 GB |

- GPU time is about 165 ms per decision whatever the clip length (2.8 s to 30 s), so one GPU serves about 5.5-6 decisions/s.
- Batching raises throughput up to 3x, but only at p95 425-1012 ms (above the 300 ms target), and rows that share a batch with longer
  ones drift up to 0.11, beyond the 0.01 parity rule, so it stays off (`CLEF_MODE=lock`, the default). Batched rows run alone match
  the baseline. The cause was not investigated; a padding or attention-mask issue in the batched path is more likely than bf16 noise.
- Scale-out is one server per GPU (`CLEF_GPUS`): 2,000 concurrent calls at one decision per 15 s call need at least 24 GPUs at
  100% utilisation (a lower bound with no queueing headroom; about 35 at 70%).

### Batch-size sweep for answering-machine detection (2026-12-09, same box type)

For AMD the GPU sees one decision per call. This sweep checks how many AMD decisions a second one GPU serves per batch size, and whether batching changes the AMD answer. Measurements use the four AMD clips (`clef_bench.py --sets amd`, closed loop, and open loop with Poisson arrivals at a fixed rate), with `CLEF_BATCH_WAIT_MS=15`.

| `CLEF_BATCH_MAX` | Max decisions/s (closed loop) | p95 at 8/s | p95 at 11/s | p95 at 15/s | AMD top answer vs lock (4 AMD clips × 2 prompt forms × 5 mixed rounds) |
|---|---:|---:|---:|---:|---|
| 1 (lock) | 5.8 | overloaded | overloaded | overloaded | baseline (p95 189 ms at concurrency 1) |
| 2 | 9.7 | 710 ms | overloaded (4.6 s) | overloaded | no flips |
| 4 | 13.0 | 486 ms | 597 ms | 1,233 ms (near saturation) | no flips |
| 8 | 14.9 | 456 ms | 574 ms | **720 ms** (p99 906 ms) | no flips |

- No batch size changed the top answer on any AMD clip. Voicemail and screener clips (lock 0.91-0.94) moved at most 0.01-0.09.
- The live-person clip is the sensitive one. With the plain AMD prompt, lock mode scores it person 0.46, below voice-app's 0.6 threshold. Batched, the same clip scored 0.47-0.65 depending on its batch-mates, so in 3-4 of 5 rounds it crossed the threshold that decides `person` against `unknown_answer`. With the engine prompt (person 0.83 in lock mode) the shift was at most 0.035. Batching can change the outcome only on clips that are already borderline, and does so non-deterministically.
- Throughput rises with the batch size: 1 → 2 gives 1.7x, 2 → 4 gives 1.3x, 4 → 8 gives 1.15x. At 15 decisions/s, B=8 holds p95 at 720 ms on one GPU with no headroom left. B=4 on two GPUs (about 26/s) would serve 15/s at roughly p95 0.4-0.5 s, interpolated between the 5/s and 8/s rows above.
- On non-AMD clips asked the AMD question (ambiguous by design), the top answer flipped in 2 rounds each at B=2 and B=8, and never at B=4.

### Tests (CPU, no GPU)

```bash
cd engine && uv run pytest -q                                              # Decision Engine, incl. URL round-robin
cd engine && uv run pytest -q -c ../infra/aws-gpu/pytest.ini ../infra/aws-gpu/tests   # batcher, server glue, bench, parity, up.sh
```
