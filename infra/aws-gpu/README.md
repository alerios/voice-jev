# Self-hosted decision model on an AWS GPU (Decibel)

A disposable GPU box for testing self-hosted decision models through the Decision Engine's `http_generic` provider:
[Decagon Decibel-30B-A3B-v0](https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0) (`MODEL=decibel`, the default) or
[Cloudflare Clef-omni](https://huggingface.co/Cloudflare/clef-omni) (`MODEL=clef-omni ./up.sh`, profile `clef-omni-aws`). It is built to be short-lived:
**it deletes itself**, and `down.sh` removes everything it created.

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
