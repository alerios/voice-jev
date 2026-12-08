#!/usr/bin/env bash
# Launch the GPU test box (Decibel or Clef-omni) with three independent off-switches:
#  1. on-box hard TTL (shutdown -h +TTL_MIN, shutdown behaviour = terminate)
#  2. CloudWatch alarm: terminate after 45 min with CPU < 2%
#  3. EventBridge rule (built-in terminate-instance target): terminate after REAPER_HOURS no matter what
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION
STATE="$D/.state"; [ -f "$STATE" ] && { echo "Already up (see $STATE). Run down.sh first."; exit 1; }
# RIG_SG_ID is checked before anything is created: it goes into AWS shorthand and must exist in $VPC_ID.
if [ -n "${RIG_SG_ID:-}" ]; then
  [[ "$RIG_SG_ID" =~ ^sg-[0-9a-f]{8,17}$ ]] || { echo "RIG_SG_ID must look like sg-0123456789abcdef0, got '$RIG_SG_ID'"; exit 1; }
  aws ec2 describe-security-groups --group-ids "$RIG_SG_ID" --filters Name=vpc-id,Values="$VPC_ID" --query 'SecurityGroups[0].GroupId' --output text >/dev/null \
    || { echo "RIG_SG_ID $RIG_SG_ID not found in $VPC_ID"; exit 1; }
fi
EXPIRES=$(date -u -d "+${TTL_MIN} min" +%FT%TZ)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

# Reaper role for the EventBridge backstop rule (created once, reused; down.sh --all removes it).
REAPER_ROLE=voice-jev-gpu-reaper
if ! aws iam get-role --role-name $REAPER_ROLE >/dev/null 2>&1; then
  aws iam create-role --role-name $REAPER_ROLE --tags Key=project,Value=voice-jev --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":["events.amazonaws.com","scheduler.amazonaws.com"]},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam put-role-policy --role-name $REAPER_ROLE --policy-name terminate-voice-jev-only --policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"ec2:TerminateInstances","Resource":"*","Condition":{"StringEquals":{"aws:ResourceTag/project":"voice-jev"}}}]}'
  sleep 10  # IAM propagation
fi
REAPER_ARN="arn:aws:iam::${ACCOUNT}:role/${REAPER_ROLE}"

AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id --query Parameter.Value --output text)
SG=$(aws ec2 create-security-group --group-name "voice-jev-gpu-$(date +%s)" --description "voice-jev GPU test: no inbound" \
  --vpc-id "$VPC_ID" --tag-specifications 'ResourceType=security-group,Tags=[{Key=project,Value=voice-jev}]' --query GroupId --output text)
echo "SG=$SG" > "$STATE"

# Which model to serve: MODEL=decibel (default), clef-omni or qwen-audio-jev, from config.env or the environment.
MODEL=${MODEL:-decibel}
case "$MODEL" in
  decibel)   REPO=decagon-ai/Decibel-30B-A3B-v0; REV=${REVISION:-75e3e50ed25d10fa7d1f7a1b57133ba261947e33}; PY=3.11
             PIP='uv pip install -p .venv -r "$M/requirements.txt" fastapi "uvicorn[standard]"' ;;
  clef-omni) REPO=Cloudflare/clef-omni; REV=${CLEF_REVISION:-189097bdeaaaea246bd876310d4ae30f9a50415a}; PY=3.12
             PIP='uv pip install -p .venv "torch==2.11.0" torchvision "transformers==5.10.2" accelerate safetensors pillow av soundfile numpy fastapi "uvicorn[standard]"' ;;
  qwen-audio-jev) REPO=FunAudioLLM/Qwen-Audio-3.1-Jev; REV=${QWEN_REVISION:-be16029396113b809b8ca5212b7851152f67fda4}; PY=3.12
             SPACE_REV=${QWEN_SPACE_REVISION:-e435ffef93ec2f6cf9c24ec6db7f08fd30d4e8f4}   # the Space app, run as is on 127.0.0.1:7860
             BENCH_BASE=${BENCH_BASE:-e30c112b3a90457a9b7416201c389b422b6ab642}           # voice-jev commit cloned on the box
             PIP="" ;;   # its own template (user-data-qwen.sh.tpl) installs the Space's pinned stack
  *) echo "Unknown MODEL=$MODEL (use decibel, clef-omni or qwen-audio-jev)"; exit 1 ;;
esac
# Clef knobs (all optional, from config.env or the environment): CLEF_MODE=lock|batch, CLEF_BATCH_MAX, CLEF_BATCH_WAIT_MS,
# CLEF_BATCH_TOKEN_BUDGET, CLEF_QUEUE_MAX, CLEF_REPLICAS=K (ports 8000..8000+K-1; stops early if the GPU is full),
# CLEF_REPLICAS_FORCE=1 (skip that memory check), CLEF_MPS=1 (start the CUDA MPS daemon first).
# RIG_SG_ID: a load-rig security group allowed to reach 8000..8000+K-1; without it the server stays on 127.0.0.1.
CLEF_REPLICAS=${CLEF_REPLICAS:-1}
CLEF_GPUS=${CLEF_GPUS:-}   # auto|N: one server per GPU on a multi-GPU box (ports 8000+i); exclusive with CLEF_REPLICAS>1
[ -n "${RIG_SG_ID:-}" ] && CLEF_BIND=0.0.0.0 || CLEF_BIND=127.0.0.1
UD=$(SPACE_REV="${SPACE_REV:-}" BENCH_BASE="${BENCH_BASE:-}" TTL_MIN="$TTL_MIN" MODEL="$MODEL" REPO="$REPO" REV="$REV" PY="$PY" PIP="$PIP" CLEF_REPLICAS="$CLEF_REPLICAS" CLEF_GPUS="$CLEF_GPUS" CLEF_BIND="$CLEF_BIND" \
  CLEF_MODE="${CLEF_MODE:-}" CLEF_BATCH_MAX="${CLEF_BATCH_MAX:-}" CLEF_BATCH_WAIT_MS="${CLEF_BATCH_WAIT_MS:-}" \
  CLEF_BATCH_TOKEN_BUDGET="${CLEF_BATCH_TOKEN_BUDGET:-}" CLEF_QUEUE_MAX="${CLEF_QUEUE_MAX:-}" CLEF_REPLICAS_FORCE="${CLEF_REPLICAS_FORCE:-}" CLEF_MPS="${CLEF_MPS:-}" \
  python3 "$D/render_user_data.py") || { aws ec2 delete-security-group --group-id "$SG"; rm -f "$STATE"; exit 1; }
IID=""
for SUBNET in $SUBNET_ID; do   # SUBNET_ID may list several subnets; the first with capacity wins
IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --subnet-id "$SUBNET" \
  --security-group-ids "$SG" --iam-instance-profile Name="$INSTANCE_PROFILE" \
  --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,Throughput=500,Iops=6000,DeleteOnTermination=true,Encrypted=true}' \
  --user-data "$UD" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=voice-jev-$MODEL},{Key=project,Value=voice-jev},{Key=expires-at,Value=$EXPIRES},{Key=owner,Value=$OWNER_TAG}]" \
                       'ResourceType=volume,Tags=[{Key=project,Value=voice-jev}]' \
  --query 'Instances[0].InstanceId' --output text 2>"$D/.launch-err") && break
echo "No capacity or error in $SUBNET: $(tail -c 200 "$D/.launch-err")"
done
rm -f "$D/.launch-err"
if [ -z "$IID" ]; then aws ec2 delete-security-group --group-id "$SG"; rm -f "$STATE"; echo "Launch failed; nothing left behind."; exit 1; fi
echo "IID=$IID" >> "$STATE"
# From here on the box is running: any failure tears everything down (down.sh), so it never runs with fewer
# than its three off-switches. The idle alarm and the reaper are armed before any other step that can fail.
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "up.sh failed after launching $IID: tearing down with down.sh"; bash "$D/down.sh" || echo "down.sh failed: run it by hand"; fi' EXIT

ALARM="voice-jev-gpu-idle-$IID"
aws cloudwatch put-metric-alarm --alarm-name "$ALARM" --namespace AWS/EC2 --metric-name CPUUtilization \
  --dimensions Name=InstanceId,Value="$IID" --statistic Maximum --period 300 --evaluation-periods 9 \
  --threshold 2 --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
  --alarm-actions "arn:aws:automate:${AWS_REGION}:ec2:terminate"
echo "ALARM=$ALARM" >> "$STATE"

RULE="voice-jev-gpu-reaper-$IID"
AT=$(date -u -d "+${REAPER_HOURS} hour" "+%M %H %d %m ? %Y")
aws events put-rule --name "$RULE" --schedule-expression "cron($AT)" --description "voice-jev backstop: terminate $IID" >/dev/null
aws events put-targets --rule "$RULE" --targets "Id=terminate,Arn=arn:aws:events:${AWS_REGION}:${ACCOUNT}:target/terminate-instance,RoleArn=$REAPER_ARN,Input='\"$IID\"'" >/dev/null
echo "RULE=$RULE" >> "$STATE"

NPORTS=$CLEF_REPLICAS   # CLEF_GPUS: one port per GPU (N, or up to 8 for auto)
if [ -n "$CLEF_GPUS" ]; then [[ "$CLEF_GPUS" =~ ^[0-9]+$ ]] && NPORTS=$CLEF_GPUS || NPORTS=8; fi
if [ -n "${RIG_SG_ID:-}" ]; then   # the rig reaches the replicas directly; nothing else is opened
  aws ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions \
    "IpProtocol=tcp,FromPort=8000,ToPort=$((8000+NPORTS-1)),UserIdGroupPairs=[{GroupId=$RIG_SG_ID,Description=voice-jev-load-rig}]" >/dev/null
  echo "Ingress: tcp 8000-$((8000+NPORTS-1)) from $RIG_SG_ID only (servers bind 0.0.0.0)."
fi
AT=$(date -u -d "+${REAPER_HOURS} hour" +%FT%TZ)
echo "EXPIRES=$EXPIRES" >> "$STATE"
echo "Launched $IID ($INSTANCE_TYPE, $MODEL). Hard TTL: $EXPIRES. Backstop reaper: $AT UTC. Idle alarm: 45 min < 2% CPU."
echo "Setup (download ~64 GB + model load) takes ~15-30 min. Watch with: $D/status.sh"
