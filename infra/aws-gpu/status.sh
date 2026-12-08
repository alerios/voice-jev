#!/usr/bin/env bash
# Instance state, expiry and the tail of the on-box setup log.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION
[ -f "$D/.state" ] || { echo "Nothing is up."; exit 0; }; source "$D/.state"
aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].[InstanceId,State.Name,InstanceType,LaunchTime,Tags[?Key==`expires-at`]|[0].Value]' --output text
CMD=$(aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
  --parameters 'commands=["tail -n 5 /var/log/voice-jev-setup.log","systemctl list-units --no-legend | grep decision-model || true","for p in $(seq 8000 8007); do curl -sf -m 2 localhost:$p/healthz && echo; done || true","curl -s -m 2 -o /dev/null -w qwen-app:%{http_code} localhost:7860/ || true","nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true"]' \
  --query Command.CommandId --output text 2>/dev/null) || { echo "(SSM agent not reachable yet)"; exit 0; }
sleep 4; aws ssm get-command-invocation --command-id "$CMD" --instance-id "$IID" --query StandardOutputContent --output text
