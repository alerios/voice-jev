#!/usr/bin/env bash
# Terminate the box and delete everything up.sh created. --all also removes the IAM roles.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION
if [ -f "$D/.state" ]; then
  source "$D/.state"
  [ -n "${IID:-}" ] && { aws ec2 terminate-instances --instance-ids "$IID" >/dev/null || true
                         echo "Terminating $IID ..."; aws ec2 wait instance-terminated --instance-ids "$IID" || true; }
  [ -n "${ALARM:-}" ] && aws cloudwatch delete-alarms --alarm-names "$ALARM" || true
  [ -n "${RULE:-}" ] && { aws events remove-targets --rule "$RULE" --ids terminate >/dev/null 2>&1; aws events delete-rule --name "$RULE" 2>/dev/null; } || true
  [ -n "${SG:-}" ] && aws ec2 delete-security-group --group-id "$SG" || true
  rm -f "$D/.state"
fi
if [ "${1:-}" = "--all" ]; then
  aws iam remove-role-from-instance-profile --instance-profile-name voice-jev-gpu-ssm --role-name voice-jev-gpu-ssm 2>/dev/null || true
  aws iam delete-instance-profile --instance-profile-name voice-jev-gpu-ssm 2>/dev/null || true
  aws iam detach-role-policy --role-name voice-jev-gpu-ssm --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore 2>/dev/null || true
  aws iam delete-role --role-name voice-jev-gpu-ssm 2>/dev/null || true
  aws iam delete-role-policy --role-name voice-jev-gpu-reaper --policy-name terminate-voice-jev-only 2>/dev/null || true
  aws iam delete-role --role-name voice-jev-gpu-reaper 2>/dev/null || true
  echo "IAM roles removed."
fi
echo "Remaining voice-jev instances (should be none running):"
aws ec2 describe-instances --filters Name=tag:project,Values=voice-jev Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text
