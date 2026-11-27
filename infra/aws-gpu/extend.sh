#!/usr/bin/env bash
# Reset the on-box hard TTL to N more minutes from now (default 60). Usage: extend.sh [minutes]
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION; source "$D/.state"
N=${1:-60}; EXP=$(date -u -d "+$N min" +%FT%TZ)
aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
  --parameters "commands=[\"shutdown -c || true\",\"shutdown -h +$N 'voice-jev hard TTL reached'\"]" >/dev/null
aws ec2 create-tags --resources "$IID" --tags Key=expires-at,Value="$EXP"
sed -i "s/^EXPIRES=.*/EXPIRES=$EXP/" "$D/.state"; echo "Hard TTL moved to $EXP (the 24 h reaper still applies)."
