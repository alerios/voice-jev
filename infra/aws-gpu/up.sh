#!/usr/bin/env bash
# Launch the Decibel GPU test box with three independent off-switches:
#  1. on-box hard TTL (shutdown -h +TTL_MIN, shutdown behaviour = terminate)
#  2. CloudWatch alarm: terminate after 45 min with CPU < 2%
#  3. EventBridge rule (built-in terminate-instance target): terminate after REAPER_HOURS no matter what
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION
STATE="$D/.state"; [ -f "$STATE" ] && { echo "Already up (see $STATE). Run down.sh first."; exit 1; }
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

UD=$(sed -e "s/__TTL_MIN__/$TTL_MIN/" -e "s/__REVISION__/$REVISION/" \
         -e "s|__SERVER_B64__|$(base64 -w0 "$D/decibel_server.py")|" "$D/user-data.sh.tpl")
IID=""
for SUBNET in $SUBNET_ID; do   # SUBNET_ID may list several subnets; the first with capacity wins
IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --subnet-id "$SUBNET" \
  --security-group-ids "$SG" --iam-instance-profile Name="$INSTANCE_PROFILE" \
  --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,Throughput=500,Iops=6000,DeleteOnTermination=true,Encrypted=true}' \
  --user-data "$UD" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=voice-jev-decibel},{Key=project,Value=voice-jev},{Key=expires-at,Value=$EXPIRES},{Key=owner,Value=$OWNER_TAG}]" \
                       'ResourceType=volume,Tags=[{Key=project,Value=voice-jev}]' \
  --query 'Instances[0].InstanceId' --output text 2>"$D/.launch-err") && break
echo "No capacity or error in $SUBNET: $(tail -c 200 "$D/.launch-err")"
done
rm -f "$D/.launch-err"
if [ -z "$IID" ]; then aws ec2 delete-security-group --group-id "$SG"; rm -f "$STATE"; echo "Launch failed; nothing left behind."; exit 1; fi
echo "IID=$IID" >> "$STATE"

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
AT=$(date -u -d "+${REAPER_HOURS} hour" +%FT%TZ)
echo "EXPIRES=$EXPIRES" >> "$STATE"
echo "Launched $IID ($INSTANCE_TYPE). Hard TTL: $EXPIRES. Backstop reaper: $AT UTC. Idle alarm: 45 min < 2% CPU."
echo "Setup (download ~64 GB + model load) takes ~15-30 min. Watch with: $D/status.sh"
