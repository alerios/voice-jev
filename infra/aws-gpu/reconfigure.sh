#!/usr/bin/env bash
# Change the Clef server settings on the running box without a new launch (the weights stay on disk), then restart.
#   ./reconfigure.sh CLEF_MODE=batch CLEF_BATCH_MAX=8 CLEF_BATCH_WAIT_MS=15 CLEF_REPLICAS=1
# Allowed keys: CLEF_MODE, CLEF_BATCH_MAX, CLEF_BATCH_WAIT_MS, CLEF_BATCH_TOKEN_BUDGET, CLEF_QUEUE_MAX, CLEF_REPLICAS_FORCE,
# CLEF_GPUS=auto|N (one server per GPU, ports 8000+i; CLEF_REPLICAS is then ignored), and CLEF_REPLICAS (how many replicas to start; later ones start only while GPU memory is free). Each restart reloads the model
# (a few minutes): watch ./status.sh until /healthz answers on every port.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION; source "$D/.state"
[ $# -gt 0 ] || { sed -n 2,7p "$0"; exit 1; }
PARAMS=$(python3 - "$@" <<'PY'
import json, re, sys
allowed = {"CLEF_MODE": "lock|batch", "CLEF_BATCH_MAX": r"\d{1,3}", "CLEF_BATCH_WAIT_MS": r"\d{1,4}", "CLEF_BATCH_TOKEN_BUDGET": r"\d{1,8}",
           "CLEF_QUEUE_MAX": r"\d{1,6}", "CLEF_REPLICAS_FORCE": "0|1", "CLEF_REPLICAS": "[1-8]", "CLEF_GPUS": "auto|[1-8]"}
cmds, k = [], "1"
for a in sys.argv[1:]:
    key, _, val = a.partition("=")
    if key not in allowed or not re.fullmatch(allowed[key], val):
        sys.exit(f"bad setting {a!r}; allowed: {', '.join(allowed)}")
    if key == "CLEF_REPLICAS":
        k = val
    elif key == "CLEF_GPUS":       # one server per GPU (clef-replicas reads it from model.env; its argument is then ignored)
        cmds.append(f"sed -i '/^{key}=/d' /etc/voice-jev/model.env && echo '{key}={val}' >> /etc/voice-jev/model.env")
    else:
        cmds.append(f"sed -i '/^{key}=/d' /etc/voice-jev/model.env && echo '{key}={val}' >> /etc/voice-jev/model.env")
cmds.append(f"/usr/local/bin/clef-replicas {k}")
print(json.dumps({"commands": cmds}))
PY
)
CMD=$(aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript --parameters "$PARAMS" \
  --query Command.CommandId --output text)
echo "sent ($CMD); the model reloads in the background. Check with ./status.sh"
