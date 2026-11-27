#!/usr/bin/env bash
# Forward localhost:${LOCAL_PORT:-9100} to 127.0.0.1:${REMOTE_PORT:-8000} on the box over SSM (8000 = Decibel, 8001 = AudioJev).
# No inbound ports are open on the instance. Ctrl-C to close.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/config.env"; export AWS_PROFILE AWS_REGION; source "$D/.state"
exec aws ssm start-session --target "$IID" --document-name AWS-StartPortForwardingSession \
  --parameters "{\"portNumber\":[\"${REMOTE_PORT:-8000}\"],\"localPortNumber\":[\"${LOCAL_PORT:-9100}\"]}"
