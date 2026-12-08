#!/bin/bash
# Boot script for the voice-jev GPU test box. Runs once as root. Filled in by up.sh per MODEL.
# 1) FIRST: arm the hard time limit. Shutdown behaviour is "terminate", so the
#    instance and its disks are deleted when this fires. Extend with extend.sh.
shutdown -h +__TTL_MIN__ "voice-jev hard TTL reached"
date -u +%FT%TZ > /var/log/voice-jev-boot-time
exec > >(tee -a /var/log/voice-jev-setup.log) 2>&1
set -euxo pipefail

# 2) Fast local disk for the weights (instance-store NVMe if the AMI mounted it).
BASE=/opt/dlami/nvme; [ -d "$BASE" ] || BASE=/opt
mkdir -p "$BASE/models" && ln -sfn "$BASE/models" /opt/models
M=/opt/models/__MODEL_NAME__

apt-get update -y && apt-get install -y libsndfile1 ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

cd /opt/models
uv venv -p __PYTHON__ .venv
uv pip install -p .venv "huggingface_hub[hf_xet]==0.36.0"
HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download __MODEL_REPO__ --revision __REVISION__ --local-dir "$M"
__PIP_INSTALL__

mkdir -p /opt/models/app
echo "__SERVER_B64__" | base64 -d | tar xz -C /opt/models/app   # server.py (+ clef_batcher.py for clef-omni)
mv /opt/models/app/* /opt/models/ && rmdir /opt/models/app

# Server settings (CLEF_* are read by clef_server.py; decibel ignores them). CLEF_BIND stays 127.0.0.1 unless up.sh
# was given RIG_SG_ID, in which case it is 0.0.0.0 and the security group admits only that rig security group.
mkdir -p /etc/voice-jev && cat > /etc/voice-jev/model.env <<'ENVFILE'
MODEL_DIR=/opt/models/__MODEL_NAME__
DECIBEL_DIR=/opt/models/__MODEL_NAME__
__SERVER_ENV__
ENVFILE

# One template unit: decision-model@<port>. Replica i listens on 8000+i.
cat > /etc/systemd/system/decision-model@.service <<'UNIT'
[Unit]
Description=Decision model System One server (voice-jev test): __MODEL_NAME__ on port %i
After=network-online.target
[Service]
WorkingDirectory=/opt/models
EnvironmentFile=/etc/voice-jev/model.env
Environment=CLEF_PORT=%i
# CLEF_GPUS mode: clef-replicas writes /etc/voice-jev/gpu-<port>.env with CUDA_VISIBLE_DEVICES=<port-8000> (absent otherwise)
EnvironmentFile=-/etc/voice-jev/gpu-%i.env
ExecStart=/opt/models/.venv/bin/uvicorn server:app --host ${CLEF_BIND} --port %i
Restart=on-failure
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload

# (Re)start K replicas, one at a time, only while GPU memory allows: usage `clef-replicas K` (reconfigure.sh uses it too).
cat > /usr/local/bin/clef-replicas <<'SCRIPT'
#!/bin/bash
set -uo pipefail
K=${1:?usage: clef-replicas K}
set -a; . /etc/voice-jev/model.env; set +a
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
systemctl stop 'decision-model@*' 2>/dev/null
for _ in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ] && break; sleep 2; done
# CLEF_GPUS=auto|N: ONE server process per GPU, pinned with CUDA_VISIBLE_DEVICES=i, on port 8000+i. The weights are on disk once and
# every process loads from the same directory. Started in waves of CLEF_START_PARALLEL (default 4) so host RAM and disk are not hit by 8
# loads at once; no GPU-memory check (each GPU is empty). CLEF_REPLICAS is ignored in this mode.
if [ -n "${CLEF_GPUS:-}" ]; then
  NG=$(nvidia-smi -L | wc -l)
  if [ "$CLEF_GPUS" = auto ]; then K=$NG; else K=$CLEF_GPUS; fi
  if [ "$K" -gt "$NG" ]; then echo "CLEF_GPUS=$K but only $NG GPU(s): using $NG"; K=$NG; fi
  rm -f /etc/voice-jev/gpu-*.env
  for i in $(seq 0 $((K-1))); do echo "CUDA_VISIBLE_DEVICES=$i" > /etc/voice-jev/gpu-$((8000+i)).env; done
  W=${CLEF_START_PARALLEL:-4}
  for i in $(seq 0 $((K-1))); do
    systemctl enable --now --no-block decision-model@$((8000+i)).service
    if [ $(( (i+1) % W )) -eq 0 ] || [ "$i" -eq $((K-1)) ]; then   # end of a wave: wait for its servers
      for j in $(seq $((i - (i % W))) "$i"); do
        for _ in $(seq 1 360); do curl -sf -m 3 localhost:$((8000+j))/healthz >/dev/null && break; sleep 5; done
      done
    fi
  done
  echo "gpu servers up: $(systemctl list-units --no-legend 'decision-model@*' | grep -c running) of $K GPUs ($NG present), ports 8000..$((8000+K-1))"
  exit 0
fi
BASE_USED=$(gpu_used); PER_MB=0
for i in $(seq 0 $((K-1))); do
  PORT=$((8000+i))
  if [ "$i" -gt 0 ] && [ "${CLEF_REPLICAS_FORCE:-0}" != "1" ]; then   # K up to what GPU memory allows, measured from replica 0
    NEED=$((PER_MB + PER_MB/10 + 2048))
    if [ "$(gpu_free)" -lt "$NEED" ]; then
      echo "replica $i NOT started: GPU free $(gpu_free) MiB < $NEED MiB (replica 0 took $PER_MB MiB). Running $i replica(s)."
      break
    fi
  fi
  systemctl enable --now decision-model@$PORT.service
  for _ in $(seq 1 360); do curl -sf -m 3 localhost:$PORT/healthz >/dev/null && break; sleep 5; done   # one at a time (host RAM)
  [ "$i" -eq 0 ] && PER_MB=$(( $(gpu_used) - BASE_USED ))
done
echo "replicas up: $(systemctl list-units --no-legend 'decision-model@*' | grep -c running) of $K requested; per-replica GPU MiB: $PER_MB"
SCRIPT
chmod +x /usr/local/bin/clef-replicas
[ "__MPS__" = "1" ] && nvidia-cuda-mps-control -d || true
/usr/local/bin/clef-replicas __REPLICAS__
echo "voice-jev setup done $(date -u +%FT%TZ)"
