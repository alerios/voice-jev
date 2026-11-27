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

echo "__SERVER_B64__" | base64 -d > /opt/models/server.py
cat > /etc/systemd/system/decision-model.service <<UNIT
[Unit]
Description=Decision model System One server (voice-jev test): __MODEL_NAME__
After=network-online.target
[Service]
WorkingDirectory=/opt/models
Environment=MODEL_DIR=$M
Environment=DECIBEL_DIR=$M
ExecStart=/opt/models/.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
Restart=on-failure
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload && systemctl enable --now decision-model.service
echo "voice-jev setup done $(date -u +%FT%TZ)"
