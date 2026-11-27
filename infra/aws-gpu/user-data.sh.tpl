#!/bin/bash
# Boot script for the voice-jev Decibel GPU test box. Runs once as root.
# 1) FIRST: arm the hard time limit. Shutdown behaviour is "terminate", so the
#    instance and its disks are deleted when this fires. Extend with extend.sh.
shutdown -h +__TTL_MIN__ "voice-jev hard TTL reached"
date -u +%FT%TZ > /var/log/voice-jev-boot-time
exec > >(tee -a /var/log/voice-jev-setup.log) 2>&1
set -euxo pipefail

# 2) Fast local disk for the 64 GB of weights (instance-store NVMe if the AMI mounted it).
BASE=/opt/dlami/nvme; [ -d "$BASE" ] || BASE=/opt
mkdir -p "$BASE/decibel" && ln -sfn "$BASE/decibel" /opt/decibel

apt-get update -y && apt-get install -y libsndfile1 ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

cd /opt/decibel
uv venv -p 3.11 .venv
uv pip install -p .venv "huggingface_hub[hf_xet]==0.36.0"
HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download decagon-ai/Decibel-30B-A3B-v0 \
  --revision __REVISION__ --local-dir /opt/decibel/Decibel-30B-A3B-v0
uv pip install -p .venv -r /opt/decibel/Decibel-30B-A3B-v0/requirements.txt fastapi "uvicorn[standard]"

echo "__SERVER_B64__" | base64 -d > /opt/decibel/decibel_server.py
cat > /etc/systemd/system/decibel.service <<'UNIT'
[Unit]
Description=Decibel System One server (voice-jev test)
After=network-online.target
[Service]
WorkingDirectory=/opt/decibel
Environment=DECIBEL_DIR=/opt/decibel/Decibel-30B-A3B-v0
ExecStart=/opt/decibel/.venv/bin/uvicorn decibel_server:app --host 127.0.0.1 --port 8000
Restart=on-failure
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload && systemctl enable --now decibel.service
echo "voice-jev setup done $(date -u +%FT%TZ)"
