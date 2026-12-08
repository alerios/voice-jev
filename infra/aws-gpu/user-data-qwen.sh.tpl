#!/bin/bash
# Boot script for MODEL=qwen-audio-jev: runs the model's own Hugging Face Space app (pinned revision) on 127.0.0.1:7860,
# so the engine's qwen_audio_jev adapter works unchanged with space=http://127.0.0.1:7860. Runs once as root.
# 1) FIRST: arm the hard time limit (shutdown behaviour is "terminate": instance and disk are deleted).
shutdown -h +__TTL_MIN__ "voice-jev hard TTL reached"
date -u +%FT%TZ > /var/log/voice-jev-boot-time
exec > >(tee -a /var/log/voice-jev-setup.log) 2>&1
set -euxo pipefail

BASE=/opt/dlami/nvme; [ -d "$BASE" ] || BASE=/opt
mkdir -p "$BASE/models" && ln -sfn "$BASE/models" /opt/models
export HF_HOME=/opt/models/hf

apt-get update -y && apt-get install -y libsndfile1 ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

cd /opt/models
uv venv -p __PYTHON__ .venv
uv pip install -p .venv "torch==2.10.0" "gradio==6.32.0" "transformers==5.3.0" "spaces==0.52.1" safetensors numpy hf_xet
# Public repos (CC BY-NC-SA 4.0 weights): no token needed. Both revisions are pinned.
.venv/bin/hf download FunAudioLLM/qwen-audio-jev --repo-type space --revision __SPACE_REVISION__ --local-dir /opt/models/space
HF_XET_HIGH_PERFORMANCE=1 .venv/bin/hf download __MODEL_REPO__ --revision __REVISION__
# Pin the weights inside the app and turn the MCP endpoint off (not needed, not installed). Nothing else is patched.
sed -i 's|snapshot_download(REPO)|snapshot_download(REPO, revision="__REVISION__")|; s|mcp_server=True|mcp_server=False|' /opt/models/space/app.py
grep -c 'revision="__REVISION__"' /opt/models/space/app.py

# Bench workspace: the public voice-jev engine + clips at a pinned commit; the benchmark patch is sent later over SSM.
git clone https://github.com/alerios/voice-jev /opt/voice-jev
git -C /opt/voice-jev checkout __BENCH_BASE__
(cd /opt/voice-jev/engine && uv sync -p __PYTHON__ --frozen) || true

cat > /etc/systemd/system/decision-model.service <<UNIT
[Unit]
Description=Qwen-Audio-3.1-Jev Space app (voice-jev test)
After=network-online.target
[Service]
WorkingDirectory=/opt/models/space
Environment=HF_HOME=/opt/models/hf
Environment=GRADIO_ANALYTICS_ENABLED=False
Environment=GRADIO_SERVER_NAME=127.0.0.1
Environment=PYTHONUNBUFFERED=1
ExecStart=/opt/models/.venv/bin/python app.py
Restart=on-failure
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload && systemctl enable --now decision-model.service
echo "voice-jev setup done $(date -u +%FT%TZ)"
