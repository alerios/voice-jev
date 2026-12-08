"""up.sh against a fake `aws` CLI: the off-switches are armed before any step that can fail, a failure after
run-instances tears the box down, and RIG_SG_ID is checked before anything is created. No AWS calls are made."""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
COPY = ["up.sh", "down.sh", "render_user_data.py", "user-data.sh.tpl", "decibel_server.py", "clef_server.py",
        "clef_batcher.py"]
CONFIG = """AWS_PROFILE=test
AWS_REGION=us-west-2
VPC_ID=vpc-0123456789abcdef0
SUBNET_ID="subnet-aaaa"
INSTANCE_PROFILE=voice-jev-gpu-ssm
INSTANCE_TYPE=g7e.4xlarge
MODEL=${MODEL:-decibel}
TTL_MIN=120
REAPER_HOURS=24
OWNER_TAG=voice-jev
"""
FAKE_AWS = r"""#!/usr/bin/env bash
echo "$*" >> "$AWS_LOG"
[ -n "${FAIL_ON:-}" ] && [ "$2" = "$FAIL_ON" ] && { echo "fake failure" >&2; exit 254; }
case "$1 $2" in
  "sts get-caller-identity") echo 123456789012 ;;
  "ssm get-parameter") echo ami-0123456789abcdef0 ;;
  "ec2 create-security-group") echo sg-0aaaaaaaaaaaaaaaa ;;
  "ec2 run-instances") echo i-0bbbbbbbbbbbbbbbb ;;
  "ec2 describe-security-groups") echo sg-0ccccccccccccccc0 ;;
esac
exit 0
"""


def run_up(tmp_path, **env):
    box = tmp_path / "box"
    box.mkdir()
    for f in COPY:
        shutil.copy(HERE / f, box / f)
    (box / "config.env").write_text(CONFIG)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "aws").write_text(FAKE_AWS)
    (bindir / "aws").chmod(0o755)
    log = tmp_path / "aws.log"
    full = {"PATH": f"{bindir}:/usr/bin:/bin", "AWS_LOG": str(log), "HOME": str(tmp_path), **env}
    p = subprocess.run(["bash", str(box / "up.sh")], env=full, capture_output=True, text=True)
    calls = log.read_text().splitlines() if log.exists() else []
    return p, calls, box


def idx(calls, needle):
    return next(i for i, c in enumerate(calls) if needle in c)


def test_ingress_failure_after_launch_tears_down_and_switches_were_armed_first(tmp_path):
    p, calls, box = run_up(tmp_path, RIG_SG_ID="sg-0ccccccccccccccc0", FAIL_ON="authorize-security-group-ingress")
    assert p.returncode != 0
    ingress = idx(calls, "authorize-security-group-ingress")
    assert idx(calls, "run-instances") < idx(calls, "put-metric-alarm") < ingress
    assert idx(calls, "events put-rule") < ingress and idx(calls, "events put-targets") < ingress
    after = calls[ingress + 1:]
    assert any("terminate-instances --instance-ids i-0bbbbbbbbbbbbbbbb" in c for c in after)
    assert any("delete-alarms" in c for c in after) and any("delete-rule" in c for c in after)
    assert any("delete-security-group --group-id sg-0aaaaaaaaaaaaaaaa" in c for c in after)
    assert not (box / ".state").exists()


def test_bad_rig_sg_id_is_refused_before_anything_is_created(tmp_path):
    p, calls, _ = run_up(tmp_path, RIG_SG_ID="sg-1;x")
    assert p.returncode != 0 and "RIG_SG_ID" in p.stdout
    assert not any("create-security-group" in c or "run-instances" in c for c in calls)


def test_unknown_rig_sg_id_is_refused_before_anything_is_created(tmp_path):
    p, calls, _ = run_up(tmp_path, RIG_SG_ID="sg-0ccccccccccccccc0", FAIL_ON="describe-security-groups")
    assert p.returncode != 0
    assert not any("create-security-group" in c or "run-instances" in c for c in calls)


def test_success_opens_one_port_per_gpu_and_keeps_the_box(tmp_path):
    p, calls, box = run_up(tmp_path, MODEL="clef-omni", CLEF_GPUS="2", RIG_SG_ID="sg-0ccccccccccccccc0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert any("FromPort=8000,ToPort=8001," in c for c in calls)
    assert not any("terminate-instances" in c for c in calls)
    state = (box / ".state").read_text()
    assert "IID=i-0bbbbbbbbbbbbbbbb" in state and "ALARM=" in state and "RULE=" in state
