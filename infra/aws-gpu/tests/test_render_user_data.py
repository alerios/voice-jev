"""up.sh's user-data renderer: bundle, validation, size limit, and a syntax check of the boot script."""
import base64
import io
import subprocess
import tarfile

import pytest

import render_user_data as r

BASE = {"MODEL": "clef-omni", "REPO": "Cloudflare/clef-omni", "REV": "189097bdeaaaea246bd876310d4ae30f9a50415a",
        "PY": "3.12", "PIP": 'uv pip install -p .venv "torch==2.11.0" fastapi', "TTL_MIN": "120"}


def unpack(script: str) -> dict[str, bytes]:
    b64 = next(line for line in script.splitlines() if line.startswith('echo "') and "base64 -d" in line).split('"')[1]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


def bash_ok(script: str) -> None:
    subprocess.run(["bash", "-n"], input=script.encode(), check=True)


def test_clef_batch_replicas_render():
    out = r.render({**BASE, "CLEF_MODE": "batch", "CLEF_BATCH_MAX": "16", "CLEF_BATCH_WAIT_MS": "10", "CLEF_REPLICAS": "2"})
    assert "/usr/local/bin/clef-replicas 2" in out and "CLEF_MODE=batch" in out and "CLEF_BATCH_MAX=16" in out and "CLEF_BATCH_WAIT_MS=10" in out
    assert "CLEF_BIND=127.0.0.1" in out  # default stays loopback
    files = unpack(out)
    assert set(files) == {"server.py", "clef_batcher.py"} and b"CLEF_MODE" in files["server.py"]
    assert len(out.encode()) < r.MAX_USER_DATA
    bash_ok(out)


def test_defaults_are_todays_single_locked_server():
    out = r.render(BASE)
    assert "/usr/local/bin/clef-replicas 1" in out and "CLEF_MODE=lock" in out and "CLEF_BATCH_WAIT_MS=15" in out


def test_rig_bind_is_explicit():
    assert "CLEF_BIND=0.0.0.0" in r.render({**BASE, "CLEF_BIND": "0.0.0.0"})


def test_decibel_bundle_and_replica_guard():
    env = {**BASE, "MODEL": "decibel", "REPO": "x/y", "PY": "3.11"}
    out = r.render(env)
    assert set(unpack(out)) == {"server.py"} and "CLEF_MODE" not in out.split("ENVFILE")[1]
    bash_ok(out)
    with pytest.raises(SystemExit):
        r.render({**env, "CLEF_REPLICAS": "2"})


@pytest.mark.parametrize("bad", [{"CLEF_MODE": "turbo"}, {"CLEF_REPLICAS": "0"}, {"CLEF_REPLICAS": "9"},
                                 {"CLEF_BATCH_MAX": "0"}, {"CLEF_BATCH_WAIT_MS": "x;rm -rf /"},
                                 {"CLEF_BIND": "0.0.0.0;reboot"}])
def test_bad_values_refused(bad):
    with pytest.raises(SystemExit):
        r.render({**BASE, **bad})


def test_replica_script_is_valid_bash_and_checks_gpu_memory():
    out = r.render({**BASE, "CLEF_REPLICAS": "2"})
    script = out.split("<<'SCRIPT'\n")[1].split("\nSCRIPT\n")[0]
    bash_ok(script)
    assert "NOT started: GPU free" in script and "8000+i" in script and "CLEF_REPLICAS_FORCE" in script


def test_reconfigure_builds_validated_ssm_commands(tmp_path):
    import json, shutil, os
    shutil.copy(r.HERE / "reconfigure.sh", tmp_path / "reconfigure.sh")
    (tmp_path / "config.env").write_text("AWS_PROFILE=p\nAWS_REGION=r\n")
    (tmp_path / ".state").write_text("IID=i-123\n")
    bin_ = tmp_path / "bin"; bin_.mkdir()
    (bin_ / "aws").write_text('#!/bin/bash\necho "$@" > "' + str(tmp_path / "aws.args") + '"\necho cmd-1\n')
    (bin_ / "aws").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
    run = lambda *a: subprocess.run(["bash", str(tmp_path / "reconfigure.sh"), *a], env=env, capture_output=True, text=True)  # noqa: E731
    ok = run("CLEF_MODE=batch", "CLEF_BATCH_MAX=8", "CLEF_REPLICAS=2")
    assert ok.returncode == 0, ok.stderr
    args = (tmp_path / "aws.args").read_text()
    cmds = json.loads(args.split("--parameters ")[1].split(" --query")[0])["commands"]
    assert any("CLEF_MODE=batch" in c for c in cmds) and cmds[-1] == "/usr/local/bin/clef-replicas 2"
    assert run("CLEF_MODE=x;reboot").returncode != 0 and run("FOO=1").returncode != 0 and run("CLEF_REPLICAS=9").returncode != 0


def test_up_sh_and_scripts_have_valid_syntax():
    for f in ("up.sh", "status.sh", "tunnel.sh", "down.sh", "reconfigure.sh"):
        subprocess.run(["bash", "-n", f], check=True, cwd=r.HERE)
