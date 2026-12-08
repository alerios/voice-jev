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
    assert "REPLICAS=2" in out and "CLEF_MODE=batch" in out and "CLEF_BATCH_MAX=16" in out and "CLEF_BATCH_WAIT_MS=10" in out
    assert "CLEF_BIND=127.0.0.1" in out  # default stays loopback
    files = unpack(out)
    assert set(files) == {"server.py", "clef_batcher.py"} and b"CLEF_MODE" in files["server.py"]
    assert len(out.encode()) < r.MAX_USER_DATA
    bash_ok(out)


def test_defaults_are_todays_single_locked_server():
    out = r.render(BASE)
    assert "REPLICAS=1" in out and "CLEF_MODE=lock" in out and "CLEF_BATCH_WAIT_MS=15" in out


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


def test_up_sh_and_scripts_have_valid_syntax():
    for f in ("up.sh", "status.sh", "tunnel.sh", "down.sh"):
        subprocess.run(["bash", "-n", f], check=True, cwd=r.HERE)
