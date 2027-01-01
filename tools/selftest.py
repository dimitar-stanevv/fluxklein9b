#!/usr/bin/env python3
"""Offline checks for the global volume path (make check). No GPU, no network."""

import functools
import http.server
import os
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import provision  # noqa: E402
import sync_global  # noqa: E402


def write(path, data, age=60):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def no_rename(*args):
    raise AssertionError("rename used on a global volume")


def check_provision(tmp):
    """Downloads are staged, copied, recorded, then skipped. Broken copies heal."""
    web, models, staging = (os.path.join(tmp, d) for d in ("web", "models", "staging"))
    payload = os.urandom(300000)
    write(os.path.join(web, "x.safetensors"), payload)
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=web))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/x.safetensors" % server.server_port

    os.environ.update(MODELS_DIR=models, DOWNLOAD_BASE_MODELS="false", LORAS=url)
    for name in ("HF_TOKEN", "EXTRA_MODELS", "FORCE_REDOWNLOAD", "SKIP_SIZE_CHECK"):
        os.environ.pop(name, None)
    dest = os.path.join(models, "loras", "x.safetensors")
    manifest = os.path.join(models, provision.MANIFEST_NAME)

    os.environ["STAGING_DIR"] = staging
    real_replace, os.replace = os.replace, no_rename
    try:
        provision.main()
        assert read(dest) == payload
        assert provision.load_manifest(manifest)["loras/x.safetensors"]["size"] == len(payload)
        left = [n for _, _, names in os.walk(staging) for n in names]
        assert not left, "staging not cleaned up: %s" % left

        written = os.stat(manifest).st_mtime_ns, os.stat(dest).st_mtime_ns
        provision.main()
        assert written == (os.stat(manifest).st_mtime_ns, os.stat(dest).st_mtime_ns), \
            "an unchanged boot wrote to the volume"

        write(dest, payload[:1000])  # a copy cut short by a pod stop
        provision.main()
        assert read(dest) == payload, "a truncated copy was not replaced"
    finally:
        os.replace = real_replace

    # Without a staging folder (network volume) nothing changes.
    os.environ["STAGING_DIR"] = ""
    os.remove(dest)
    provision.main()
    assert read(dest) == payload and not os.path.exists(dest + ".part")
    server.shutdown()


def check_sync(tmp):
    local, remote = os.path.join(tmp, "local"), os.path.join(tmp, "global")
    done = {}
    write(os.path.join(local, "a.png"), b"one")
    write(os.path.join(local, "sub", "b.png"), b"two")
    write(os.path.join(local, "busy.png"), b"half", age=0)
    write(os.path.join(local, ".global-folder"), b"name")
    assert len(sync_global.sync_once(local, remote, done)) == 2
    assert not os.path.exists(os.path.join(remote, "busy.png")), "copied an unfinished file"
    assert not os.path.exists(os.path.join(remote, ".global-folder"))
    assert sync_global.sync_once(local, remote, done) == []

    write(os.path.join(local, "a.png"), b"uno", age=30)  # same size, new content
    assert len(sync_global.sync_once(local, remote, done)) == 1
    assert read(os.path.join(remote, "a.png")) == b"uno"

    os.remove(os.path.join(local, "a.png"))
    sync_global.sync_once(local, remote, done)
    assert os.path.exists(os.path.join(remote, "a.png")), "sync deleted a file"


def check_restore(tmp):
    remote, local = os.path.join(tmp, "global"), os.path.join(tmp, "local")
    write(os.path.join(remote, "new.json"), b"g")
    write(os.path.join(remote, "stale.json"), b"g", age=10)
    write(os.path.join(local, "stale.json"), b"l", age=60)
    write(os.path.join(remote, "edited.json"), b"g", age=60)
    write(os.path.join(local, "edited.json"), b"l", age=10)
    assert sync_global.restore(remote, local) == 2
    assert read(os.path.join(local, "new.json")) == b"g"
    assert read(os.path.join(local, "stale.json")) == b"g"
    assert read(os.path.join(local, "edited.json")) == b"l", "lost an unsaved edit"


if __name__ == "__main__":
    for check in (check_provision, check_sync, check_restore):
        with tempfile.TemporaryDirectory() as folder:
            check(folder)
        print("selftest: %s ok" % check.__name__)
