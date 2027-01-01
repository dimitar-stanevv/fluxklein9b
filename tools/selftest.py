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

import fastfetch  # noqa: E402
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


class Ranged(Quiet):
    """Serves byte ranges like Hugging Face's storage does. Counts requests."""

    hits = []

    def do_GET(self):
        Ranged.hits.append(self.path)
        path = self.translate_path(self.path)
        if self.path.startswith("/moved/"):  # a signed link one redirect away
            self.send_response(302)
            self.send_header("Location", "/" + self.path[len("/moved/"):])
            self.end_headers()
            return
        if not os.path.isfile(path):
            self.send_error(404)
            return
        data = read(path)
        first, _, last = self.headers["Range"].partition("=")[2].partition("-")
        part = data[int(first):int(last) + 1]
        self.send_response(206)
        self.send_header("Content-Range", "bytes %s-%s/%d" % (first, last, len(data)))
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)


def serve(handler, folder):
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(handler, directory=folder))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d/" % server.server_port


def check_fastfetch(tmp):
    fastfetch.CHUNK = 100000
    web = os.path.join(tmp, "web")
    payload = os.urandom(1234567)
    write(os.path.join(web, "x.bin"), payload)
    for handler, url in ((Ranged, "moved/x.bin"), (Quiet, "x.bin")):
        server, base = serve(handler, web)
        good = fastfetch.Job(os.path.join(tmp, handler.__name__, "x"), url=base + url)
        gone = fastfetch.Job(os.path.join(tmp, handler.__name__, "y"), url=base + "nope")
        wrong = fastfetch.Job(os.path.join(tmp, handler.__name__, "z"), url=base + url, size=5)
        fastfetch.fetch_all([good, gone, wrong], log=lambda m: None)
        assert good.error is None and read(good.dst) == payload
        assert gone.error.code == 404 and wrong.error is not None
        assert os.listdir(os.path.join(tmp, handler.__name__)) == ["x"], "left junk behind"
        server.shutdown()
    copy = fastfetch.Job(os.path.join(tmp, "copy"), src=os.path.join(web, "x.bin"))
    fastfetch.fetch_all([copy], log=lambda m: None)
    assert copy.error is None and read(copy.dst) == payload


def check_provision(tmp):
    """First pod downloads and uploads; the next one copies, offline. Bad copies heal."""
    web, store = os.path.join(tmp, "web"), os.path.join(tmp, "global")
    model, lora = os.urandom(300000), os.urandom(250000)
    write(os.path.join(web, "m.safetensors"), model)
    write(os.path.join(web, "x.safetensors"), lora)
    server, base = serve(Ranged, web)
    os.environ.update(DOWNLOAD_BASE_MODELS="false", GLOBAL_MODELS=store,
                      EXTRA_MODELS="vae|m.safetensors|" + base + "m.safetensors",
                      LORAS=base + "x.safetensors")
    for name in ("HF_TOKEN", "FORCE_REDOWNLOAD", "SKIP_SIZE_CHECK", "PRUNE_LORAS"):
        os.environ.pop(name, None)

    def boot(name):
        del Ranged.hits[:]
        os.environ["MODELS_DIR"] = models = os.path.join(tmp, name)
        provision.main()
        assert read(os.path.join(models, "vae/m.safetensors")) == model
        assert read(os.path.join(models, "loras/x.safetensors")) == lora
        return models

    boot("pod1")
    assert Ranged.hits
    assert read(os.path.join(store, "vae/m.safetensors")) == model
    assert read(os.path.join(store, "loras/x.safetensors")) == lora
    stamp = os.stat(os.path.join(store, provision.MANIFEST_NAME)).st_mtime_ns

    write(os.path.join(store, "loras/mine.safetensors"), b"by hand")
    pod2 = boot("pod2")
    assert not Ranged.hits, "downloaded something the volume already has"
    assert os.path.islink(os.path.join(pod2, "loras/mine.safetensors"))
    assert os.stat(os.path.join(store, provision.MANIFEST_NAME)).st_mtime_ns == stamp, \
        "an unchanged boot wrote to the volume"
    boot("pod2")  # the same pod, restarted
    assert not Ranged.hits

    write(os.path.join(store, "vae/m.safetensors"), model[:1000])  # upload cut short
    boot("pod3")
    assert Ranged.hits and read(os.path.join(store, "vae/m.safetensors")) == model

    os.environ["GLOBAL_MODELS"] = ""  # no volume at all
    boot("pod4")
    assert Ranged.hits
    server.shutdown()


def check_workflows(tmp):
    """A bucket's workflows/ folder fills the sidebar and never eats an edit."""
    web, sidebar, bundled = (os.path.join(tmp, d) for d in ("web", "sidebar", "bundled"))
    for name in ("new", "stock", "edited"):
        write(os.path.join(web, "workflows", name + ".json"), b"mine")
    write(os.path.join(bundled, "stock.json"), b"bundled")
    write(os.path.join(sidebar, "stock.json"), b"bundled")
    write(os.path.join(bundled, "edited.json"), b"bundled")
    write(os.path.join(sidebar, "edited.json"), b"changed on the pod")
    server, base = serve(Ranged, web)
    os.environ.update(WORKFLOWS_DIR=sidebar, BUNDLED_WORKFLOWS=bundled)
    listing = [{"path": "workflows/%s.json" % n, "size": 4} for n in ("new", "stock", "edited")]
    listing += [{"path": "optimizer.json", "size": 4}, {"path": "workflows/../x.json", "size": 4}]
    link = provision.HF_ENDPOINT + "/buckets/me/loras"
    provision._listings[provision.parse_hf_folder(link)] = listing
    real, provision.folder_link = provision.folder_link, lambda folder: base
    provision.fetch_workflows(link, "")
    provision.folder_link = real
    assert read(os.path.join(sidebar, "new.json")) == b"mine"
    assert read(os.path.join(sidebar, "stock.json")) == b"mine"
    assert read(os.path.join(sidebar, "edited.json")) == b"changed on the pod"
    assert sorted(os.listdir(sidebar)) == ["edited.json", "new.json", "stock.json"]
    del os.environ["WORKFLOWS_DIR"]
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
    for check in (check_fastfetch, check_provision, check_workflows, check_sync, check_restore):
        with tempfile.TemporaryDirectory() as folder:
            check(folder)
        print("selftest: %s ok" % check.__name__)
