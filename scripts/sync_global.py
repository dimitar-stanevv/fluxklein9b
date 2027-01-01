#!/usr/bin/env python3
"""Keep images and workflows on a global volume without ComfyUI writing there.

A Runpod global volume is object storage: no atomic rename, no chmod, slow
small writes. So ComfyUI works on the pod's own disk and this copies finished
files over. It never deletes anything on the global volume.

  sync_global.py restore <global_dir> <local_dir>     once, before ComfyUI starts
  sync_global.py watch <local_dir> <global_dir> [<local_dir> <global_dir> ...]
  sync_global.py once  <local_dir> <global_dir> [...]  one pass, for tests
"""

import os
import shutil
import sys
import time

SETTLE_SECONDS = 4      # untouched this long = finished being written
INTERVAL_SECONDS = 5    # only local stats, so an idle pass costs no requests
COMPARE_LIMIT = 4 * 1024 * 1024


def log(msg):
    print("[sync] %s" % msg, flush=True)


def files_under(root):
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if not name.startswith("."):
                path = os.path.join(folder, name)
                yield path, os.path.relpath(path, root)


def copy_bytes(src, dst):
    """Contents only. shutil.copy/copy2 would chmod, which a global volume refuses."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, 16 * 1024 * 1024)


def same_content(a, b, size):
    """An edited workflow can keep its size, so small files are compared."""
    try:
        if os.path.getsize(b) != size:
            return False
        if size > COMPARE_LIMIT:
            return True
        with open(a, "rb") as fa, open(b, "rb") as fb:
            return fa.read() == fb.read()
    except OSError:
        return False


def restore(global_dir, local_dir):
    """Copy global -> local where the global copy is missing locally or newer.

    A local file newer than its global copy is an edit that did not get copied
    before the pod stopped; keep it, and watch() will send it over.
    """
    copied = 0
    for src, rel in files_under(global_dir):
        dst = os.path.join(local_dir, rel)
        try:
            if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
                continue
            copy_bytes(src, dst)
            copied += 1
        except OSError as exc:
            log("WARNING: could not restore %s: %s" % (rel, exc))
    return copied


def sync_once(local_dir, global_dir, done, now=None):
    """Copy new or changed files over. done remembers what is already there."""
    now = time.time() if now is None else now
    copied = []
    for src, rel in files_under(local_dir):
        try:
            st = os.stat(src)
            stamp = (st.st_size, st.st_mtime)
            if done.get(src) == stamp or now - st.st_mtime < SETTLE_SECONDS:
                continue
            dst = os.path.join(global_dir, rel)
            if not same_content(src, dst, st.st_size):
                copy_bytes(src, dst)
                copied.append(dst)
            done[src] = stamp
        except OSError as exc:
            # Not marked done, so the next pass tries again.
            log("WARNING: could not copy %s: %s" % (rel, exc))
    return copied


def main(argv):
    if len(argv) < 3 or len(argv) % 2 == 0 or argv[0] not in ("restore", "watch", "once"):
        print(__doc__)
        return 1
    mode, dirs = argv[0], argv[1:]
    pairs = list(zip(dirs[::2], dirs[1::2]))

    if mode == "restore":
        for global_dir, local_dir in pairs:
            log("restored %d file(s) from %s" % (restore(global_dir, local_dir), global_dir))
        return 0

    done = {}
    while True:
        for local_dir, global_dir in pairs:
            for path in sync_once(local_dir, global_dir, done):
                log("saved %s" % path)
        if mode == "once":
            return 0
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
