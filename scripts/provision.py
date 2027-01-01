#!/usr/bin/env python3
"""Idempotent model downloader for the ComfyUI / FLUX.2 Klein RunPod template.

Everything is driven by environment variables set in the RunPod template, so
adding a LoRA never means editing code. Everything lands under $MODELS_DIR
(default /workspace/models) in ComfyUI's standard subdirectories.

The point of this script is what it *doesn't* do: on a restart with an
unchanged config it downloads nothing. Files listed one by one cost no network
calls at all; a Hugging Face folder in LORAS costs one listing request, which
is how new files in it get noticed. See `plan_file()` for the skip rules and
`.provision-manifest.json` for the state it keeps.

With a global volume (GLOBAL_MODELS) the files are kept there and copied to the
pod's own disk, because ComfyUI reads with a single stream and that is slow on
any remote volume. Anything not on the volume yet is downloaded straight to the
pod and sent to the volume afterwards.

Usage: provision.py [main|loras|upload]
  main    the Klein stack and EXTRA_MODELS: what ComfyUI needs to start
  loras   workflows and LORAS, while ComfyUI is already starting
  upload  send new files to the global volume
Without an argument: all three.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, unquote, urljoin, urlsplit

import fastfetch

MANIFEST_NAME = ".provision-manifest.json"

SUBDIRS = (
    "diffusion_models",
    "text_encoders",
    "clip",
    "vae",
    "loras",
    "controlnet",
    "upscale_models",
    "clip_vision",
    "embeddings",
    "style_models",
)

MODEL_EXTS = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".sft",
    ".gguf",
    ".onnx",
)

# What a folder in LORAS downloads. Everything else in there (README, sample
# images, optimizer.pt from a training run) is not a LoRA and is left alone.
LORA_EXTS = (".safetensors", ".sft")

# *.json in this folder of a LORAS bucket goes to ComfyUI's workflow sidebar.
WORKFLOWS_FOLDER = "workflows/"

HF_ENDPOINT = "https://huggingface.co"

# Size and content hash as reported by a Hugging Face folder listing.
Listed = namedtuple("Listed", "size hash")

# A folder to expand. kind is "buckets" or "models"; rev is None for buckets.
HFFolder = namedtuple("HFFolder", "kind repo rev path")

LICENCE_URL = "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B"

# subdir, filename, url — the full bf16 Klein 9B stack, ~34.9 GB.
BASE_MODELS = (
    (
        "diffusion_models",
        "flux-2-klein-9b.safetensors",
        "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/resolve/main/flux-2-klein-9b.safetensors",
    ),
    (
        "text_encoders",
        "qwen_3_8b.safetensors",
        "https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-9b/resolve/main/split_files/text_encoders/qwen_3_8b.safetensors",
    ),
    (
        "vae",
        "flux2-vae.safetensors",
        "https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-9b/resolve/main/split_files/vae/flux2-vae.safetensors",
    ),
)

# Black Forest Labs gate every FLUX.2 repo behind a click-through licence.
# Note the HF search API reports gated: null for these — only a real request
# tells you the truth, and it is a 401.
GATED_URL_PREFIXES = ("https://huggingface.co/black-forest-labs/",)

# Leave the volume a little room so a full disk doesn't also break ComfyUI's
# own writes (outputs, user settings, Manager installs).
FREE_SPACE_MARGIN = 512 * 1024 * 1024


def log(msg=""):
    print("[provision] %s" % msg if msg else "", flush=True)


def env_str(name, default=""):
    return (os.environ.get(name) or default).strip()


def env_bool(name, default=False):
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


def human(n):
    if n is None:
        return "unknown"
    step = 1024.0
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < step or unit == "TiB":
            return "%.1f %s" % (n, unit) if unit != "B" else "%d B" % n
        n /= step
    return "%.1f TiB" % n


def human_time(seconds):
    if not seconds:
        return "unknown"
    if seconds < 1:
        return "<1s"
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return "%dh%02dm" % (hours, minutes)
    if minutes:
        return "%dm%02ds" % (minutes, secs)
    return "%ds" % secs


def rate(num_bytes, seconds):
    if not seconds or not num_bytes:
        return "unknown"
    return "%s/s" % human(num_bytes / seconds)


def store_dir():
    """The models folder on a global volume, or "" without one."""
    return env_str("GLOBAL_MODELS")


def free_space(path):
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


# --------------------------------------------------------------------------
# env parsing
# --------------------------------------------------------------------------

def split_entries(raw):
    """Split a multi-entry env var.

    Separators: newline, ';', or a comma that is immediately followed by a
    URL. A bare comma is *not* a separator — it shows up inside query
    strings often enough that treating it as one breaks real URLs.
    """
    if not raw:
        return []
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r",(?=\s*https?://)", "\n", text)
    text = text.replace(";", "\n")
    out = []
    for line in text.split("\n"):
        line = line.strip().strip('"').strip("'").strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def filename_from_url(url):
    """Filename from the URL *path*, ignoring the query string.

    .../resolve/main/my_lora.safetensors?download=true -> my_lora.safetensors
    """
    path = urlsplit(url).path
    name = unquote(path.rsplit("/", 1)[-1]).strip()
    return os.path.basename(name)


def ensure_ext(name):
    if not name.lower().endswith(MODEL_EXTS):
        name += ".safetensors"
    return name


def parse_lora_entry(entry):
    """'name=url' or a bare url -> (filename, url), or None if unusable."""
    entry = entry.strip()
    if not entry:
        return None

    if entry.lower().startswith(("http://", "https://")):
        # Bare URL. Never split on '=' here: query strings are full of them.
        url = entry
        name = filename_from_url(url)
    else:
        # First '=' only, for the same reason.
        name, sep, url = entry.partition("=")
        if not sep:
            log("skipping unparseable LORAS entry: %r" % entry)
            return None
        name = os.path.basename(unquote(name.strip()))
        url = url.strip()
        if not url.lower().startswith(("http://", "https://")):
            log("skipping LORAS entry with no usable URL: %r" % entry)
            return None
        if not name:
            name = filename_from_url(url)

    if not name:
        log("could not work out a filename for: %r" % entry)
        return None
    return ensure_ext(name), url


def parse_hf_folder(entry):
    """A link to a whole bucket / repo / folder -> HFFolder, else None.

    https://huggingface.co/buckets/me/loras                 the whole bucket
    https://huggingface.co/buckets/me/loras/resolve/        same
    https://huggingface.co/buckets/me/loras/tree/styles     one folder in it
    https://huggingface.co/me/my-loras[/tree/main/styles]   a model repo
    hf://buckets/me/loras, buckets/me/loras                 shorthand

    A link that ends in a model filename is a single file, not a folder.
    """
    entry = entry.strip()
    lowered = entry.lower()
    if lowered.startswith("hf://"):
        path = entry[len("hf://"):]
    elif lowered.startswith("buckets/"):
        path = entry
    elif is_huggingface(entry):
        path = urlsplit(entry).path
    else:
        return None

    segs = [unquote(p) for p in path.split("?", 1)[0].split("/") if p]
    if not segs or segs[-1].lower().endswith(MODEL_EXTS):
        return None

    if segs[0] == "buckets":
        if len(segs) < 3:
            return None
        rest = segs[3:]
        if rest and rest[0] in ("resolve", "tree"):
            rest = rest[1:]
        return HFFolder("buckets", "/".join(segs[1:3]), None, "/".join(rest))

    if len(segs) < 2 or segs[0] in ("datasets", "spaces", "api"):
        return None
    rest = segs[2:]
    rev = "main"
    if rest:
        if rest[0] not in ("resolve", "tree") or len(rest) < 2:
            return None
        rev, rest = rest[1], rest[2:]
    return HFFolder("models", "/".join(segs[:2]), rev, "/".join(rest))


def same_file(url):
    """Comparison key: the same file with or without ?download=true."""
    parts = urlsplit(url)
    return parts.hostname, unquote(parts.path)


def resolve_loras(raw, token):
    """LORAS -> ([(subdir, filename, url, Listed or None)], complete).

    complete is False when a folder could not be listed. The caller must not
    prune then: "could not ask" is not the same as "no longer there".
    """
    singles, folders = [], []
    for entry in split_entries(raw):
        folder = parse_hf_folder(entry)
        if folder:
            folders.append(folder)
            continue
        parsed = parse_lora_entry(entry)
        if parsed:
            singles.append(("loras", parsed[0], parsed[1], None))

    out = list(singles)
    # A file that is also listed on its own keeps the name it was given there.
    already = set(same_file(url) for _, _, url, _ in singles)
    complete = True
    for folder in folders:
        found = expand_folder(folder, token)
        if not found:
            complete = False
            continue
        for name, url, listed in found:
            if same_file(url) not in already:
                already.add(same_file(url))
                out.append(("loras", name, url, listed))
    return out, complete


def parse_extra_models(raw):
    """'folder|filename|url' per entry. 'folder|url' also works."""
    out = []
    for entry in split_entries(raw):
        parts = [p.strip() for p in entry.split("|")]
        if len(parts) >= 3:
            folder, name, url = parts[0], parts[1], "|".join(parts[2:])
        elif len(parts) == 2:
            folder, url = parts
            name = filename_from_url(url)
        else:
            log("skipping unparseable EXTRA_MODELS entry: %r" % entry)
            continue
        if not folder or not url.lower().startswith(("http://", "https://")):
            log("skipping unparseable EXTRA_MODELS entry: %r" % entry)
            continue
        name = os.path.basename(unquote(name))
        if not name:
            log("could not work out a filename for: %r" % entry)
            continue
        out.append((os.path.basename(folder), name, url))
    return out


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------

def load_manifest(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
        log("manifest was not an object, starting a fresh one")
    except FileNotFoundError:
        pass
    except (ValueError, OSError) as exc:
        log("could not read manifest (%s), starting a fresh one" % exc)
    return {}


def save_manifest(path, manifest, in_place=False):
    """Write after every step — a killed pod should not lose the record.

    in_place for a global volume, which has no atomic rename. A manifest cut
    short is unreadable, and load_manifest() then starts a fresh one.
    """
    tmp = path if in_place else path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        if tmp != path:
            os.replace(tmp, path)
    except OSError as exc:
        log("WARNING: could not write manifest: %s" % exc)


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

def is_huggingface(url):
    return urlsplit(url).hostname in ("huggingface.co", "cdn-lfs.huggingface.co")


def curl_common(token):
    """Auth goes in over stdin, not argv — argv is world-readable in /proc."""
    if token:
        return ["-K", "-"], 'header = "Authorization: Bearer %s"\n' % token
    return [], None


def remote_size(url, token):
    """Content-Length of the final response, or None if we can't tell."""
    auth, stdin_data = curl_common(token if is_huggingface(url) else "")
    cmd = ["curl", "-sIL", "--max-time", "60"] + auth + ["--", url]
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
    except OSError as exc:
        log("HEAD failed (%s)" % exc)
        return None
    if proc.returncode != 0:
        return None
    size = None
    for line in proc.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                # Last one wins: -L means we see every hop's headers.
                size = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return size


_listings = {}


def list_folder(folder, token):
    """list_folder_now(), asked once per run: LoRAs and workflows share it."""
    if folder not in _listings:
        _listings[folder] = list_folder_now(folder, token)
    return _listings[folder]


def list_folder_now(folder, token):
    """Every file under an HFFolder as the API's dicts, or None on failure."""
    url = "%s/api/%s/%s/tree" % (HF_ENDPOINT, folder.kind, quote(folder.repo))
    if folder.rev:
        url += "/" + quote(folder.rev, safe="")
    if folder.path:
        url += "/" + quote(folder.path)
    url += "?recursive=true"

    items = []
    while url:
        # Never follow a paging link off Hugging Face with the token attached.
        auth, stdin_data = curl_common(token if is_huggingface(url) else "")
        cmd = ["curl", "-sSL", "--max-time", "60", "--retry", "3",
               "-w", "\n%{http_code}\n%header{link}"] + auth + ["--", url]
        try:
            proc = subprocess.run(cmd, input=stdin_data, stdout=subprocess.PIPE,
                                  universal_newlines=True)
        except OSError as exc:
            log("ERROR: could not run curl (%s)" % exc)
            return None
        parts = proc.stdout.rsplit("\n", 2)
        code = parts[1] if len(parts) == 3 else "000"
        if proc.returncode != 0 or code != "200":
            log("ERROR: could not list %s (HTTP %s)." % (folder_name(folder), code))
            if code in ("401", "403", "404"):
                log("       Check the link. If it is private, HF_TOKEN must belong to an")
                log("       account that can read it%s."
                    % ("" if token else " — HF_TOKEN is empty right now"))
            return None
        try:
            page = json.loads(parts[0])
        except ValueError:
            page = None
        if not isinstance(page, list):
            log("ERROR: unexpected listing for %s" % folder_name(folder))
            return None
        items.extend(i for i in page
                     if isinstance(i, dict) and i.get("type") == "file")
        following = re.search(r'<([^>]+)>;\s*rel="next"', parts[2])
        url = urljoin(url, following.group(1)) if following else None
    return items


def folder_name(folder):
    prefix = "buckets/" if folder.kind == "buckets" else ""
    return prefix + folder.repo + ("/" + folder.path if folder.path else "")


def folder_link(folder):
    base = "%s/%s%s/resolve/" % (
        HF_ENDPOINT, "buckets/" if folder.kind == "buckets" else "",
        quote(folder.repo))
    if folder.rev:
        base += quote(folder.rev, safe="") + "/"
    return base


def safe_name(name):
    return not any(seg in ("", ".", "..") for seg in name.split("/"))


def find_workflows(raw, token):
    """LORAS -> [(name, url, size)] for every *.json in a workflows/ folder."""
    out = []
    for entry in split_entries(raw):
        folder = parse_hf_folder(entry)
        if not folder:
            continue
        prefix = (folder.path + "/" if folder.path else "") + WORKFLOWS_FOLDER
        for item in list_folder(folder, token) or []:
            path = item.get("path") or ""
            name = path[len(prefix):]
            if path.startswith(prefix) and name.lower().endswith(".json") and safe_name(name):
                out.append((name, folder_link(folder) + quote(path), item.get("size")))
    return out


def untouched(path, bundled):
    """True if path is missing or still the copy that came with the image."""
    if not os.path.exists(path):
        return True
    try:
        with open(path, "rb") as a, open(bundled, "rb") as b:
            return a.read() == b.read()
    except OSError:
        return False


def fetch_workflows(raw, token):
    """Your own workflows, without overwriting one you edited on this pod or volume."""
    sidebar = env_str("WORKFLOWS_DIR")
    if not sidebar:
        return
    bundled = env_str("BUNDLED_WORKFLOWS", "/opt/workflows")
    jobs = []
    for name, url, size in find_workflows(raw, token):
        dst = os.path.join(sidebar, name)
        if untouched(dst, os.path.join(bundled, name)):
            jobs.append(fastfetch.Job(dst, url=url, size=size, token=token))
        else:
            log("workflow %s was edited here, leaving it alone" % name)
    if jobs:
        fastfetch.fetch_all(jobs, log=log)
        for job in jobs:
            if job.error:
                log("WARNING: workflow %s: %s" % (os.path.basename(job.dst), job.error))
        log("%d workflow(s) from your bucket" % sum(1 for j in jobs if not j.error))


def expand_folder(folder, token):
    """HFFolder -> [(filename relative to the folder, url, Listed)].

    Subfolders are kept, so a/x.safetensors and b/x.safetensors don't collide;
    ComfyUI shows them as "a/x.safetensors" in the dropdown.
    """
    items = list_folder(folder, token)
    if items is None:
        log("       Keeping whatever is already on the volume.")
        return []

    base = folder_link(folder)
    # The bucket API matches on a string prefix: asking for "style" also
    # returns "styles-old/...". Only keep what is really inside the folder.
    prefix = folder.path + "/" if folder.path else ""

    out = []
    for item in items:
        path = item.get("path") or ""
        if not path.startswith(prefix) or not path.lower().endswith(LORA_EXTS):
            continue
        name = path[len(prefix):]
        if not safe_name(name):
            log("skipping suspicious path in %s: %r" % (folder_name(folder), path))
            continue
        lfs = item.get("lfs") or {}
        out.append((name, base + quote(path),
                    Listed(item.get("size"),
                           item.get("xetHash") or lfs.get("oid") or item.get("oid"))))
    if out:
        log("%s: %d LoRA file(s)" % (folder_name(folder), len(out)))
    else:
        log("WARNING: no %s files in %s — check the path"
            % (" / ".join(LORA_EXTS), folder_name(folder)))
    return out


def remove_quietly(path):
    try:
        if os.path.exists(path):
            os.remove(path)
            return True
    except OSError as exc:
        log("WARNING: could not remove %s: %s" % (path, exc))
    return False


def explain_failure(key, url, error):
    """Say what actually went wrong, in a few lines, instead of retry noise."""
    log("ERROR: %s: %s" % (key, error))
    if error.code in (401, 403):
        log("       Authorised but not permitted. If this is the Klein model, accept")
        log("       the licence at %s while logged in" % LICENCE_URL)
        log("       as the account owning HF_TOKEN, and make sure the token is a")
        log("       classic Read token (fine-grained tokens need the 'public gated")
        log("       repos' scope ticked explicitly). Check which account it is:")
        log("         curl -s -H \"Authorization: Bearer $HF_TOKEN\" "
            "https://huggingface.co/api/whoami-v2")
    elif error.code == 404:
        log("       No such file. Check the URL: %s" % url)
    elif "disk space" in str(error):
        log("       Deploy with a bigger container disk, or grow the network volume.")


# --------------------------------------------------------------------------
# planning
# --------------------------------------------------------------------------

def plan_file(key, path, url, manifest, token, force, skip_size_check,
              listed=None):
    """Decide what to do with one file.

    Returns (action, remote_size) where action is 'download' or 'skip'.
    listed is what the folder listing said about it, if it came from one.
    """
    known_size = listed.size if listed else None
    if force:
        return "download", known_size

    if not os.path.exists(path):
        return "download", known_size

    local_size = os.path.getsize(path)
    record = manifest.get(key)

    if listed and not skip_size_check:
        # The listing already answered everything a HEAD would, plus a hash —
        # which matters, because two LoRAs of the same rank are the same size.
        old_hash = (record or {}).get("hash")
        if local_size == listed.size and old_hash in (None, listed.hash):
            manifest[key] = {"url": url, "size": local_size, "hash": listed.hash}
            return "skip", None
        log("  %s: changed on Hugging Face — re-downloading" % key)
        return "download", listed.size

    # Known file, unchanged config: the fast path — no network call at all.
    if record and record.get("url") == url and record.get("size") == local_size:
        return "skip", None

    if skip_size_check:
        manifest[key] = {"url": url, "size": local_size}
        return "skip", None

    remote = remote_size(url, token)
    if remote is None:
        # Can't tell. Trust what's on disk rather than burn 18 GB of transfer.
        log("  %s: remote size unknown, keeping the local file" % key)
        return "skip", None
    if remote == local_size:
        manifest[key] = {"url": url, "size": local_size}
        return "skip", None

    log("  %s: local %s vs remote %s — re-downloading"
        % (key, human(local_size), human(remote)))
    return "download", remote


def on_store(store, key, url, listed, records):
    """Is a complete, current copy of this file on the global volume?"""
    record = records.get(key)
    if not record or record.get("url") != url:
        return False
    if listed and (record.get("size") != listed.size
                   or record.get("hash") not in (None, listed.hash)):
        return False
    try:
        return os.path.getsize(os.path.join(store, key)) == record.get("size")
    except OSError:
        return False


def prune_loras(models_dir, manifest, wanted_keys):
    """Drop manifest-tracked LoRAs that are no longer listed in LORAS."""
    removed = 0
    for key in sorted(k for k in manifest if k.startswith("loras/")):
        if key in wanted_keys:
            continue
        path = os.path.join(models_dir, key)
        try:
            if os.path.exists(path):
                os.remove(path)
                log("pruned %s" % key)
            manifest.pop(key, None)
            removed += 1
        except OSError as exc:
            log("WARNING: could not prune %s: %s" % (key, exc))
    return removed


# --------------------------------------------------------------------------

def fetch_queue(queue, models_dir, manifest, token):
    """Bring every (subdir, filename, url, Listed or None) to models_dir."""
    force = env_bool("FORCE_REDOWNLOAD", False)
    skip_size_check = env_bool("SKIP_SIZE_CHECK", False)
    store = store_dir()
    stored = load_manifest(os.path.join(store, MANIFEST_NAME)) if store else {}

    wanted, seen, skipped = [], set(), 0
    for subdir, filename, url, listed in queue:
        key = "%s/%s" % (subdir, filename)
        if key in seen:
            log("%s listed more than once, using the first entry" % key)
            continue
        seen.add(key)
        path = os.path.join(models_dir, key)
        if os.path.islink(path):  # left by link_rest() on an earlier boot
            remove_quietly(path)
        action, size = plan_file(key, path, url, manifest, token, force,
                                 skip_size_check, listed)
        if action == "skip":
            skipped += 1
            continue
        if not force and store and on_store(store, key, url, listed, stored):
            record = stored[key]
            job = fastfetch.Job(path, src=os.path.join(store, key), size=record["size"])
        else:
            record = {"url": url}
            if listed:
                record["hash"] = listed.hash
            job = fastfetch.Job(path, url=url, size=size,
                                token=token if is_huggingface(url) else "")
        wanted.append((key, job, dict(record)))

    def run(batch):
        for where, jobs in (("the global volume", [j for _, j, _ in batch if j.src]),
                            ("the internet", [j for _, j, _ in batch if j.url])):
            if jobs:
                log("getting %d file(s) from %s" % (len(jobs), where))
                moved, secs = fastfetch.fetch_all(jobs, log=log)
                log("         %s in %s (%s)"
                    % (human(moved), human_time(secs), rate(moved, secs)))

    # Refuse what cannot fit, rather than filling the disk and dying at 60%.
    avail = free_space(models_dir)
    fits = []
    for item in wanted:
        need = (item[1].size or 0)
        if avail is not None and need + FREE_SPACE_MARGIN > avail:
            item[1].error = fastfetch.FetchError(
                "not enough disk space: needs %s, %s free" % (human(need), human(avail)))
            continue
        if avail is not None:
            avail -= need
        fits.append(item)
    run(fits)

    # A bad copy on the volume must not cost the pod its model: download it.
    again = []
    for key, job, record in fits:
        if job.error and job.src:
            log("%s: %s; downloading it instead" % (key, job.error))
            again.append((key, fastfetch.Job(job.dst, url=record["url"], size=record["size"],
                          token=token if is_huggingface(record["url"]) else ""), record))
    run(again)

    failures = []
    redone = set(key for key, _, _ in again)
    for key, job, record in [w for w in wanted if w[0] not in redone] + again:
        if job.error:
            explain_failure(key, record["url"], job.error)
            failures.append(key)
            continue
        record["size"] = job.size
        manifest[key] = record
    return len(wanted) - len(failures), skipped, failures


def phase_main(models_dir, manifest, token):
    queue = []
    if env_bool("DOWNLOAD_BASE_MODELS", True):
        queue.extend(entry + (None,) for entry in BASE_MODELS)
        if not token:
            log("!" * 70)
            log("HF_TOKEN is empty. flux-2-klein-9b.safetensors is in a gated repo")
            log("and will 401 without it, unless it is on your volume already.")
            log("Accept the licence at %s, create a classic Read token, and set" % LICENCE_URL)
            log("HF_TOKEN as a RunPod Secret. Carrying on.")
            log("!" * 70)
    else:
        log("DOWNLOAD_BASE_MODELS is off — skipping the Klein base stack")
    queue.extend(entry + (None,)
                 for entry in parse_extra_models(env_str("EXTRA_MODELS")))
    return fetch_queue(queue, models_dir, manifest, token)


def phase_loras(models_dir, manifest, token):
    fetch_workflows(env_str("LORAS"), token)
    loras, complete = resolve_loras(env_str("LORAS"), token)
    result = fetch_queue(loras, models_dir, manifest, token)

    if env_bool("PRUNE_LORAS", False) and not complete:
        log("PRUNE_LORAS: a folder in LORAS could not be read, so nothing is pruned")
    elif env_bool("PRUNE_LORAS", False):
        wanted = set("loras/%s" % name for _, name, _, _ in loras)
        prune_loras(models_dir, manifest, wanted)
        if store_dir():
            path = os.path.join(store_dir(), MANIFEST_NAME)
            stored = load_manifest(path)
            if prune_loras(store_dir(), stored, wanted):
                save_manifest(path, stored, in_place=True)

    # LoRAs gone from the bucket, files you put on the volume by hand, or all
    # of them if Hugging Face is down: still usable, straight from the volume.
    if store_dir():
        linked = fastfetch.link_rest(store_dir(), models_dir, skip=result[2])
        if linked:
            log("%d more file(s) on the global volume are linked, not copied" % linked)
    return result


def phase_upload(models_dir, manifest):
    """Send files the global volume does not have yet, a few at a time."""
    store = store_dir()
    path = os.path.join(store, MANIFEST_NAME)
    stored = load_manifest(path)
    new = []
    for key, record in sorted(manifest.items()):
        local = os.path.join(models_dir, key)
        listed = Listed(record.get("size"), record.get("hash")) if record.get("hash") else None
        if os.path.isfile(local) and not os.path.islink(local) \
                and not on_store(store, key, record.get("url"), listed, stored):
            new.append(key)
    if not new:
        return
    log("sending %d new file(s) to the global volume; keep the pod running" % len(new))
    # Recorded before the copy: one cut short then has the wrong size for its
    # record, and the next boot sees that.
    for key in new:
        stored[key] = manifest[key]
    save_manifest(path, stored, in_place=True)

    def send(key):
        try:
            fastfetch.upload(os.path.join(models_dir, key), os.path.join(store, key))
            return True
        except OSError as exc:
            log("WARNING: could not save %s to the global volume: %s" % (key, exc))
            return False

    with ThreadPoolExecutor(4) as pool:
        sent = sum(pool.map(send, new))
    log("global volume: %d of %d new file(s) saved" % (sent, len(new)))


def main(argv=()):
    phases = list(argv) or ["main", "loras"] + (["upload"] if store_dir() else [])
    models_dir = env_str("MODELS_DIR", "/workspace/models")
    manifest_path = os.path.join(models_dir, MANIFEST_NAME)
    token = env_str("HF_TOKEN")

    for sub in SUBDIRS:
        os.makedirs(os.path.join(models_dir, sub), exist_ok=True)
    manifest = load_manifest(manifest_path)
    missing = []

    for phase in phases:
        if phase == "upload":
            if store_dir():
                phase_upload(models_dir, manifest)
            continue
        before = json.dumps(manifest, sort_keys=True)
        run = phase_main if phase == "main" else phase_loras
        fetched, skipped, failures = run(models_dir, manifest, token)
        if json.dumps(manifest, sort_keys=True) != before:
            save_manifest(manifest_path, manifest)
        log("%s: fetched %d, already here %d, failed %d"
            % ("models" if phase == "main" else "LoRAs", fetched, skipped, len(failures)))
        for key in failures:
            log("  FAILED: %s" % key)
        if phase == "main":
            missing = failures

    # ComfyUI starts either way: a missing file is a broken node, not a broken
    # pod. The exit code only tells entrypoint.sh to say so.
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
