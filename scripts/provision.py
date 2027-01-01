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
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import namedtuple
from urllib.parse import quote, unquote, urljoin, urlsplit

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


def staging_dir():
    """Local folder to download into first, or "" to download in place.

    Set by entrypoint.sh when the models live on a global volume. That is
    object storage: no atomic rename and no appending, which is exactly what
    a resumable .part download needs. So download locally, then copy once.
    """
    return env_str("STAGING_DIR")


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


def save_manifest(path, manifest):
    """Write after every file — a killed pod should not lose the record."""
    # No atomic rename on a global volume, so write in place there. A manifest
    # cut short is unreadable, and load_manifest() then starts a fresh one.
    tmp = path if staging_dir() else path + ".tmp"
    try:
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


def list_folder(folder, token):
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


def expand_folder(folder, token):
    """HFFolder -> [(filename relative to the folder, url, Listed)].

    Subfolders are kept, so a/x.safetensors and b/x.safetensors don't collide;
    ComfyUI shows them as "a/x.safetensors" in the dropdown.
    """
    items = list_folder(folder, token)
    if items is None:
        log("       Keeping whatever is already on the volume.")
        return []

    base = "%s/%s%s/resolve/" % (
        HF_ENDPOINT, "buckets/" if folder.kind == "buckets" else "",
        quote(folder.repo))
    if folder.rev:
        base += quote(folder.rev, safe="") + "/"
    # The bucket API matches on a string prefix: asking for "style" also
    # returns "styles-old/...". Only keep what is really inside the folder.
    prefix = folder.path + "/" if folder.path else ""

    out = []
    for item in items:
        path = item.get("path") or ""
        if not path.startswith(prefix) or not path.lower().endswith(LORA_EXTS):
            continue
        name = path[len(prefix):]
        if any(seg in ("", ".", "..") for seg in name.split("/")):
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


def parse_curl_stats(text):
    """Pull the -w line off curl's stdout: http code, bytes, seconds."""
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return {}
    parts = lines[-1].split()
    if len(parts) != 3:
        return {}
    try:
        return {"code": int(parts[0]), "bytes": float(parts[1]),
                "seconds": float(parts[2])}
    except ValueError:
        return {}


def download(url, dest, token):
    """curl to <dest>.part, then rename. Never leave a truncated real file.

    With a staging folder the .part lives there and is copied to dest instead.
    """
    part = part_path(dest)
    os.makedirs(os.path.dirname(part), exist_ok=True)
    auth, stdin_data = curl_common(token if is_huggingface(url) else "")
    stats = {}

    def run(resume):
        # curl's *default* progress meter, not --progress-bar: the plain bar
        # shows a percentage and nothing else, which tells you nothing useful
        # when an 18 GB file is crawling. The default meter has live speed and
        # ETA. It goes to stderr; the -w summary comes back on stdout.
        #
        # Plain --retry, NOT --retry-all-errors: the latter retries permanent
        # failures too, so a 403 or a full disk burns five attempts and ~30s
        # of backoff while burying the real cause in warnings. Bare --retry
        # covers only what is actually transient (timeouts, 408, 429, 5xx).
        cmd = ["curl", "-fL", "--retry", "5", "--retry-connrefused",
               "-w", "%{http_code} %{size_download} %{time_total}\n"]
        if resume:
            cmd += ["-C", "-"]
        cmd += auth + ["-o", part, "--", url]
        proc = subprocess.run(cmd, input=stdin_data, stdout=subprocess.PIPE,
                              universal_newlines=True)
        stats.update(parse_curl_stats(proc.stdout))
        return proc.returncode

    rc = run(resume=os.path.exists(part))
    # 33: server has no ranged-request support. 36: bad resume offset.
    if rc in (33, 36) and os.path.exists(part):
        log("         resume rejected by the server, restarting from zero")
        remove_quietly(part)
        rc = run(resume=False)

    if rc != 0:
        explain_failure(rc, stats.get("code"), url, part)
        return None
    if not os.path.exists(part):
        log("ERROR: curl reported success but wrote nothing for %s" % url)
        return None

    if staging_dir():
        if not copy_to_volume(part, dest):
            return None
    else:
        os.replace(part, dest)
    return {
        "size": os.path.getsize(dest),
        # Bytes moved *this run* — smaller than size when a .part was resumed.
        "bytes": stats.get("bytes"),
        "seconds": stats.get("seconds"),
    }


def part_path(dest):
    """Where the unfinished download of dest goes."""
    staging = staging_dir()
    if not staging:
        return dest + ".part"
    models_dir = env_str("MODELS_DIR", "/workspace/models")
    return os.path.join(staging, os.path.relpath(dest, models_dir) + ".part")


def copy_to_volume(part, dest):
    """Copy a finished download to the global volume and drop the local one.

    Contents only: shutil.move/copy2 would chmod, which a global volume
    refuses. If the copy fails, the local file stays so the next boot does not
    download it again.
    """
    size = os.path.getsize(part)
    started = time.time()
    try:
        with open(part, "rb") as fsrc, open(dest, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, 64 * 1024 * 1024)
        written = os.path.getsize(dest)
    except OSError as exc:
        log("ERROR: could not copy to the global volume: %s" % exc)
        remove_quietly(dest)
        return False
    if written != size:
        log("ERROR: global volume has %s of %s after the copy"
            % (human(written), human(size)))
        remove_quietly(dest)
        return False
    secs = time.time() - started
    log("         copied to the global volume in %s (%s)"
        % (human_time(secs), rate(size, secs)))
    remove_quietly(part)
    return True


def remove_quietly(path):
    try:
        if os.path.exists(path):
            os.remove(path)
            return True
    except OSError as exc:
        log("WARNING: could not remove %s: %s" % (path, exc))
    return False


def explain_failure(rc, http_code, url, part):
    """Say what actually went wrong, in one line, instead of retry noise."""
    if rc == 23:
        # Write error. On a network volume this is essentially always ENOSPC.
        log("ERROR: out of disk space while writing this file.")
        if remove_quietly(part):
            log("       removed the partial download to free the space back.")
        if staging_dir():
            log("       Deploy with a bigger container disk (50 GB is plenty).")
        else:
            log("       Grow the network volume, or delete something under "
                "$MODELS_DIR, then restart.")
        return

    if http_code in (401, 403):
        log("ERROR: HTTP %s — authorised but not permitted." % http_code)
        log("       This repo is gated. Accept the licence at %s while logged"
            % LICENCE_URL)
        log("       in as the account owning HF_TOKEN, and make sure the token")
        log("       is a classic Read token (fine-grained tokens need the")
        log("       'public gated repos' scope ticked explicitly).")
        log("       Check which account it is:")
        log("         curl -s -H \"Authorization: Bearer $HF_TOKEN\" "
            "https://huggingface.co/api/whoami-v2")
        # A permanent failure will never resume; don't hoard the bytes.
        remove_quietly(part)
        return

    if http_code == 404:
        log("ERROR: HTTP 404 — no such file. Check the URL: %s" % url)
        remove_quietly(part)
        return

    if http_code and http_code >= 400:
        log("ERROR: HTTP %s for %s" % (http_code, url))
        return

    log("ERROR: curl exited %d for %s" % (rc, url))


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


def ensure_room(path, url, token, remote):
    """Refuse to start a download that cannot possibly fit.

    Filling the volume and dying at 60% is the worst outcome: the dead .part
    keeps the space, so every later boot retries and fails a bit faster. If
    the file already on disk is provably the wrong size and there is no room
    for both, drop it first — we have already decided to replace it.
    """
    if remote is None:
        remote = remote_size(url, token)
    if remote is None:
        return True  # unknown size; let curl try

    staging = staging_dir()
    if staging:
        # The global volume grows by itself; the pod's own disk can run out.
        # A .part from an interrupted boot counts as space already paid for.
        part = part_path(path)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        avail = free_space(staging)
        need = max(remote - have, 0) + FREE_SPACE_MARGIN
        if avail is None or avail >= need:
            return True
        log("ERROR: not enough space on the pod's own disk. Need %s, have %s."
            % (human(need), human(avail)))
        log("       Files pass through %s on the way to the global volume."
            % staging)
        log("       Deploy with a bigger container disk (50 GB is plenty).")
        return False

    avail = free_space(os.path.dirname(path))
    if avail is None:
        return True

    need = remote + FREE_SPACE_MARGIN
    if avail >= need:
        return True

    if os.path.exists(path):
        stale = os.path.getsize(path)
        log("         not enough room for both copies (%s free, needs %s)"
            % (human(avail), human(need)))
        log("         the local copy is the wrong size, so removing it first")
        if remove_quietly(path):
            avail = free_space(os.path.dirname(path)) or 0
            if avail >= need:
                return True
            log("         still short after freeing %s" % human(stale))

    log("ERROR: not enough free space. Need %s, have %s."
        % (human(need), human(avail)))
    log("       Grow the network volume or delete something under $MODELS_DIR.")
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

def main():
    models_dir = env_str("MODELS_DIR", "/workspace/models")
    manifest_path = os.path.join(models_dir, MANIFEST_NAME)
    token = env_str("HF_TOKEN")

    force = env_bool("FORCE_REDOWNLOAD", False)
    skip_size_check = env_bool("SKIP_SIZE_CHECK", False)
    want_base = env_bool("DOWNLOAD_BASE_MODELS", True)

    log("models dir: %s" % models_dir)
    if staging_dir():
        os.makedirs(staging_dir(), exist_ok=True)
        log("staging:    %s (models are on a global volume)" % staging_dir())
    for sub in SUBDIRS:
        os.makedirs(os.path.join(models_dir, sub), exist_ok=True)

    # (subdir, filename, url, Listed or None)
    queue = []
    if want_base:
        queue.extend(entry + (None,) for entry in BASE_MODELS)
    else:
        log("DOWNLOAD_BASE_MODELS is off — skipping the Klein base stack")
    loras, loras_complete = resolve_loras(env_str("LORAS"), token)
    queue.extend(loras)
    queue.extend(entry + (None,)
                 for entry in parse_extra_models(env_str("EXTRA_MODELS")))

    if not token and want_base:
        log()
        log("!" * 70)
        log("HF_TOKEN is empty. flux-2-klein-9b.safetensors is in a gated repo")
        log("and will 401 without it.")
        log("Accept the licence at %s, create a classic Read token, and set" % LICENCE_URL)
        log("HF_TOKEN as a RunPod Secret. Carrying on — the ungated files")
        log("(text encoder, VAE) will still download.")
        log("!" * 70)
        log()

    manifest = load_manifest(manifest_path)
    downloaded = skipped = failed = 0
    total_bytes = total_seconds = 0.0
    failures = []
    seen = set()

    for subdir, filename, url, listed in queue:
        key = "%s/%s" % (subdir, filename)
        if key in seen:
            log("%s listed more than once, using the first entry" % key)
            continue
        seen.add(key)

        path = os.path.join(models_dir, subdir, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        before = manifest.get(key)
        action, remote = plan_file(key, path, url, manifest, token, force,
                                   skip_size_check, listed)
        if action == "skip":
            skipped += 1
            log("skip     %s" % key)
            if manifest.get(key) != before:
                save_manifest(manifest_path, manifest)
            continue

        log("download %s" % key)
        log("         <- %s" % url)
        if not ensure_room(path, url, token, remote):
            failed += 1
            failures.append(key)
            continue

        result = download(url, path, token)
        if result is None:
            failed += 1
            failures.append(key)
            continue

        size = result["size"]
        if listed and size != listed.size:
            log("ERROR: got %s, expected %s — discarding it"
                % (human(size), human(listed.size)))
            remove_quietly(path)
            failed += 1
            failures.append(key)
            continue

        manifest[key] = {"url": url, "size": size}
        if listed:
            manifest[key]["hash"] = listed.hash
        save_manifest(manifest_path, manifest)
        downloaded += 1
        moved, secs = result["bytes"], result["seconds"]
        if moved and secs:
            total_bytes += moved
            total_seconds += secs
            log("         ok, %s in %s (%s average)"
                % (human(size), human_time(secs), rate(moved, secs)))
        else:
            log("         ok, %s" % human(size))

    if env_bool("PRUNE_LORAS", False) and not loras_complete:
        log("PRUNE_LORAS: a folder in LORAS could not be read, so nothing is pruned")
    elif env_bool("PRUNE_LORAS", False):
        wanted = set("loras/%s" % name for _, name, _, _ in loras)
        if prune_loras(models_dir, manifest, wanted):
            save_manifest(manifest_path, manifest)

    log()
    log("-" * 60)
    log("downloaded %d   skipped %d   failed %d" % (downloaded, skipped, failed))
    if total_bytes and total_seconds:
        log("transferred %s in %s (%s average)"
            % (human(total_bytes), human_time(total_seconds),
               rate(total_bytes, total_seconds)))
    for key in failures:
        log("  FAILED: %s" % key)
    # A global volume has no fixed size, so its "free" figure means nothing.
    avail = None if staging_dir() else free_space(models_dir)
    if avail is not None:
        try:
            total = shutil.disk_usage(models_dir).total
            log("volume: %s free of %s" % (human(avail), human(total)))
        except OSError:
            log("volume: %s free" % human(avail))
    log("-" * 60)

    # Never block ComfyUI from starting: a missing LoRA is a broken node,
    # not a broken pod.
    return 0


if __name__ == "__main__":
    sys.exit(main())
