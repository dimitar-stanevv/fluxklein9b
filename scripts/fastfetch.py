"""Fetch many big files at once, each in parallel pieces.

One stream from a Runpod volume or from Hugging Face is slow; many are not.
Measured 2027-01-01 on a global volume: 114 MB/s with one reader, about
1000 MB/s with 16. So every file is cut into chunks and a pool of workers fills
them in, whether the source is a mounted volume or a download link.

A file is written to <dst>.part and renamed when complete, so a half-finished
one never looks usable. Standard library + curl only. The same file is used in
the fluxklein9b and minimax-h3-template repos: keep the copies identical.
"""

import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit

WORKERS = int(os.environ.get("FETCH_WORKERS") or 16)
CHUNK = int(os.environ.get("FETCH_CHUNK_MB") or 64) * 1024 * 1024
ATTEMPTS = 5
BLOCK = 4 * 1024 * 1024
HF_HOSTS = ("huggingface.co", "hf.co")


class FetchError(Exception):
    """Something a retry will not fix. code is the HTTP status, if any."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class Job:
    """One file: from src (a path) or url, to dst.

    size may be None for a url: it is asked for then. error is None on success.
    """

    def __init__(self, dst, size=None, src=None, url=None, token=None):
        self.dst, self.size, self.src, self.url, self.token = dst, size, src, url, token
        self.error = None
        self.seconds = 0.0
        self._lock = threading.Lock()
        self._direct = None
        self._fd = None
        self._left = 0
        self._started = None

    @property
    def part(self):
        return self.dst + ".part"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def probe(url, token=None):
    """Follow redirects by hand -> (final url, size or None, ranges ok, send token).

    By hand because the token must reach Hugging Face and nobody else: the last
    hop is a signed link on a storage host that needs no token.
    """
    for _ in range(10):
        ours = bool(token) and urlsplit(url).hostname in HF_HOSTS \
            and urlsplit(url).scheme == "https"
        headers = {"Range": "bytes=0-0", "User-Agent": "fastfetch"}
        if ours:
            headers["Authorization"] = "Bearer " + token
        try:
            with _opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if r.status == 206:
                    total = (r.headers.get("Content-Range") or "").rpartition("/")[2]
                    return url, int(total) if total.isdigit() else None, True, ours
                length = r.headers.get("Content-Length")
                return url, int(length) if length else None, False, ours
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308) and exc.headers.get("Location"):
                url = urljoin(url, exc.headers["Location"])
                continue
            if exc.code in (408, 425, 429) or exc.code >= 500:
                raise OSError("HTTP %d" % exc.code)
            raise FetchError("HTTP %d" % exc.code, exc.code)
    raise FetchError("too many redirects")


def _retry(action):
    for attempt in range(ATTEMPTS):
        try:
            return action()
        except FetchError:
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            if getattr(exc, "errno", None) == 28:
                raise FetchError("out of disk space")
            if attempt == ATTEMPTS - 1:
                raise FetchError("gave up after %d attempts: %s" % (ATTEMPTS, exc))
            time.sleep(min(2 ** attempt, 15))


def _direct(job, fresh=False):
    """The signed link for a job, asked for once and again when it stops working."""
    with job._lock:
        if fresh or job._direct is None:
            job._direct = probe(job.url, job.token)
        return job._direct


def _pump(readinto, fd, offset, length):
    """Copy exactly length bytes from readinto() to fd at offset."""
    buf = memoryview(bytearray(BLOCK))
    done = 0
    while done < length:
        n = readinto(buf[:min(BLOCK, length - done)])
        if not n:
            raise OSError("ended %d bytes early" % (length - done))
        put = 0
        while put < n:
            put += os.pwrite(fd, buf[put:n], offset + done + put)
        done += n


def _from_path(job, offset, length):
    with open(job.src, "rb", buffering=0) as f:
        f.seek(offset)
        _pump(f.readinto, job._fd, offset, length)


def _from_url(job, offset, length, fresh):
    url, _, ranges, ours = _direct(job, fresh)
    cmd = ["curl", "-sSf", "--connect-timeout", "20", "--speed-limit", "100000",
           "--speed-time", "30"]
    if ranges:
        cmd += ["-r", "%d-%d" % (offset, offset + length - 1)]
    config = ""
    if ours:  # over stdin: argv is readable by every process
        cmd += ["-K", "-"]
        config = 'header = "Authorization: Bearer %s"\n' % job.token
    proc = subprocess.Popen(cmd + ["--", url], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    try:
        proc.stdin.write(config.encode())
        proc.stdin.close()
        _pump(proc.stdout.readinto, job._fd, offset, length)
    finally:
        proc.kill()
        proc.stdout.close()
        proc.wait()


def _run_chunk(job, offset, length, progress):
    tries = []

    def once():
        tries.append(1)
        if job.error or not length:
            return
        if job.src:
            _from_path(job, offset, length)
        else:
            _from_url(job, offset, length, fresh=len(tries) > 1)

    try:
        _retry(once)
        progress(length)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest
        job.error = job.error or (exc if isinstance(exc, FetchError) else FetchError(str(exc)))
    with job._lock:
        job._left -= 1
        if job._left == 0:
            _finish(job)


def _finish(job):
    if job._fd is not None:
        os.close(job._fd)
        job._fd = None
    job.seconds = time.time() - job._started
    try:
        if job.error is None:
            os.replace(job.part, job.dst)
            return
    except OSError as exc:
        job.error = FetchError(str(exc))
    try:
        os.remove(job.part)
    except OSError:
        pass


def _prepare(job):
    """Size, folder and an empty file of the right length."""
    try:
        if job.src:
            job.size = os.path.getsize(job.src)
            ranges = True
        else:
            _, size, ranges, _ = _retry(lambda: _direct(job))
            if size is None:
                raise FetchError("the server does not say how big the file is")
            if job.size is not None and job.size != size:
                raise FetchError("expected %d bytes, the server has %d" % (job.size, size))
            job.size = size
        os.makedirs(os.path.dirname(job.dst), exist_ok=True)
        job._fd = os.open(job.part, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(job._fd, job.size)
    except (OSError, FetchError) as exc:
        job.error = exc if isinstance(exc, FetchError) else FetchError(str(exc))
        return []
    step = CHUNK if ranges else max(job.size, 1)
    return [(off, min(step, job.size - off)) for off in range(0, job.size, step)] or [(0, 0)]


def fetch_all(jobs, log=print, workers=WORKERS):
    """Fetch every job; earlier jobs first. Returns (bytes, seconds)."""
    jobs = list(jobs)
    started = time.time()
    state = {"bytes": 0, "said": started}
    lock = threading.Lock()

    def progress(n):
        with lock:
            state["bytes"] += n
            now = time.time()
            if now - state["said"] >= 10:
                state["said"] = now
                log("... %.1f GB so far, %.0f MB/s"
                    % (state["bytes"] / 1e9, state["bytes"] / 1e6 / (now - started)))

    with ThreadPoolExecutor(workers) as pool:
        chunks = list(pool.map(_prepare, jobs))
        for job, parts in zip(jobs, chunks):
            job._started = time.time()
            job._left = len(parts)
            for offset, length in parts:
                pool.submit(_run_chunk, job, offset, length, progress)
    return state["bytes"], time.time() - started


def link_rest(store, local, skip=()):
    """Show files that are only on the volume in the local folder, as symlinks.

    They load at the volume's single-stream speed, but nothing disappears just
    because this template did not put it there.
    """
    made = 0
    for folder, dirs, names in os.walk(store):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, store)
            dst = os.path.join(local, rel)
            if name.startswith(".") or name.endswith(".part") or rel in skip \
                    or os.path.lexists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(path, dst)
            made += 1
    return made


def upload(src, dst):
    """Copy one finished file to a global volume: contents only, front to back.

    Object storage has no rename, no chmod and no writing out of order. A copy
    cut short has the wrong size, which the next boot notices.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb", buffering=0) as a, open(dst, "wb", buffering=0) as b:
        buf = memoryview(bytearray(16 * 1024 * 1024))
        while True:
            n = a.readinto(buf)
            if not n:
                break
            put = 0
            while put < n:
                put += b.write(buf[put:n])
    if os.path.getsize(dst) != os.path.getsize(src):
        raise OSError("the copy on the volume has the wrong size")
