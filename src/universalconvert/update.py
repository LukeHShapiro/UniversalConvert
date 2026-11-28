"""Self-update from GitHub Releases.

The installed app checks the latest release of the public repository, downloads
a newer installer in the background, checks it against the published SHA-256,
and the next time the app starts it hands over to that installer (which shows
its own progress window) instead of opening.

It checks every time the app starts and then once an hour for as long as the
app stays open, but never more than once in ten minutes. A release whose
download has failed three times is left alone for a day.

Only the standard library is used. Every network address, including every
redirect target, must be https on github.com, api.github.com or a
``*.githubusercontent.com`` host. Nothing about the PC or the user is sent.
"""

from __future__ import annotations

# Importing this module must not load any DLL: the app's start-up imports it
# before anything else, possibly while the app's files are still being written
# or are briefly held by another program. So hashlib, shutil, urllib.request and
# ctypes (each backed by a .pyd file in the packaged app) are imported inside
# the functions that need them. tests/test_startup.py checks this.
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urljoin

REPO = "LukeHShapiro/UniversalConvert"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"

TIMEOUT = 10  # seconds, for connecting and for each read
MIN_INSTALLER = 1 * 1024 * 1024
MAX_INSTALLER = 2 * 1024 * 1024 * 1024
CHECK_INTERVAL = 10 * 60  # the shortest gap between two checks, in seconds
RECHECK_EVERY = 60 * 60  # while the app stays open, check again this often
MAX_REDIRECTS = 5
LOG_LINES = 200
BLOCK = 1024 * 1024
MAX_ATTEMPTS = 2  # times the installer is started for one downloaded file
HANDOVER_WINDOW = 30  # seconds in which a second copy of the app leaves the hand-over to the first
MAX_FAILURES = 3  # failed downloads of one release before it is left alone for a while
GIVE_UP_FOR = 24 * 3600  # ... for this long, in seconds

_NAME_RE = re.compile(r"^UniversalConvert-Setup-(\d+(?:\.\d+)*)\.exe$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)*)$")

INSTALL_WINDOW = 10 * 60  # seconds in which a running installer counts as the one this app started
# A lock file may look a little newer than "now": the two clocks differ by a
# rounding step, or the PC's clock was nudged. Up to this many seconds that is
# normal. Further in the future (the clock was set back) the lock counts as old,
# or it would keep the app from opening until the clock caught up.
CLOCK_SLACK = 5.0

# /NORESTARTAPPLICATIONS: Windows must not "restart applications" once the files
# are in place. That step holds the app's files for a moment, and a copy of the
# app opened in that moment cannot load them. The installer reopens the app itself.
INSTALLER_ARGS = ["/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS",
                  "/NORESTARTAPPLICATIONS", "/RELAUNCH=1"]

#: The name the installer holds for as long as it runs (SetupMutex in packaging/installer.iss).
SETUP_MUTEX = "UniversalConvertSetupMutex"


@dataclass(frozen=True)
class Release:
    version: tuple
    version_text: str
    installer_url: str
    checksum_url: str
    size: int

    @property
    def installer_name(self) -> str:
        return installer_name(self.version_text)


def installer_name(version_text: str) -> str:
    return f"UniversalConvert-Setup-{version_text}.exe"


# --------------------------------------------------------------------------
# small helpers

def updates_dir(create: bool = True) -> Path:
    override = os.environ.get("UNIVERSALCONVERT_UPDATES_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(base) / "UniversalConvert" / "updates"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def parse_version(text) -> tuple | None:
    if not isinstance(text, str):
        return None
    m = _VERSION_RE.match(text.strip())
    if not m:
        return None
    try:
        return tuple(int(p) for p in m.group(1).split("."))
    except ValueError:
        return None


def _version_text(version: tuple) -> str:
    return ".".join(str(p) for p in version)


def is_allowed_url(url) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme != "https" or not host:
            return False
        if parts.username is not None or parts.password is not None:
            return False
        if parts.port is not None:
            return False
        # Rules out "user@host", ports and odd spellings in one comparison.
        if parts.netloc.lower() != host.lower():
            return False
    except ValueError:
        return False
    host = host.lower()
    return host in ("api.github.com", "github.com") or host.endswith(".githubusercontent.com")


def _log(message: str) -> None:
    try:
        path = updates_dir() / "update.log"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        lines.append(f"{stamp} {message}")
        path.write_text("\n".join(lines[-LOG_LINES:]) + "\n", encoding="utf-8")
    except Exception:
        pass


# --------------------------------------------------------------------------
# network

class _Response:
    """What the default opener returns: status, headers and a read method."""

    def __init__(self, status, headers, raw):
        self.status = status
        self.headers = headers
        self._raw = raw

    def read(self, n=-1):
        return self._raw.read(n)

    def close(self):
        try:
            self._raw.close()
        except Exception:
            pass


def default_opener(request, timeout=TIMEOUT):
    import urllib.error
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):  # leave redirects to _open
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        r = opener.open(request, timeout=timeout)
        return _Response(getattr(r, "status", 200), r.headers, r)
    except urllib.error.HTTPError as e:  # 3xx arrive here because redirects are off
        return _Response(e.code, e.headers, e)


def _open(url, opener, accept):
    """Open an allowed address, following redirects only to allowed addresses.
    Returns a response with status 200, or raises ValueError / OSError."""
    import urllib.request

    opener = opener or default_opener
    for _ in range(MAX_REDIRECTS + 1):
        if not is_allowed_url(url):
            raise ValueError("address not allowed")
        request = urllib.request.Request(
            url, headers={"User-Agent": "UniversalConvert", "Accept": accept})
        resp = opener(request, TIMEOUT)
        status = getattr(resp, "status", None) or getattr(resp, "code", 200)
        if status in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location") if resp.headers else None
            try:
                resp.close()
            except Exception:
                pass
            if not location:
                raise ValueError("redirect without a target")
            url = urljoin(url, location)
            continue
        if status != 200:
            try:
                resp.close()
            except Exception:
                pass
            raise OSError(f"server answered {status}")
        return resp
    raise ValueError("too many redirects")


# --------------------------------------------------------------------------
# check

def check(current_version, opener=None) -> Release | None:
    try:
        current = parse_version(current_version) if isinstance(current_version, str) else tuple(current_version)
        if current is None:
            return None
        resp = _open(LATEST_URL, opener, "application/vnd.github+json")
        try:
            body = resp.read(2 * 1024 * 1024)
        finally:
            resp.close()
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            return None
        if data.get("draft") is not False or data.get("prerelease") is not False:
            return None
        version = parse_version(data.get("tag_name"))
        if version is None or version <= current:
            return None
        text = _version_text(version)
        want_exe = installer_name(text)
        want_sum = want_exe + ".sha256"
        exe = checksum = None
        assets = data.get("assets")
        if not isinstance(assets, list):
            return None
        for a in assets:
            if not isinstance(a, dict):
                continue
            if a.get("name") == want_exe:
                exe = a
            elif a.get("name") == want_sum:
                checksum = a
        if exe is None or checksum is None:
            return None
        size = exe.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            return None
        exe_url = exe.get("browser_download_url")
        sum_url = checksum.get("browser_download_url")
        if not is_allowed_url(exe_url) or not is_allowed_url(sum_url):
            return None
        return Release(version, text, exe_url, sum_url, size)
    except Exception:
        return None


# --------------------------------------------------------------------------
# download

def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(BLOCK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _remove(path: Path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _remove_skipped_installers(folder: Path, keep: str) -> None:
    """Delete downloaded installers (and half downloads) of other versions, so a
    release that was skipped does not sit in the folder for good."""
    try:
        for p in folder.iterdir():
            n = p.name
            if n == keep:
                continue
            if _NAME_RE.match(n) or (n.startswith("UniversalConvert-Setup-") and n.endswith(".exe.part")):
                _remove(p)
    except OSError:
        pass


def download(release: Release, opener=None) -> Path | None:
    part = None
    try:
        import hashlib
        import shutil

        folder = updates_dir()
        if not (MIN_INSTALLER <= release.size <= MAX_INSTALLER):
            _log("update refused: the stated size is not plausible")
            return None
        if shutil.disk_usage(folder).free < 2 * release.size:
            _log("update not downloaded: not enough free disk space")
            return None

        resp = _open(release.checksum_url, opener, "application/octet-stream")
        try:
            text = resp.read(4096).decode("ascii", "replace")
        finally:
            resp.close()
        expected = text[:64]
        if not _HEX64_RE.match(expected):
            _log("update refused: the checksum file is not valid")
            return None
        expected = expected.lower()

        name = release.installer_name
        final = folder / name
        part = folder / (name + ".part")
        _remove(part)
        h = hashlib.sha256()
        total = 0
        resp = _open(release.installer_url, opener, "application/octet-stream")
        try:
            with open(part, "wb") as out:
                while True:
                    block = resp.read(BLOCK)
                    if not block:
                        break
                    total += len(block)
                    if total > release.size:
                        break
                    h.update(block)
                    out.write(block)
        finally:
            resp.close()

        if total != release.size or not (MIN_INSTALLER <= total <= MAX_INSTALLER):
            _log("update refused: the download was the wrong size")
            _remove(part)
            return None
        if h.hexdigest() != expected:
            _log("update refused: the download did not match its checksum")
            _remove(part)
            return None

        os.replace(part, final)
        info = {"version": release.version_text, "file": name, "sha256": expected}
        tmp = folder / "pending.json.tmp"
        tmp.write_text(json.dumps(info), encoding="utf-8")
        os.replace(tmp, folder / "pending.json")
        _log(f"downloaded version {release.version_text}")
        _remove_skipped_installers(folder, name)
        return final
    except Exception as e:
        _log(f"download failed: {type(e).__name__}")
        if part is not None:
            _remove(part)
        return None


# --------------------------------------------------------------------------
# pending

def _read_pending(current_version):
    """Return (path, version tuple) of a verified, newer, downloaded installer,
    or None. Removes the leftovers of an update that is already installed."""
    folder = updates_dir(create=False)
    meta_path = folder / "pending.json"
    if not meta_path.is_file():
        return None
    info = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        return None
    name, text, digest = info.get("file"), info.get("version"), info.get("sha256")
    if not (isinstance(name, str) and isinstance(text, str) and isinstance(digest, str)):
        return None
    m = _NAME_RE.match(name)
    if not m or name != Path(name).name or "/" in name or "\\" in name:
        return None
    version = parse_version(text)
    if version is None or parse_version(m.group(1)) != version or _version_text(version) != m.group(1):
        return None
    if not _HEX64_RE.match(digest):
        return None
    current = parse_version(current_version) if isinstance(current_version, str) else tuple(current_version)
    if current is None:
        return None
    path = folder / name
    if version <= current:
        _remove(path)
        _remove(folder / "attempts.json")
        _remove(folder / "installing.lock")
        # The installer's own file cannot be removed while it is still closing.
        # The note stays until the file is gone, so a later start tries again.
        if not path.exists():
            _remove(meta_path)
        return None
    if not path.is_file():
        return None
    if _sha256_file(path) != digest.lower():
        return None
    return path, version


def _attempts(folder: Path, name: str) -> int:
    """How many times the installer for this file was already started."""
    try:
        info = json.loads((folder / "attempts.json").read_text(encoding="utf-8"))
        if isinstance(info, dict) and info.get("file") == name and isinstance(info.get("count"), int):
            return info["count"]
    except Exception:
        pass
    return 0


def _record_attempt(folder: Path, name: str) -> None:
    try:
        count = _attempts(folder, name) + 1
        (folder / "attempts.json").write_text(json.dumps({"file": name, "count": count}), encoding="utf-8")
    except Exception:
        pass


def pending(current_version) -> Path | None:
    """The verified installer to hand over to, or None. After the installer was
    started MAX_ATTEMPTS times without the app getting newer (the person cancelled
    it, or it failed), the app opens normally instead of handing over again."""
    try:
        found = _read_pending(current_version)
        if not found:
            return None
        folder = updates_dir(create=False)
        if _attempts(folder, found[0].name) >= MAX_ATTEMPTS:
            _log("the update was started twice and did not finish; opening the app as it is")
            return None
        return found[0]
    except Exception:
        return None


def installer_running() -> bool:
    """True while the UniversalConvert installer is running on this PC (it holds
    a named mutex from start to finish). Never raises; False where it cannot tell."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenMutexW.restype = ctypes.c_void_p
        kernel32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenMutexW(0x00100000, 0, SETUP_MUTEX)  # SYNCHRONIZE
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5  # it exists but may not be opened
    except Exception:
        return False


def _lock_age(folder: Path) -> float | None:
    """Seconds since a copy of the app last started the installer, or None."""
    try:
        return time.time() - (folder / "installing.lock").stat().st_mtime
    except OSError:
        return None


def _lock_is_younger_than(folder: Path, window: float) -> bool:
    """True when the lock exists and was made within the last ``window`` seconds.
    A lock dated more than CLOCK_SLACK in the future is not young: it is wrong."""
    age = _lock_age(folder)
    return age is not None and -CLOCK_SLACK <= age < window


def install_in_progress() -> bool:
    """True while an installer that a copy of this app started is still running:
    a new copy of the app should then exit without opening. Never raises."""
    try:
        return _lock_is_younger_than(updates_dir(create=False), INSTALL_WINDOW) and installer_running()
    except Exception:
        return False


def _take_handover_lock(folder: Path) -> bool:
    """True when this process may start the installer; False when it may not:
    another copy of the app did so a moment ago, or an old lock is in the way
    and cannot be removed (install_pending tells the two apart)."""
    lock = folder / "installing.lock"
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return True
        except FileExistsError:
            if _lock_is_younger_than(folder, HANDOVER_WINDOW):
                return False
            try:
                os.chmod(lock, 0o600)  # a read-only file cannot be removed on Windows
            except OSError:
                pass
            _remove(lock)
    return False


def install_pending(path) -> bool:
    """Start the installer. True when it was started, and also when another copy
    of the app started it and it is still at work (this copy should then just
    exit). False when the app should open as it is.

    An installer is never started while one is running: the second would only
    give up, and would use up one of the MAX_ATTEMPTS for nothing."""
    lock = None
    try:
        folder = updates_dir()
        if installer_running():
            if _lock_is_younger_than(folder, INSTALL_WINDOW):
                _log("another copy of the app already started the installer")
                return True
            _log("an installer is already running; opening the app as it is")
            return False
        if not _take_handover_lock(folder):
            if _lock_is_younger_than(folder, HANDOVER_WINDOW):
                _log("another copy of the app already started the installer")
                return True
            # An old lock that cannot be removed must not turn every start away.
            _log("the lock of an earlier update could not be removed; opening the app as it is")
            return False
        lock = folder / "installing.lock"
        flags = 0
        if os.name == "nt":
            flags = (getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                     | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        subprocess.Popen(
            [str(path)] + INSTALLER_ARGS,
            creationflags=flags, close_fds=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _record_attempt(folder, Path(str(path)).name)
        _log(f"started the installer {Path(str(path)).name}")
        return True
    except Exception as e:
        if lock is not None:
            _remove(lock)
        _log(f"could not start the installer: {type(e).__name__}")
        return False


# --------------------------------------------------------------------------
# background

def background_check(current_version, opener=None) -> None:
    try:
        if os.environ.get("UNIVERSALCONVERT_NO_UPDATE") == "1":
            return
        if not getattr(sys, "frozen", False) and os.environ.get("UNIVERSALCONVERT_UPDATE_FORCE") != "1":
            return
        folder = updates_dir()
        stamp = folder / "last_check.json"
        now = time.time()
        try:
            record = json.loads(stamp.read_text(encoding="utf-8"))
            last = float(record.get("time", 0))
        except Exception:
            record, last = {}, 0.0
        if 0 <= now - last < CHECK_INTERVAL:
            return
        release = check(current_version, opener=opener)
        if release is None:
            _write_stamp(stamp, now)
            _log("checked for updates: nothing newer")
            return
        try:
            have = _read_pending(current_version)
        except Exception:
            have = None
        if have is not None and have[1] >= release.version:
            _write_stamp(stamp, now)
            _log(f"version {release.version_text} is already downloaded")
            return
        failed = record.get("failed") if isinstance(record.get("failed"), dict) else {}
        try:
            same = failed.get("version") == release.version_text
            count = int(failed.get("count", 0)) if same else 0
            since = float(failed.get("time", 0)) if same else 0.0
        except Exception:
            same, count, since = False, 0, 0.0
        if count >= MAX_FAILURES and 0 <= now - since < GIVE_UP_FOR:
            _write_stamp(stamp, now, failed)
            _log(f"version {release.version_text} failed to download {count} times; it will be tried again tomorrow")
            return
        _log(f"found version {release.version_text}, downloading")
        # The check time is written only once the download is over. If the app
        # closes part way, nothing is recorded and the next start tries again.
        if download(release, opener=opener) is not None:
            _write_stamp(stamp, now)
        else:
            _write_stamp(stamp, now, {"version": release.version_text, "count": count + 1, "time": now})
    except Exception:
        pass


def _write_stamp(stamp: Path, when: float, failed: dict | None = None) -> None:
    try:
        record = {"time": when}
        if failed:
            record["failed"] = failed
        stamp.write_text(json.dumps(record), encoding="utf-8")
    except Exception as e:
        _log(f"could not record the time of the update check: {type(e).__name__}")


#: Set to end the hourly checking (the thread is a daemon, so the app closing ends it too).
_stop = threading.Event()


def _keep_checking(current_version) -> None:
    """Check now, then again every RECHECK_EVERY seconds until told to stop."""
    while True:
        background_check(current_version)
        if _stop.wait(RECHECK_EVERY):
            return


def start_background_check(current_version) -> threading.Thread:
    """Start checking in the background: once now, then hourly while the app
    stays open."""
    t = threading.Thread(target=_keep_checking, args=(current_version,),
                         name="update-check", daemon=True)
    t.start()
    return t
