"""Tests for the self-update module and the start-up hook. No network is used:
every address goes through a stand-in opener, and the installer is never run."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import types

import pytest

from universalconvert import update
from universalconvert.app import shell

BODY = os.urandom(1_300_000)
SHA = hashlib.sha256(BODY).hexdigest()
EXE_URL = "https://github.com/LukeHShapiro/UniversalConvert/releases/download/v0.4.0/UniversalConvert-Setup-0.4.0.exe"
SUM_URL = EXE_URL + ".sha256"


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = headers or {}
        self._io = io.BytesIO(body)

    def read(self, n=-1):
        return self._io.read(n)

    def close(self):
        pass


class FakeOpener:
    """Maps address -> FakeResponse arguments; records every request."""

    def __init__(self, routes):
        self.routes = routes
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append((request.full_url, dict(request.header_items()), timeout))
        route = self.routes.get(request.full_url)
        if route is None:
            raise OSError("no route " + request.full_url)
        status, headers, body = route
        return FakeResponse(status, headers, body)


def release_json(tag="v0.4.0", draft=False, prerelease=False, assets=None, size=len(BODY)):
    if assets is None:
        assets = [
            {"name": "UniversalConvert-Setup-0.4.0.exe", "browser_download_url": EXE_URL, "size": size},
            {"name": "UniversalConvert-Setup-0.4.0.exe.sha256", "browser_download_url": SUM_URL, "size": 100},
        ]
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "assets": assets}


def api(data):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    return FakeOpener({update.LATEST_URL: (200, {}, body)})


@pytest.fixture(autouse=True)
def updates(tmp_path, monkeypatch):
    folder = tmp_path / "updates"
    monkeypatch.setenv("UNIVERSALCONVERT_UPDATES_DIR", str(folder))
    monkeypatch.delenv("UNIVERSALCONVERT_NO_UPDATE", raising=False)
    monkeypatch.delenv("UNIVERSALCONVERT_UPDATE_FORCE", raising=False)
    # Whether a real installer happens to be running on this PC must not change a test.
    monkeypatch.setattr(update, "installer_running", lambda: False)
    return folder


def make_release(size=len(BODY)):
    return update.Release((0, 4, 0), "0.4.0", EXE_URL, SUM_URL, size)


def download_opener(body=BODY, digest=SHA, sum_text=None):
    text = sum_text if sum_text is not None else f"{digest}  UniversalConvert-Setup-0.4.0.exe\n"
    return FakeOpener({SUM_URL: (200, {}, text.encode()), EXE_URL: (200, {}, body)})


# ---------------------------------------------------------------- versions

@pytest.mark.parametrize("text,expected", [
    ("0.3.1", (0, 3, 1)), ("v0.3.1", (0, 3, 1)), ("1.10", (1, 10)), (" v2.0.0 ", (2, 0, 0)),
])
def test_parse_version_ok(text, expected):
    assert update.parse_version(text) == expected


@pytest.mark.parametrize("text", ["", "v", "0.3.", "a.b", "0.3.1-beta", "vv1.0", None, 3, "1..2", "0.3.1\n2"])
def test_parse_version_bad(text):
    assert update.parse_version(text) is None


def test_versions_compare_as_numbers():
    assert update.parse_version("0.10.0") > update.parse_version("0.9.0")


# ---------------------------------------------------------------- addresses

@pytest.mark.parametrize("url", [
    "https://github.com/a/b", "https://api.github.com/repos/x/y/releases/latest",
    "https://objects.githubusercontent.com/x", "https://release-assets.githubusercontent.com/y",
])
def test_allowed_urls(url):
    assert update.is_allowed_url(url)


@pytest.mark.parametrize("url", [
    "http://github.com/a", "https://evil.example/a", "https://github.com.evil.example/a",
    "https://github.com@evil.example/", "https://user:pw@github.com/a", "https://github.com:8443/a",
    "https://evilgithubusercontent.com/a", "ftp://github.com/a", "file:///c:/x", "//github.com/a",
    "https://githubusercontent.com/a", "", None, "https://github.com:443/a", "https://[::1]/a",
])
def test_refused_urls(url):
    assert not update.is_allowed_url(url)


def test_redirect_to_other_host_is_refused():
    op = FakeOpener({
        update.LATEST_URL: (302, {"Location": "https://evil.example/x"}, b""),
        "https://evil.example/x": (200, {}, b"{}"),
    })
    assert update.check("0.3.0", opener=op) is None
    assert all("evil.example" not in u for u, _, _ in op.requests)


def test_redirect_to_allowed_host_is_followed():
    data = json.dumps(release_json()).encode()
    op = FakeOpener({
        update.LATEST_URL: (302, {"Location": "https://objects.githubusercontent.com/r"}, b""),
        "https://objects.githubusercontent.com/r": (200, {}, data),
    })
    assert update.check("0.3.0", opener=op).version == (0, 4, 0)


def test_redirect_loop_gives_up():
    op = FakeOpener({update.LATEST_URL: (302, {"Location": update.LATEST_URL}, b"")})
    assert update.check("0.3.0", opener=op) is None
    assert len(op.requests) <= update.MAX_REDIRECTS + 1


def test_requests_send_only_agent_accept_and_timeout():
    op = api(release_json())
    update.check("0.3.0", opener=op)
    url, headers, timeout = op.requests[0]
    assert {k.lower() for k in headers} == {"user-agent", "accept"}
    assert headers["User-agent"] == "UniversalConvert"
    assert timeout == 10


# ---------------------------------------------------------------- check

def test_check_newer():
    r = update.check("0.3.0", opener=api(release_json()))
    assert r.version == (0, 4, 0) and r.version_text == "0.4.0"
    assert r.installer_url == EXE_URL and r.checksum_url == SUM_URL and r.size == len(BODY)


def test_check_accepts_v_prefixed_current():
    assert update.check("v0.3.0", opener=api(release_json())) is not None


def test_check_same_and_older():
    assert update.check("0.4.0", opener=api(release_json())) is None
    assert update.check("0.5.0", opener=api(release_json())) is None


def test_check_missing_files():
    a = release_json()["assets"]
    assert update.check("0.3.0", opener=api(release_json(assets=a[:1]))) is None
    assert update.check("0.3.0", opener=api(release_json(assets=a[1:]))) is None
    assert update.check("0.3.0", opener=api(release_json(assets=[]))) is None


def test_check_wrong_file_name():
    a = release_json()["assets"]
    bad = [dict(a[0], name="UniversalConvert-Setup-0.4.1.exe"), a[1]]
    assert update.check("0.3.0", opener=api(release_json(assets=bad))) is None
    bad = [a[0], dict(a[1], name="checksum.txt")]
    assert update.check("0.3.0", opener=api(release_json(assets=bad))) is None


def test_check_draft_and_prerelease():
    assert update.check("0.3.0", opener=api(release_json(draft=True))) is None
    assert update.check("0.3.0", opener=api(release_json(prerelease=True))) is None


def test_check_asset_address_not_allowed():
    a = release_json()["assets"]
    bad = [dict(a[0], browser_download_url="https://evil.example/x.exe"), a[1]]
    assert update.check("0.3.0", opener=api(release_json(assets=bad))) is None


@pytest.mark.parametrize("raw", [
    b"", b"not json", b"[]", b"null", b'{"tag_name": 5}', b'{"tag_name": "v0.4.0"}',
    json.dumps(release_json(tag="nightly")).encode(),
    json.dumps(release_json(assets="x")).encode(),
    json.dumps(release_json(assets=[1, None])).encode(),
    json.dumps(release_json(size="big")).encode(),
    json.dumps(release_json(size=0)).encode(),
    b"\xff\xfe",
])
def test_check_malformed(raw):
    assert update.check("0.3.0", opener=api(raw)) is None


def test_check_network_error_and_http_error():
    assert update.check("0.3.0", opener=FakeOpener({})) is None
    assert update.check("0.3.0", opener=FakeOpener({update.LATEST_URL: (404, {}, b"")})) is None


# ---------------------------------------------------------------- download

def test_download_happy_path(updates):
    path = update.download(make_release(), opener=download_opener())
    assert path == updates / "UniversalConvert-Setup-0.4.0.exe"
    assert path.read_bytes() == BODY
    assert not (updates / "UniversalConvert-Setup-0.4.0.exe.part").exists()
    assert json.loads((updates / "pending.json").read_text()) == {
        "version": "0.4.0", "file": "UniversalConvert-Setup-0.4.0.exe", "sha256": SHA}


def test_download_uppercase_checksum_ok():
    assert update.download(make_release(), opener=download_opener(digest=SHA.upper())) is not None


def test_download_wrong_checksum(updates):
    op = download_opener(digest="0" * 64)
    assert update.download(make_release(), opener=op) is None
    assert list(updates.glob("UniversalConvert-Setup-*")) == []
    assert not (updates / "pending.json").exists()


def test_download_wrong_size(updates):
    assert update.download(make_release(size=len(BODY) + 1), opener=download_opener()) is None
    assert update.download(make_release(size=len(BODY) - 1), opener=download_opener()) is None
    assert list(updates.glob("UniversalConvert-Setup-*")) == []
    assert not (updates / "pending.json").exists()


def test_download_too_small(updates):
    body = b"x" * 100
    op = download_opener(body=body, digest=hashlib.sha256(body).hexdigest())
    assert update.download(make_release(size=100), opener=op) is None
    assert list(updates.glob("UniversalConvert-Setup-*")) == []


def test_download_too_big_stated(updates):
    op = download_opener()
    assert update.download(make_release(size=3 * 1024 ** 3), opener=op) is None
    assert op.requests == []


def test_download_bad_checksum_file(updates):
    assert update.download(make_release(), opener=download_opener(sum_text="not a hash")) is None
    assert update.download(make_release(), opener=download_opener(sum_text="")) is None
    assert list(updates.glob("UniversalConvert-Setup-*")) == []


def test_download_disk_space(updates, monkeypatch):
    import shutil  # the updater imports it only when it downloads

    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: types.SimpleNamespace(total=1, used=1, free=2 * len(BODY) - 1))
    op = download_opener()
    assert update.download(make_release(), opener=op) is None
    assert op.requests == []
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: types.SimpleNamespace(total=1, used=1, free=2 * len(BODY)))
    assert update.download(make_release(), opener=download_opener()) is not None


def test_download_network_failure_leaves_no_part(updates):
    op = FakeOpener({SUM_URL: (200, {}, f"{SHA}\n".encode())})
    assert update.download(make_release(), opener=op) is None
    assert list(updates.glob("*.part")) == []


def test_download_refuses_disallowed_installer_address(updates):
    r = update.Release((0, 4, 0), "0.4.0", "https://evil.example/a.exe", SUM_URL, len(BODY))
    op = download_opener()
    assert update.download(r, opener=op) is None
    assert all("evil.example" not in u for u, _, _ in op.requests)


# ---------------------------------------------------------------- pending

def test_pending_happy_path(updates):
    update.download(make_release(), opener=download_opener())
    assert update.pending("0.3.0") == updates / "UniversalConvert-Setup-0.4.0.exe"


def write_pending(updates, **fields):
    info = {"version": "0.4.0", "file": "UniversalConvert-Setup-0.4.0.exe", "sha256": SHA}
    info.update(fields)
    (updates / "pending.json").write_text(json.dumps(info))


def place_installer(updates, name="UniversalConvert-Setup-0.4.0.exe", body=BODY):
    updates.mkdir(parents=True, exist_ok=True)
    (updates / name).write_bytes(body)


@pytest.mark.parametrize("name", [
    "sub\\UniversalConvert-Setup-0.4.0.exe", "sub/UniversalConvert-Setup-0.4.0.exe",
    "..\\..\\UniversalConvert-Setup-0.4.0.exe", "../UniversalConvert-Setup-0.4.0.exe",
    "C:\\Windows\\UniversalConvert-Setup-0.4.0.exe", "/etc/UniversalConvert-Setup-0.4.0.exe",
    "evil.exe", "UniversalConvert-Setup-0.4.0.exe.exe", "UniversalConvert-Setup-0.4.1.exe",
    "UniversalConvert-Setup-0.4.0.exe ", "UniversalConvert-Setup-..exe", "", None, 5,
])
def test_pending_tampered_name(updates, name):
    place_installer(updates)
    place_installer(updates, "UniversalConvert-Setup-0.4.1.exe")
    write_pending(updates, file=name)
    assert update.pending("0.3.0") is None


def test_pending_changed_after_download(updates):
    update.download(make_release(), opener=download_opener())
    with open(updates / "UniversalConvert-Setup-0.4.0.exe", "ab") as f:
        f.write(b"x")
    assert update.pending("0.3.0") is None


def test_pending_wrong_recorded_checksum(updates):
    place_installer(updates)
    write_pending(updates, sha256="0" * 64)
    assert update.pending("0.3.0") is None
    write_pending(updates, sha256="zz")
    assert update.pending("0.3.0") is None


def test_pending_already_installed_is_cleaned_up(updates):
    update.download(make_release(), opener=download_opener())
    assert update.pending("0.4.0") is None
    assert not (updates / "UniversalConvert-Setup-0.4.0.exe").exists()
    assert not (updates / "pending.json").exists()
    # and a newer app version cleans up too
    update.download(make_release(), opener=download_opener())
    assert update.pending("0.5.0") is None
    assert not (updates / "UniversalConvert-Setup-0.4.0.exe").exists()


def test_pending_version_mismatch_with_name(updates):
    place_installer(updates)
    write_pending(updates, version="0.9.0")
    assert update.pending("0.3.0") is None


def test_pending_missing_file_or_metadata(updates):
    assert update.pending("0.3.0") is None
    updates.mkdir(parents=True, exist_ok=True)
    write_pending(updates)
    assert update.pending("0.3.0") is None


@pytest.mark.parametrize("text", ["", "garbage", "[]", "null", "{}", '{"file": 1}', "\x00\x01", '{"version": []}'])
def test_pending_garbage_never_raises(updates, text):
    updates.mkdir(parents=True, exist_ok=True)
    (updates / "pending.json").write_text(text)
    assert update.pending("0.3.0") is None


def test_pending_garbage_current_version(updates):
    update.download(make_release(), opener=download_opener())
    assert update.pending(None) is None
    assert update.pending("x") is None


# ---------------------------------------------------------------- install

def test_install_pending_builds_exact_arguments(monkeypatch, tmp_path):
    calls = []

    class Spy:
        def __init__(self, args, **kw):
            calls.append((args, kw))

    monkeypatch.setattr(update.subprocess, "Popen", Spy)
    exe = tmp_path / "UniversalConvert-Setup-0.4.0.exe"
    assert update.install_pending(exe) is True
    args, kw = calls[0]
    assert args == [str(exe), "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS",
                    "/NORESTARTAPPLICATIONS", "/RELAUNCH=1"]
    assert "/VERYSILENT" not in args
    assert kw.get("close_fds") is True
    if os.name == "nt":
        assert kw["creationflags"] & 0x00000008  # DETACHED_PROCESS
        assert kw["creationflags"] & 0x00000200  # CREATE_NEW_PROCESS_GROUP
    assert kw.get("shell") is not True


def test_install_pending_failure_returns_false(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("blocked")

    monkeypatch.setattr(update.subprocess, "Popen", boom)
    assert update.install_pending(tmp_path / "x.exe") is False


# ---------------------------------------------------------------- background

def force(monkeypatch):
    monkeypatch.setenv("UNIVERSALCONVERT_UPDATE_FORCE", "1")


def test_background_not_frozen_does_nothing(updates):
    op = api(release_json())
    update.background_check("0.3.0", opener=op)
    assert op.requests == []
    assert not (updates / "last_check.json").exists()


def test_background_frozen_runs(updates, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    op = FakeOpener({update.LATEST_URL: (200, {}, json.dumps(release_json()).encode()),
                     SUM_URL: (200, {}, SHA.encode()), EXE_URL: (200, {}, BODY)})
    update.background_check("0.3.0", opener=op)
    assert (updates / "UniversalConvert-Setup-0.4.0.exe").is_file()
    assert (updates / "pending.json").is_file()
    assert (updates / "update.log").is_file()


def test_background_disabled_by_environment(updates, monkeypatch):
    force(monkeypatch)
    monkeypatch.setenv("UNIVERSALCONVERT_NO_UPDATE", "1")
    op = api(release_json())
    update.background_check("0.3.0", opener=op)
    assert op.requests == []


def test_background_ten_minute_rule(updates, monkeypatch):
    assert update.CHECK_INTERVAL == 600 and update.RECHECK_EVERY == 3600
    force(monkeypatch)
    updates.mkdir(parents=True)
    (updates / "last_check.json").write_text(json.dumps({"time": time.time() - 9 * 60}))
    op = api(release_json(tag="v0.1.0"))  # nothing newer, so the check time is renewed
    update.background_check("0.3.0", opener=op)
    assert op.requests == []
    (updates / "last_check.json").write_text(json.dumps({"time": time.time() - 11 * 60}))
    update.background_check("0.3.0", opener=op)
    assert op.requests and op.requests[0][0] == update.LATEST_URL
    assert time.time() - json.loads((updates / "last_check.json").read_text())["time"] < 60


def test_background_failing_check_is_recorded_and_not_raised(updates, monkeypatch):
    force(monkeypatch)
    op = FakeOpener({})
    update.background_check("0.3.0", opener=op)
    assert (updates / "last_check.json").is_file()
    n = len(op.requests)
    update.background_check("0.3.0", opener=op)  # inside ten minutes: no retry
    assert len(op.requests) == n


def test_background_skips_download_already_done(updates, monkeypatch):
    force(monkeypatch)
    update.download(make_release(), opener=download_opener())
    op = api(release_json())
    update.background_check("0.3.0", opener=op)
    assert [u for u, _, _ in op.requests] == [update.LATEST_URL]


def test_background_garbage_in_last_check(updates, monkeypatch):
    force(monkeypatch)
    updates.mkdir(parents=True)
    (updates / "last_check.json").write_text("garbage")
    op = api(release_json(tag="v0.1.0"))
    update.background_check("0.3.0", opener=op)
    assert len(op.requests) == 1


def test_log_is_kept_short(updates):
    for i in range(350):
        update._log(f"line {i}")
    lines = (updates / "update.log").read_text().splitlines()
    assert len(lines) == update.LOG_LINES
    assert lines[-1].endswith("line 349")


# ---------------------------------------------------------------- start-up hook

class Boom(Exception):
    pass


def fake_webview(monkeypatch, events):
    wv = types.ModuleType("webview")

    class Window:
        def __init__(self):
            self.events = types.SimpleNamespace(loaded=_Event())

    wv.FileDialog = types.SimpleNamespace(OPEN=1, FOLDER=2)
    wv.create_window = lambda *a, **k: (events.append("window"), Window())[1]
    wv.start = lambda *a, **k: events.append("start")
    dom = types.ModuleType("webview.dom")
    dom.DOMEventHandler = object
    wv.dom = dom
    monkeypatch.setitem(sys.modules, "webview", wv)
    monkeypatch.setitem(sys.modules, "webview.dom", dom)


class _Event:
    def __iadd__(self, other):
        return self


def fake_server(monkeypatch, events):
    class App:
        url = "http://127.0.0.1:1/"

        def __init__(self):
            events.append("server")

        def set_native(self, *a):
            pass

        def start(self):
            events.append("app.start")

        def stop(self):
            events.append("app.stop")

    monkeypatch.setattr(shell, "AppServer", App)


def test_startup_with_pending_update_exits_before_window_or_server(monkeypatch, tmp_path):
    events = []
    fake_webview(monkeypatch, events)
    fake_server(monkeypatch, events)
    exe = tmp_path / "UniversalConvert-Setup-9.9.9.exe"
    monkeypatch.setattr(update, "pending", lambda v: exe)
    monkeypatch.setattr(update, "install_pending", lambda p: events.append(("install", p)) or True)
    monkeypatch.setattr(update, "start_background_check", lambda v: events.append("check"))
    assert shell.main() == 0
    assert events == [("install", exe)]


def test_startup_without_pending_starts_app_and_check(monkeypatch):
    events = []
    fake_webview(monkeypatch, events)
    fake_server(monkeypatch, events)
    monkeypatch.setattr(update, "pending", lambda v: None)
    monkeypatch.setattr(update, "install_pending", lambda p: events.append("install") or True)
    monkeypatch.setattr(update, "start_background_check", lambda v: events.append("check"))
    assert shell.main() == 0
    assert "install" not in events
    assert events.index("window") < events.index("check")
    assert {"server", "app.start", "start", "app.stop"} <= set(events)


def test_startup_installer_failed_to_start_opens_app(monkeypatch, tmp_path):
    events = []
    fake_webview(monkeypatch, events)
    fake_server(monkeypatch, events)
    monkeypatch.setattr(update, "pending", lambda v: tmp_path / "x.exe")
    monkeypatch.setattr(update, "install_pending", lambda p: False)
    monkeypatch.setattr(update, "start_background_check", lambda v: events.append("check"))
    assert shell.main() == 0
    assert "window" in events and "start" in events


def test_startup_update_errors_never_stop_the_app(monkeypatch):
    events = []
    fake_webview(monkeypatch, events)
    fake_server(monkeypatch, events)

    def boom(*a, **k):
        raise Boom("x")

    monkeypatch.setattr(update, "pending", boom)
    monkeypatch.setattr(update, "start_background_check", boom)
    assert shell.main() == 0
    assert "window" in events and "start" in events


def test_start_background_check_checks_now_and_then_again_until_stopped(monkeypatch):
    seen = []
    stop = __import__("threading").Event()
    monkeypatch.setattr(update, "_stop", stop)
    monkeypatch.setattr(update, "RECHECK_EVERY", 0.01)

    def fake(v, opener=None):
        seen.append(v)
        if len(seen) == 3:
            stop.set()

    monkeypatch.setattr(update, "background_check", fake)
    t = update.start_background_check("0.3.0")
    assert t.daemon
    t.join(5)
    assert not t.is_alive()
    assert seen == ["0.3.0"] * 3     # once at the start, then again and again


# ---------------------------------------------------------------- review fixes

def spy_popen(monkeypatch):
    calls = []

    class Spy:
        def __init__(self, args, **kw):
            calls.append(args)

    monkeypatch.setattr(update.subprocess, "Popen", Spy)
    return calls


def test_unfinished_install_does_not_lock_the_app_out(updates, monkeypatch):
    """The installer is cancelled every time: the app must open from the third start."""
    calls = spy_popen(monkeypatch)
    monkeypatch.setattr(update, "HANDOVER_WINDOW", 0)
    update.download(make_release(), opener=download_opener())
    results = []
    for _ in range(4):
        events = []
        fake_webview(monkeypatch, events)
        fake_server(monkeypatch, events)
        monkeypatch.setattr(update, "start_background_check", lambda v: None)
        shell.main()
        results.append("window" in events)
    assert results == [False, False, True, True]
    assert len(calls) == 2


def test_attempts_forgotten_once_the_update_is_installed(updates, monkeypatch):
    spy_popen(monkeypatch)
    monkeypatch.setattr(update, "HANDOVER_WINDOW", 0)
    update.download(make_release(), opener=download_opener())
    update.install_pending(update.pending("0.3.0"))
    assert (updates / "attempts.json").exists()
    assert update.pending("0.4.0") is None
    assert not (updates / "attempts.json").exists()


def test_two_copies_started_together_start_one_installer(updates, monkeypatch):
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    assert shell._hand_over_to_pending_update() is True  # the second copy just exits
    assert len(calls) == 1


def test_failed_start_releases_the_hand_over_lock(updates, monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("blocked")

    monkeypatch.setattr(update.subprocess, "Popen", boom)
    assert update.install_pending(tmp_path / "x.exe") is False
    calls = spy_popen(monkeypatch)
    assert update.install_pending(tmp_path / "x.exe") is True
    assert len(calls) == 1


def test_skipped_installer_is_removed(updates):
    old = update.Release((0, 4, 0), "0.4.0", EXE_URL, SUM_URL, len(BODY))
    update.download(old, opener=download_opener())
    new_exe = EXE_URL.replace("0.4.0", "0.5.0")
    new = update.Release((0, 5, 0), "0.5.0", new_exe, new_exe + ".sha256", len(BODY))
    op = FakeOpener({new_exe + ".sha256": (200, {}, SHA.encode()), new_exe: (200, {}, BODY)})
    update.download(new, opener=op)
    assert update.pending("0.3.0") == updates / "UniversalConvert-Setup-0.5.0.exe"
    assert sorted(p.name for p in updates.glob("UniversalConvert-Setup-*")) == ["UniversalConvert-Setup-0.5.0.exe"]


class Killed(BaseException):
    pass


def test_download_cut_off_by_closing_the_app_is_retried_next_start(updates, monkeypatch):
    force(monkeypatch)

    class Dying(FakeOpener):
        def __call__(self, request, timeout):
            if request.full_url == EXE_URL:
                raise Killed()
            return super().__call__(request, timeout)

    op = Dying({update.LATEST_URL: (200, {}, json.dumps(release_json()).encode()),
                SUM_URL: (200, {}, SHA.encode())})
    with pytest.raises(Killed):
        update.background_check("0.3.0", opener=op)
    assert not (updates / "last_check.json").exists()
    good = FakeOpener({update.LATEST_URL: (200, {}, json.dumps(release_json()).encode()),
                       SUM_URL: (200, {}, SHA.encode()), EXE_URL: (200, {}, BODY)})
    update.background_check("0.3.0", opener=good)
    assert (updates / "UniversalConvert-Setup-0.4.0.exe").is_file()


def test_failed_download_is_tried_again_but_not_for_ever(updates, monkeypatch):
    force(monkeypatch)
    bad = FakeOpener({update.LATEST_URL: (200, {}, json.dumps(release_json()).encode()),
                      SUM_URL: (200, {}, SHA.encode())})  # the installer address fails
    stamp = updates / "last_check.json"

    def tries():
        return sum(1 for url, _, _ in bad.requests if url == EXE_URL)

    def age(seconds):   # pretend the last check was this long ago
        record = json.loads(stamp.read_text())
        record["time"] = time.time() - seconds
        stamp.write_text(json.dumps(record))

    update.background_check("0.3.0", opener=bad)
    assert tries() == 1 and json.loads(stamp.read_text())["failed"]["count"] == 1
    update.background_check("0.3.0", opener=bad)
    assert tries() == 1                      # not straight away
    age(11 * 60)
    update.background_check("0.3.0", opener=bad)
    assert tries() == 2                      # eleven minutes later it tries again
    age(11 * 60)
    update.background_check("0.3.0", opener=bad)
    assert tries() == 3 and json.loads(stamp.read_text())["failed"]["count"] == update.MAX_FAILURES
    age(11 * 60)
    update.background_check("0.3.0", opener=bad)
    assert tries() == 3                      # three failures: left alone for a day
    assert "tomorrow" in (updates / "update.log").read_text()
    record = json.loads(stamp.read_text())
    record["time"] = time.time() - 11 * 60
    record["failed"]["time"] = time.time() - update.GIVE_UP_FOR - 60
    stamp.write_text(json.dumps(record))
    update.background_check("0.3.0", opener=bad)
    assert tries() == 4                      # a day later it tries once more


def test_a_newer_release_is_tried_even_after_an_older_one_kept_failing(updates, monkeypatch):
    force(monkeypatch)
    updates.mkdir(parents=True)
    (updates / "last_check.json").write_text(json.dumps(
        {"time": time.time() - 11 * 60, "failed": {"version": "0.3.9", "count": 9, "time": time.time()}}))
    good = FakeOpener({update.LATEST_URL: (200, {}, json.dumps(release_json()).encode()),
                       SUM_URL: (200, {}, SHA.encode()), EXE_URL: (200, {}, BODY)})
    update.background_check("0.3.0", opener=good)
    assert (updates / "UniversalConvert-Setup-0.4.0.exe").is_file()
    assert "failed" not in json.loads((updates / "last_check.json").read_text())


def test_unwritable_check_time_does_not_stop_checking(updates, monkeypatch):
    force(monkeypatch)
    updates.mkdir(parents=True)
    (updates / "last_check.json").mkdir()  # a folder where the file should be
    op = api(release_json(tag="v0.1.0"))
    update.background_check("0.3.0", opener=op)
    assert [u for u, _, _ in op.requests] == [update.LATEST_URL]
    assert "could not record" in (updates / "update.log").read_text()


def test_installer_script_guards():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "packaging" / "installer.iss").read_text(encoding="utf-8")
    assert "SetupMutex=" in text
    lines = [l for l in text.splitlines() if l.startswith("Filename:") and "skipifsilent" in l]
    assert lines and all("not RelaunchRequested" in l for l in lines)


# ------------------------------------------------- a second copy during an install

def age_lock(updates, seconds):
    lock = updates / "installing.lock"
    old = time.time() - seconds
    os.utime(lock, (old, old))


def test_second_copy_during_a_long_install_does_not_start_another_installer(updates, monkeypatch):
    """The installer can take minutes on a slow PC: a copy of the app opened
    then must exit quietly, not start the installer again or use up an attempt."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    age_lock(updates, update.HANDOVER_WINDOW + 60)
    monkeypatch.setattr(update, "installer_running", lambda: True)
    assert shell._hand_over_to_pending_update() is True
    assert len(calls) == 1
    assert json.loads((updates / "attempts.json").read_text())["count"] == 1


def test_old_lock_with_no_installer_running_lets_the_installer_start_again(updates, monkeypatch):
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    age_lock(updates, update.HANDOVER_WINDOW + 60)
    assert shell._hand_over_to_pending_update() is True  # the fixture says: no installer running
    assert len(calls) == 2


def test_an_installer_that_never_finishes_does_not_lock_the_app_out(updates, monkeypatch):
    """Past INSTALL_WINDOW a running installer no longer turns the app away: the
    app opens as it is. No second installer is started against the stuck one,
    no attempt is used up, and nothing re-arms the wait."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    monkeypatch.setattr(update, "installer_running", lambda: True)
    age_lock(updates, update.INSTALL_WINDOW + 60)
    assert update.install_in_progress() is False
    for _ in range(3):
        assert shell._hand_over_to_pending_update() is False  # the app opens
        assert update.install_in_progress() is False  # ... and keeps opening
    assert len(calls) == 1
    assert json.loads((updates / "attempts.json").read_text())["count"] == 1
    assert "an installer is already running" in (updates / "update.log").read_text()
    # Once the stuck installer is gone, the update is tried again.
    monkeypatch.setattr(update, "installer_running", lambda: False)
    assert shell._hand_over_to_pending_update() is True
    assert len(calls) == 2


def test_no_installer_is_started_while_one_from_elsewhere_is_running(updates, monkeypatch):
    """A person runs an installer by hand while a download is waiting: starting
    the downloaded one too would only make it give up and use up an attempt."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    monkeypatch.setattr(update, "installer_running", lambda: True)
    assert not (updates / "installing.lock").exists()
    assert shell._hand_over_to_pending_update() is False
    assert calls == []
    assert not (updates / "attempts.json").exists() and not (updates / "installing.lock").exists()
    assert update.pending("0.3.0") is not None  # the download is kept for the next start


def test_installed_update_is_tidied_again_when_its_installer_could_not_be_removed(updates, monkeypatch):
    """The installer's own file is still in use for a moment after it finishes.
    The note about it stays until the file is really gone."""
    spy_popen(monkeypatch)
    path = update.download(make_release(), opener=download_opener())
    update.install_pending(update.pending("0.3.0"))
    real_remove = update._remove
    monkeypatch.setattr(update, "_remove", lambda p: None if p == path else real_remove(p))
    assert update.pending("0.4.0") is None
    assert path.exists() and (updates / "pending.json").exists()
    assert not (updates / "installing.lock").exists() and not (updates / "attempts.json").exists()
    monkeypatch.setattr(update, "_remove", real_remove)
    assert update.pending("0.4.0") is None
    assert not path.exists() and not (updates / "pending.json").exists()


def test_install_in_progress_needs_both_the_lock_and_a_running_installer(updates, monkeypatch):
    assert update.install_in_progress() is False  # no folder at all
    updates.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(update, "installer_running", lambda: True)
    assert update.install_in_progress() is False  # an installer, but not one this app started
    (updates / "installing.lock").write_text("")
    assert update.install_in_progress() is True
    monkeypatch.setattr(update, "installer_running", lambda: False)
    assert update.install_in_progress() is False
    monkeypatch.setattr(update, "installer_running", lambda: True)
    age_lock(updates, update.INSTALL_WINDOW + 1)
    assert update.install_in_progress() is False


def test_a_lock_dated_in_the_future_does_not_keep_the_app_from_opening(updates, monkeypatch):
    """The PC's clock was set back after an installer was started and cancelled.
    The lock then looks newer than now for as long as the clock is behind; it
    must count as old, or every start would exit without doing anything."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    assert len(calls) == 1
    age_lock(updates, -3600)  # an hour in the future
    assert update.install_in_progress() is False
    assert shell._hand_over_to_pending_update() is True
    assert len(calls) == 2  # the installer really was started again, not just "left to the other copy"
    age_lock(updates, -3600)
    assert update.pending("0.3.0") is None  # started twice: from now on the app opens as it is


def test_a_lock_made_this_instant_is_young_even_if_it_reads_as_a_hair_in_the_future(updates, monkeypatch):
    """The file's time and the clock can differ by a rounding step (or the clock
    was nudged a little): a second copy must still leave the hand-over alone."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    for ahead in (0.000001, 0.02, update.CLOCK_SLACK - 1):
        age_lock(updates, -ahead)
        assert update._take_handover_lock(updates) is False
        assert shell._hand_over_to_pending_update() is True  # exits, leaving it to the first copy
        monkeypatch.setattr(update, "installer_running", lambda: True)
        assert update.install_in_progress() is True
        monkeypatch.setattr(update, "installer_running", lambda: False)
    assert len(calls) == 1
    assert json.loads((updates / "attempts.json").read_text())["count"] == 1


def test_a_fresh_lock_is_young_every_time(updates):
    """Not once in four, as it was when a lock read as "0 or older" only."""
    updates.mkdir(parents=True, exist_ok=True)
    lock = updates / "installing.lock"
    for _ in range(300):
        lock.write_text("")
        assert update._lock_is_younger_than(updates, update.HANDOVER_WINDOW)
        lock.unlink()


def test_a_read_only_lock_left_behind_is_cleared(updates, monkeypatch):
    import stat

    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    updates.mkdir(parents=True, exist_ok=True)
    lock = updates / "installing.lock"
    lock.write_text("")
    age_lock(updates, 3600)
    os.chmod(lock, stat.S_IREAD)
    try:
        assert shell._hand_over_to_pending_update() is True
        assert len(calls) == 1  # the installer was started: the old lock did not stand in the way
    finally:
        if lock.exists():
            os.chmod(lock, stat.S_IWRITE | stat.S_IREAD)


def test_a_lock_that_cannot_be_removed_does_not_keep_the_app_from_opening(updates, monkeypatch):
    """Held by another program, or protected: every start used to exit as if
    another copy were installing, for ever and without a word."""
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    lock = updates / "installing.lock"
    lock.write_text("")
    age_lock(updates, 3600)
    real_remove = update._remove
    monkeypatch.setattr(update, "_remove", lambda p: None if p == lock else real_remove(p))
    for _ in range(3):
        assert shell._hand_over_to_pending_update() is False  # the app opens
    assert calls == [] and not (updates / "attempts.json").exists()
    assert "could not be removed" in (updates / "update.log").read_text()
    assert update.pending("0.3.0") is not None  # the download is kept


def test_a_future_lock_with_an_installer_running_does_not_turn_the_app_away(updates, monkeypatch):
    calls = spy_popen(monkeypatch)
    update.download(make_release(), opener=download_opener())
    assert shell._hand_over_to_pending_update() is True
    age_lock(updates, -3600)
    monkeypatch.setattr(update, "installer_running", lambda: True)
    assert update.install_in_progress() is False
    assert shell._hand_over_to_pending_update() is False  # the app opens; no second installer
    assert len(calls) == 1


def test_install_in_progress_never_raises(updates, monkeypatch):
    def boom():
        raise Boom("x")

    updates.mkdir(parents=True, exist_ok=True)
    (updates / "installing.lock").write_text("")
    monkeypatch.setattr(update, "installer_running", boom)
    assert update.install_in_progress() is False


@pytest.mark.skipif(os.name != "nt", reason="named mutexes are a Windows thing")
@pytest.mark.parametrize("handle, last_error, expected", [
    (None, 2, False),   # no such mutex: no installer
    (None, 5, True),    # it exists but may not be opened (an installer run as administrator)
    (1234, 0, True),
])
def test_installer_running_reads_the_answer_from_windows(monkeypatch, handle, last_error, expected):
    import ctypes

    monkeypatch.undo()  # the real function, not the fixture's stand-in
    closed = []

    class Function:
        def __init__(self, call):
            self.call = call

        def __call__(self, *a):
            return self.call(*a)

    class Kernel32:
        OpenMutexW = Function(lambda access, inherit, name: handle)
        CloseHandle = Function(lambda h: closed.append(h))

    monkeypatch.setattr(ctypes, "WinDLL", lambda name, **kw: Kernel32())
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error)
    assert update.installer_running() is expected
    assert closed == ([handle] if handle else [])


def test_importing_the_updater_loads_no_dll():
    """Start-up imports this module first of all; see the note at its top."""
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import universalconvert.update\n"
        "print(sorted(n for n, m in sys.modules.items() if n not in before\n"
        "             and (getattr(m, '__file__', None) or '').lower().endswith(('.pyd', '.dll', '.so'))))\n"
    )
    import subprocess
    from pathlib import Path

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_installer_running_is_false_without_an_installer(monkeypatch):
    monkeypatch.undo()  # the real function, not the fixture's stand-in
    monkeypatch.setattr(update, "SETUP_MUTEX", "UniversalConvertTestNoSuchMutex")
    assert update.installer_running() is False


@pytest.mark.skipif(os.name != "nt", reason="named mutexes are a Windows thing")
def test_installer_running_sees_a_held_mutex(monkeypatch):
    import ctypes

    monkeypatch.undo()
    name = "UniversalConvertTestMutex%d" % os.getpid()
    monkeypatch.setattr(update, "SETUP_MUTEX", name)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    assert update.installer_running() is False
    handle = kernel32.CreateMutexW(None, 0, name)
    try:
        assert handle
        assert update.installer_running() is True
    finally:
        kernel32.CloseHandle(handle)
    assert update.installer_running() is False


def test_release_script_passes_notes_by_file():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "packaging" / "release.ps1").read_text(encoding="utf-8")
    assert "--notes-file" in text and "--notes $Notes" not in text
