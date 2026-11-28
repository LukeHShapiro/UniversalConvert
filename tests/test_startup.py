"""Tests for the first moments of the desktop app (``universalconvert.startup``).

Nothing here opens a window, starts a process or touches a real installer: the
loader, the restart and the message box are replaced by recorders.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from universalconvert import APP_NAME, startup, update

PROJECT = Path(__file__).resolve().parent.parent

# The real things, kept from before any test replaces them.
REAL_UPDATE = {name: getattr(update, name) for name in ("pending", "install_in_progress", "_remove")}
REAL_SLEEP = time.sleep


class Boom(Exception):
    pass


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    """A private updates folder, no installer, nothing waiting, no real pauses."""
    monkeypatch.setenv("UNIVERSALCONVERT_UPDATES_DIR", str(tmp_path / "updates"))
    monkeypatch.delenv(startup._TRY_ENV, raising=False)
    monkeypatch.delenv(startup._SINCE_ENV, raising=False)
    monkeypatch.setattr(update, "installer_running", lambda: False)
    monkeypatch.setattr(update, "install_in_progress", lambda: False)
    monkeypatch.setattr(update, "pending", lambda version: None)
    monkeypatch.setattr(startup.time, "sleep", lambda seconds: None)
    return tmp_path / "updates"


@pytest.fixture
def events(monkeypatch):
    """Records what start-up did, in order."""
    seen = []
    monkeypatch.setattr(startup, "_load_app", lambda: (seen.append("load") or (lambda: seen.append("run") or 0)))
    monkeypatch.setattr(startup, "_restart", lambda n, since: seen.append(("restart", n)) or True)
    monkeypatch.setattr(startup, "_tell", lambda text: seen.append(("tell", text)) or True)
    return seen


def frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)


def kinds(events):
    return [e[0] if isinstance(e, tuple) else e for e in events]


# ------------------------------------------------------------------ the order

def test_an_ordinary_start_loads_and_runs_the_app(events):
    assert startup.main([]) == 0
    assert events == ["load", "run"]


def test_the_apps_own_result_is_returned(monkeypatch, events):
    monkeypatch.setattr(startup, "_load_app", lambda: (lambda: 7))
    assert startup.main([]) == 7


def test_a_waiting_update_is_handed_over_before_anything_is_loaded(monkeypatch, events, tmp_path):
    exe = tmp_path / "UniversalConvert-Setup-9.9.9.exe"
    monkeypatch.setattr(update, "pending", lambda version: exe)
    monkeypatch.setattr(update, "install_pending", lambda path: events.append(("install", path)) or True)
    assert startup.main([]) == 0
    assert events == [("install", exe)]


def test_an_installer_that_would_not_start_does_not_stop_the_app(monkeypatch, events, tmp_path):
    monkeypatch.setattr(update, "pending", lambda version: tmp_path / "x.exe")
    monkeypatch.setattr(update, "install_pending", lambda path: False)
    assert startup.main([]) == 0
    assert events == ["load", "run"]


def test_update_errors_never_stop_the_app(monkeypatch, events):
    def boom(*a, **k):
        raise Boom("x")

    monkeypatch.setattr(update, "pending", boom)
    assert startup.main([]) == 0
    assert events == ["load", "run"]


def test_a_copy_opened_during_our_own_install_exits_without_doing_anything(monkeypatch, events):
    monkeypatch.setattr(update, "install_in_progress", lambda: True)
    monkeypatch.setattr(update, "pending", lambda version: events.append("pending"))
    assert startup.main([]) == 0
    assert events == []


def test_the_copy_the_installer_opens_is_not_turned_away(monkeypatch, events):
    """The installer is still running when it opens the app: that copy must
    wait for it and then start, not exit."""
    monkeypatch.setattr(update, "install_in_progress", lambda: True)
    answers = [True, True, True, False]
    monkeypatch.setattr(update, "installer_running", lambda: (events.append("asked") or answers.pop(0)))
    assert startup.main([startup.AFTER_INSTALL]) == 0
    assert events == ["asked", "asked", "asked", "asked", "load", "run"]


def test_the_copy_the_installer_opens_waits_before_it_hands_over(monkeypatch, events, tmp_path):
    """A newer download may be waiting when a person runs an installer by hand.
    Starting it while the first installer is still closing would only fail."""
    exe = tmp_path / "UniversalConvert-Setup-9.9.9.exe"
    answers = [True, True, False]
    monkeypatch.setattr(update, "installer_running", lambda: (events.append("asked") or answers.pop(0)))
    monkeypatch.setattr(update, "pending", lambda version: exe)
    monkeypatch.setattr(update, "install_pending", lambda path: events.append(("install", path)) or True)
    assert startup.main([startup.AFTER_INSTALL]) == 0
    assert events == ["asked", "asked", "asked", ("install", exe)]


def test_an_ordinary_start_does_not_wait_for_an_installer(monkeypatch, events):
    monkeypatch.setattr(update, "installer_running", lambda: events.append("asked") or True)
    assert startup.main([]) == 0
    assert events == ["load", "run"]


def test_the_wait_for_the_installer_gives_up(monkeypatch):
    ticks = [0.0, 10.0, 20.0, 61.0]
    asked = []

    def running():
        asked.append(1)
        if len(asked) > 50:  # a lost deadline must fail this test, not hang it
            raise AssertionError("the wait never gave up")
        return True

    monkeypatch.setattr(startup.time, "monotonic", lambda: ticks.pop(0) if ticks else 99.0)
    monkeypatch.setattr(update, "installer_running", running)
    assert startup.wait_for_installer(60) is False
    assert len(asked) == 3


def test_the_wait_for_the_installer_never_raises(monkeypatch):
    def boom():
        raise Boom("x")

    monkeypatch.setattr(update, "installer_running", boom)
    assert startup.wait_for_installer(60) is True


# ------------------------------------------------- when the files cannot be loaded

def failing_load(monkeypatch, events, text="DLL load failed while importing _x: in use"):
    def load():
        events.append("load")
        raise ImportError("IMPORTANT: PLEASE READ\n\nOriginal error was: " + text)

    monkeypatch.setattr(startup, "_load_app", load)


def test_files_that_cannot_be_loaded_yet_mean_a_pause_and_a_fresh_start(monkeypatch, events, quiet):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setattr(startup.time, "sleep", lambda seconds: events.append(("sleep", seconds)))
    assert startup.main([]) == 0
    assert events == ["load", ("sleep", startup.RETRY_PAUSE), ("restart", 1)]
    log = (quiet / "update.log").read_text(encoding="utf-8")
    assert "could not load its files" in log and "DLL load failed while importing _x: in use" in log
    assert "PLEASE READ" not in log  # the last line of the error, not the whole essay
    assert f"starting again (try 2 of {startup.MAX_RESTARTS + 1})" in log


def test_a_running_installer_is_waited_for_before_the_fresh_start(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    answers = [True, True, True, False]
    monkeypatch.setattr(update, "installer_running", lambda: answers.pop(0))
    monkeypatch.setattr(startup.time, "sleep", lambda seconds: events.append(("sleep", seconds)))
    assert startup.main([]) == 0
    # First answer: is one running? Then two polls while it is, then it is gone.
    assert events == ["load", ("sleep", startup.POLL), ("sleep", startup.POLL), ("restart", 1)]


def test_each_fresh_start_counts_up(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setenv(startup._TRY_ENV, "3")
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - 20))
    assert startup.main([]) == 0
    assert events[-1] == ("restart", 4)
    # Nothing started from here (an installer, say) inherits the marks.
    assert startup._TRY_ENV not in os.environ and startup._SINCE_ENV not in os.environ


def test_the_time_of_the_first_start_is_carried_along(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    first = time.time() - 20
    carried = []
    monkeypatch.setattr(startup, "_restart", lambda n, since: carried.append((n, since)) or True)
    monkeypatch.setenv(startup._TRY_ENV, "2")
    monkeypatch.setenv(startup._SINCE_ENV, repr(first))
    assert startup.main([]) == 0
    assert carried == [(3, first)]


def test_after_the_last_fresh_start_it_says_so_plainly(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setenv(startup._TRY_ENV, str(startup.MAX_RESTARTS))
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - 20))
    assert startup.main([]) == 1
    assert kinds(events) == ["load", "tell"]
    text = events[-1][1]
    assert "could not start" in text
    assert "Traceback" not in text and "DLL" not in text and "numpy" not in text


def test_it_gives_up_when_the_whole_wait_has_taken_too_long(monkeypatch, events):
    """An installer that never finishes must not keep a windowless chain of
    starts waiting for half an hour."""
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setattr(update, "installer_running", lambda: True)
    monkeypatch.setenv(startup._TRY_ENV, "1")
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - startup.MAX_CHAIN - 5))
    assert startup.main([]) == 1
    assert kinds(events) == ["load", "tell"]


def test_waits_are_cut_to_the_time_that_is_left(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    waits = []
    monkeypatch.setattr(update, "installer_running", lambda: True)
    monkeypatch.setattr(startup, "wait_for_installer", lambda timeout: waits.append(timeout) or False)
    monkeypatch.setenv(startup._TRY_ENV, "1")
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - (startup.MAX_CHAIN - 30)))
    assert startup.main([startup.AFTER_INSTALL]) == 0
    assert len(waits) == 2 and all(0 < w <= 30.5 for w in waits)
    assert events[-1] == ("restart", 2)


def test_a_time_that_makes_no_sense_starts_the_count_again(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    carried = []
    monkeypatch.setattr(startup, "_restart", lambda n, since: carried.append((n, since)) or True)
    for nonsense in ("soon", "nan", "inf", repr(time.time() + 9999), repr(time.time() - 10 * startup.MAX_CHAIN)):
        carried.clear()
        monkeypatch.setenv(startup._TRY_ENV, "1")
        monkeypatch.setenv(startup._SINCE_ENV, nonsense)
        before = time.time()
        assert startup.main([]) == 0
        assert len(carried) == 1 and carried[0][0] == 2
        assert before <= carried[0][1] <= time.time(), nonsense  # counted from now, not from the nonsense


def test_a_first_start_never_trusts_a_time_it_was_handed(monkeypatch, events):
    """Without a count there was no earlier start: a leftover time is ignored."""
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    carried = []
    monkeypatch.setattr(startup, "_restart", lambda n, since: carried.append((n, since)) or True)
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - 100))
    before = time.time()
    assert startup.main([]) == 0
    assert carried[0][0] == 1 and carried[0][1] >= before


def test_each_new_try_waits_a_little_longer(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setattr(startup.time, "sleep", lambda seconds: events.append(("sleep", seconds)))
    for done, pause in ((0, 2.0), (1, 4.0), (4, 10.0)):
        events.clear()
        if done:
            monkeypatch.setenv(startup._TRY_ENV, str(done))
            monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - 1))
        assert startup.main([]) == 0
        assert events == ["load", ("sleep", pause), ("restart", done + 1)]


def test_when_even_the_message_cannot_be_shown_the_real_error_comes_out(monkeypatch, events):
    """Showing nothing at all would be the worst outcome."""
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setattr(startup, "_tell", lambda text: False)
    monkeypatch.setenv(startup._TRY_ENV, str(startup.MAX_RESTARTS))
    monkeypatch.setenv(startup._SINCE_ENV, repr(time.time() - 20))
    with pytest.raises(ImportError):
        startup.main([])


def test_a_fresh_start_that_cannot_be_made_says_so_too(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setattr(startup, "_restart", lambda n, since: False)
    assert startup.main([]) == 1
    assert kinds(events) == ["load", "tell"]


def test_a_nonsense_count_is_read_as_zero(monkeypatch, events):
    frozen(monkeypatch)
    failing_load(monkeypatch, events)
    monkeypatch.setenv(startup._TRY_ENV, "many")
    assert startup.main([]) == 0
    assert events[-1] == ("restart", 1)


def test_outside_the_packaged_app_the_real_error_is_shown(monkeypatch, events):
    monkeypatch.delattr(sys, "frozen", raising=False)
    failing_load(monkeypatch, events)
    with pytest.raises(ImportError):
        startup.main([])
    assert events == ["load"]


def test_an_error_inside_the_running_app_is_not_treated_as_a_failed_load(monkeypatch, events):
    frozen(monkeypatch)

    def run():
        raise Boom("the app itself failed")

    monkeypatch.setattr(startup, "_load_app", lambda: run)
    with pytest.raises(Boom):
        startup.main([])
    assert events == []


# ------------------------------------------------------------ the fresh start

def test_restart_starts_this_program_again_on_its_own(monkeypatch):
    calls = []

    class Spy:
        def __init__(self, args, **kw):
            calls.append((args, kw))

    monkeypatch.setattr(startup.subprocess, "Popen", Spy)
    monkeypatch.setattr(sys, "argv", ["UniversalConvert.exe", startup.AFTER_INSTALL])
    assert startup._restart(2, 1234.5) is True
    args, kw = calls[0]
    assert args == [sys.executable, startup.AFTER_INSTALL]
    assert kw["env"][startup._TRY_ENV] == "2"
    assert float(kw["env"][startup._SINCE_ENV]) == 1234.5
    assert kw["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert kw.get("close_fds") is True and kw.get("shell") is not True
    if os.name == "nt":
        assert kw["creationflags"] & 0x00000008  # DETACHED_PROCESS


def test_restart_reports_failure(monkeypatch):
    def boom(*a, **k):
        raise OSError("blocked")

    monkeypatch.setattr(startup.subprocess, "Popen", boom)
    assert startup._restart(1, time.time()) is False


@pytest.mark.skipif(os.name != "nt", reason="the message box is a Windows one")
def test_the_plain_message_really_reaches_the_message_box(monkeypatch):
    import ctypes

    shown = []
    monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *a: shown.append(a) or 1)
    assert startup._tell("words") is True
    assert shown == [(None, "words", APP_NAME, 0x10)]
    # Windows answers 0 when it could not show the box.
    monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *a: 0)
    assert startup._tell("words") is False


def test_a_message_box_that_cannot_be_shown_is_reported_not_raised(monkeypatch):
    import ctypes

    def boom(*a):
        raise OSError("no desktop")

    if os.name == "nt":
        monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", boom)
    assert startup._tell("words") is False


def test_a_new_try_starts_with_the_dotnet_setting_this_start_had(monkeypatch):
    """The window library changes PYTHONNET_RUNTIME when its first attempt to
    load .NET fails. A new try must not inherit that change."""
    calls = []

    class Spy:
        def __init__(self, args, **kw):
            calls.append(kw["env"])

    monkeypatch.setattr(startup.subprocess, "Popen", Spy)
    monkeypatch.setenv(startup._DOTNET_ENV, "coreclr")  # as the library leaves it after a failed load
    monkeypatch.setattr(startup, "_DOTNET_AT_START", None)
    assert startup._restart(1, time.time()) is True
    assert startup._DOTNET_ENV not in calls[-1]
    monkeypatch.setattr(startup, "_DOTNET_AT_START", "netfx")
    assert startup._restart(1, time.time()) is True
    assert calls[-1][startup._DOTNET_ENV] == "netfx"


# ------------------------------------------- what must stay true of the files

def run_python(code: str, **extra_env: str) -> str:
    env = dict(os.environ)
    env.pop("PYWEBVIEW_GUI", None)
    env.update(extra_env)
    env["PYTHONPATH"] = str(PROJECT / "src")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_start_up_loads_no_dll_and_nothing_of_the_app():
    """The whole point: the checks run before any file that can be locked is
    needed. Importing start-up may load only the standard library's pure and
    built-in modules: no extension module (.pyd), nothing installed from
    outside, and of this package only start-up and the updater."""
    out = run_python(
        "import sys\n"
        "before = set(sys.modules)\n"
        "import universalconvert.startup\n"
        "new = {n: m for n, m in sys.modules.items() if n not in before}\n"
        "files = {n: (getattr(m, '__file__', None) or '') for n, m in new.items()}\n"
        "print(sorted(n for n, f in files.items() if f.lower().endswith(('.pyd', '.dll', '.so'))))\n"
        "print(sorted(n for n, f in files.items() if 'site-packages' in f.replace(chr(92), '/')))\n"
        "print(sorted(n for n in new if n == 'universalconvert' or n.startswith('universalconvert.')))\n"
    )
    assert out.splitlines() == [
        "[]",
        "[]",
        "['universalconvert', 'universalconvert.startup', 'universalconvert.update']",
    ]


def test_the_packaged_entry_point_goes_through_start_up():
    text = (PROJECT / "packaging" / "launch_app.py").read_text(encoding="utf-8")
    imports = [line.strip() for line in text.splitlines() if line.strip().startswith(("import ", "from "))]
    assert imports == ["import os", "import sys", "from universalconvert.startup import main  # noqa: E402"]
    assert "shell" not in text  # the window is reached through start-up only


def test_load_app_loads_the_window_and_its_windows_part():
    """Run in a process of its own: loading the Windows part starts .NET, which
    this test run should not carry around. What is loaded here is loaded where
    a failure is handled; what is left for later is not."""
    code = (
        "import sys\n"
        "from universalconvert import startup\n"
        "main = startup._load_app()\n"
        "from universalconvert.app import shell\n"
        "print(main.func is shell.main, main.args, main.keywords)\n"
        "print('webview' in sys.modules)\n"
        "print('webview.platforms.winforms' in sys.modules, 'clr' in sys.modules)\n"
    )
    out = run_python(code)
    expected = "True True" if os.name == "nt" else "False False"
    # hand_over=False: start-up has already looked for a waiting update.
    assert out.splitlines() == ["True () {'hand_over': False}", "True", expected]
    # When a particular Windows part is asked for, choosing and loading it is left to the library.
    out = run_python(code, PYWEBVIEW_GUI="edgechromium")
    assert out.splitlines() == ["True () {'hand_over': False}", "True", "False False"]


def test_the_window_does_not_look_for_an_update_again_when_told_not_to(monkeypatch):
    from universalconvert.app import shell

    asked = []
    monkeypatch.setattr(shell, "_hand_over_to_pending_update", lambda: asked.append(1) or True)
    assert shell.main() == 0  # asked, and handed over
    assert asked == [1]
    monkeypatch.setitem(sys.modules, "webview", None)  # importing it now fails: nothing opens in a test
    with pytest.raises(ImportError):
        shell.main(hand_over=False)
    assert asked == [1]  # not asked again


# ------------------------------------- start-up and the updater on real files

def waiting_download(folder: Path, version: str) -> Path:
    """What a finished, verified download leaves in the updates folder."""
    import hashlib
    import json

    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / f"UniversalConvert-Setup-{version}.exe"
    exe.write_bytes(b"installer " * 1000)
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    (folder / "pending.json").write_text(
        json.dumps({"version": version, "file": exe.name, "sha256": digest}), encoding="utf-8")
    return exe


def age_lock(folder: Path, seconds: float) -> None:
    lock = folder / "installing.lock"
    when = time.time() - seconds
    os.utime(lock, (when, when))


@pytest.fixture
def real_updater(monkeypatch, events):
    """Start-up talking to the real updater on a private folder; only the
    installer process and the question "is an installer running" are stand-ins."""
    for name in ("pending", "install_in_progress"):
        monkeypatch.setattr(update, name, REAL_UPDATE[name])
    started = []

    class Spy:
        def __init__(self, args, **kw):
            started.append(args[0])

    monkeypatch.setattr(update.subprocess, "Popen", Spy)
    return started


def test_first_start_after_an_update_from_an_older_version(monkeypatch, events, quiet, real_updater):
    """What 0.3.2 leaves behind when it hands over to this version's installer,
    met by the copy that installer opens while it is still closing."""
    import json

    from universalconvert import __version__

    exe = waiting_download(quiet, __version__)
    (quiet / "attempts.json").write_text(json.dumps({"file": exe.name, "count": 1}), encoding="utf-8")
    (quiet / "installing.lock").write_text("")
    answers = [True, True, False]
    monkeypatch.setattr(update, "installer_running", lambda: answers.pop(0) if answers else False)
    # The installer's own file cannot be removed while it is still closing.
    monkeypatch.setattr(update, "_remove", lambda p: None if p == exe else REAL_UPDATE["_remove"](p))

    assert startup.main([startup.AFTER_INSTALL]) == 0
    assert events == ["load", "run"] and real_updater == []
    assert not (quiet / "installing.lock").exists() and not (quiet / "attempts.json").exists()
    assert exe.exists() and (quiet / "pending.json").exists()  # tidied on a later start

    monkeypatch.setattr(update, "_remove", REAL_UPDATE["_remove"])
    events.clear()
    assert startup.main([]) == 0
    assert events == ["load", "run"] and real_updater == []
    assert not exe.exists() and not (quiet / "pending.json").exists()


def test_a_second_copy_during_that_install_exits_and_says_why_in_the_log(monkeypatch, events, quiet, real_updater):
    waiting_download(quiet, "99.0.0")
    (quiet / "installing.lock").write_text("")
    monkeypatch.setattr(update, "installer_running", lambda: True)
    assert startup.main([]) == 0
    assert events == [] and real_updater == []
    assert "not opening" in (quiet / "update.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("state", ["stuck lock", "lock in the future", "installer never ends", "ours, never ends"])
def test_no_state_keeps_the_app_closed_for_ever(monkeypatch, events, quiet, real_updater, state):
    """A newer download is waiting and something is wrong around it. Whatever
    it is, starting the app again and again (with time passing) must end with
    the app open, after at most MAX_ATTEMPTS installer starts."""
    waiting_download(quiet, "99.0.0")
    running = False
    if state == "stuck lock":  # an old lock that cannot be removed (read-only, or held by another program)
        (quiet / "installing.lock").write_text("")
        age_lock(quiet, 3600)
        lock = quiet / "installing.lock"
        monkeypatch.setattr(update, "_remove", lambda p: None if p == lock else REAL_UPDATE["_remove"](p))
    elif state == "lock in the future":  # the PC's clock was set back
        (quiet / "installing.lock").write_text("")
        age_lock(quiet, -3600)
    elif state == "installer never ends":  # somebody else's installer, stuck
        running = True
    elif state == "ours, never ends":  # the installer this app started, stuck
        (quiet / "installing.lock").write_text("")
        running = True
    monkeypatch.setattr(update, "installer_running", lambda: running)

    opened_at = None
    for start in range(1, 7):
        events.clear()
        assert startup.main([]) == 0
        if events == ["load", "run"]:
            opened_at = start
            break
        # Time passes before the person tries again: more than either window.
        # (With the clock still an hour behind, a new lock is in the future too.)
        if (quiet / "installing.lock").exists():
            age_lock(quiet, -3600 if state == "lock in the future" else update.INSTALL_WINDOW + 60)
    assert opened_at is not None, f"{state}: six starts and the app never opened"
    assert len(real_updater) <= update.MAX_ATTEMPTS
    if state in ("stuck lock", "installer never ends"):
        assert opened_at == 1 and real_updater == []  # nothing to wait for: it opens at once


def test_a_new_try_really_starts_with_the_right_arguments_and_marks(monkeypatch, tmp_path):
    """The real thing, with Python standing in for the packaged program."""
    import json

    report = tmp_path / "child.json"
    script = tmp_path / "child.py"
    script.write_text(
        "import json, os, sys\n"
        "keep = ('UNIVERSALCONVERT_START_TRY', 'UNIVERSALCONVERT_START_SINCE',\n"
        "        'PYINSTALLER_RESET_ENVIRONMENT', 'PYTHONNET_RUNTIME')\n"
        "out = {'argv': sys.argv[1:], 'env': {k: os.environ[k] for k in keep if k in os.environ}}\n"
        "tmp = sys.argv[1] + '.part'\n"
        "open(tmp, 'w', encoding='utf-8').write(json.dumps(out))\n"
        "os.replace(tmp, sys.argv[1])\n",
        encoding="utf-8")
    # As the window library leaves things after a failed load of .NET:
    monkeypatch.setenv(startup._DOTNET_ENV, "coreclr")
    monkeypatch.setattr(startup, "_DOTNET_AT_START", None)
    # The new process is ``python child.py <report> --after-install``.
    monkeypatch.setattr(sys, "argv", ["UniversalConvert.exe", str(script), str(report), startup.AFTER_INSTALL])
    assert startup._restart(3, 1234.5) is True
    for _ in range(300):  # up to 30 s: a cold interpreter on a busy PC can be slow to start
        if report.exists():
            break
        REAL_SLEEP(0.1)
    seen = json.loads(report.read_text(encoding="utf-8"))
    assert seen["argv"] == [str(report), startup.AFTER_INSTALL]
    assert seen["env"] == {
        "UNIVERSALCONVERT_START_TRY": "3",
        "UNIVERSALCONVERT_START_SINCE": "1234.5",
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
    }


def test_installer_script_matches_what_start_up_expects():
    text = (PROJECT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    settings = dict(line.split("=", 1) for line in text.splitlines() if re.match(r"^[A-Za-z0-9]+=", line))
    assert settings["SetupMutex"] == update.SETUP_MUTEX
    assert settings["RestartApplications"] == "no"
    opens = [line for line in text.splitlines() if line.startswith("Filename:") and "UniversalConvert.exe" in line]
    assert len(opens) == 2
    for line in opens:
        assert f'Parameters: "{startup.AFTER_INSTALL}"' in line
        assert "nowait" in line  # the app waits for the installer; the installer must not wait for the app


def test_the_installer_is_told_not_to_restart_applications():
    assert "/NORESTARTAPPLICATIONS" in update.INSTALLER_ARGS
    assert "/RESTARTAPPLICATIONS" not in update.INSTALLER_ARGS
