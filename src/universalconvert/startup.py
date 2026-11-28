"""The first moments of the desktop app, before its heavy parts are loaded.

Only the standard library is used here, and importing this module loads no DLL,
on purpose: this code must run even while the app's own files are being
replaced by an installer or are briefly held by another program. (The packaged
program's own loader has by then loaded Python itself and a handful of
standard-library files; nothing here can guard those.) In order, it

1. exits at once when an installer that a copy of this app started is still
   running (that installer reopens the app when it has finished);
2. when the installer itself opened the app (``--after-install``), waits for
   the installer to finish;
3. hands over to a downloaded update, if one is waiting;
4. loads the app. If its files cannot be loaded yet, it waits, starts itself
   again a few times, and only then says so in plain words.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import time

from . import APP_NAME, __version__, update

#: The installer passes this when it opens the app (packaging/installer.iss).
AFTER_INSTALL = "--after-install"

SETUP_EXIT_WAIT = 60  # seconds to wait for the installer that opened the app to finish
INSTALL_WAIT = 5 * 60  # seconds to wait for a running installer after a failed load
RETRY_PAUSE = 2.0  # seconds before the first new try when no installer is running; 4, 6, 8, 10 after that
MAX_RESTARTS = 5  # times the app starts itself again before giving up (about half a minute in all)
MAX_CHAIN = 6 * 60  # seconds from the first start to giving up, whatever is being waited for
POLL = 0.25

_TRY_ENV = "UNIVERSALCONVERT_START_TRY"
_SINCE_ENV = "UNIVERSALCONVERT_START_SINCE"

# The window library sets this variable itself when its first attempt to load
# .NET fails. A new try must start as this process did, not with that change.
_DOTNET_ENV = "PYTHONNET_RUNTIME"
_DOTNET_AT_START = os.environ.get(_DOTNET_ENV)


def _chain() -> tuple[int, float]:
    """How many times this start has already been repeated, and when the first
    of those starts happened. Both marks are removed from the environment so
    that nothing started from here (an installer, say) inherits them."""
    raw_count = os.environ.pop(_TRY_ENV, "")
    raw_since = os.environ.pop(_SINCE_ENV, "")
    now = time.time()
    try:
        count = max(0, int(raw_count))
    except ValueError:
        count = 0
    try:
        since = float(raw_since)
    except ValueError:
        since = now
    # A first start, or a time that makes no sense (the clock was changed): start counting now.
    if count == 0 or not (now - 2 * MAX_CHAIN <= since <= now):
        since = now
    return count, since


def hand_over() -> bool:
    """True when a downloaded update was started (or is already being installed)
    and this process should exit at once. Never raises."""
    try:
        path = update.pending(__version__)
        return path is not None and bool(update.install_pending(path))
    except Exception:
        return False


def wait_for_installer(timeout: float) -> bool:
    """Wait until no installer is running. True when none is, False when the
    time ran out first. Never raises."""
    try:
        deadline = time.monotonic() + timeout
        while update.installer_running():
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL)
        return True
    except Exception:
        return True


def _load_app():
    """Import the window and everything it needs; return its ``main``.

    The window library and its Windows part (which loads .NET) are imported
    here too. They would be loaded a moment later anyway, when the window
    starts; here a file that cannot be loaded yet is handled. The Windows part
    is left to the library when PYWEBVIEW_GUI asks it for a particular one,
    because it reads that choice only when it loads the part itself.

    The update check is switched off in the returned ``main``: start-up has
    made it already, and making it twice would read a waiting installer twice."""
    from .app.shell import main

    import webview  # noqa: F401

    if os.name == "nt" and "PYWEBVIEW_GUI" not in os.environ:
        import webview.platforms.winforms  # noqa: F401

    return functools.partial(main, hand_over=False)


def _restart(next_try: int, since: float) -> bool:
    """Start this program again as a process of its own. True when it started."""
    try:
        env = dict(os.environ)
        env[_TRY_ENV] = str(next_try)
        env[_SINCE_ENV] = repr(float(since))
        if _DOTNET_AT_START is None:
            env.pop(_DOTNET_ENV, None)
        else:
            env[_DOTNET_ENV] = _DOTNET_AT_START
        # Tells the packaged program's loader to treat the new process as a fresh start.
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        flags = 0
        if os.name == "nt":
            flags = (getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                     | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        subprocess.Popen(
            [sys.executable] + sys.argv[1:],
            env=env, creationflags=flags, close_fds=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _tell(text: str) -> bool:
    """Show a plain message box. True when it was shown. Never raises."""
    try:
        if os.name == "nt":
            import ctypes

            # OK button, error icon. Windows answers 0 when it could not show the box.
            return bool(ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, 0x00000010))
    except Exception:
        pass
    return False


def _describe(error: BaseException) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    return f"{type(error).__name__}: {last}"[:300]


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    after_install = AFTER_INSTALL in args
    restarts, since = _chain()

    def time_left() -> float:
        return MAX_CHAIN - (time.time() - since)

    if not after_install and update.install_in_progress():
        update._log("not opening: an update that the app started is being installed")
        return 0
    if after_install:
        # The installer is still closing: nothing is handed over or loaded before it has gone.
        wait_for_installer(max(0.0, min(SETUP_EXIT_WAIT, time_left())))
    if hand_over():
        return 0

    try:
        run = _load_app()
    except Exception as error:
        # Outside the packaged app there is nothing to wait for: show the real error.
        if not getattr(sys, "frozen", False):
            raise
        update._log(f"the app could not load its files ({_describe(error)})")
        if restarts < MAX_RESTARTS and time_left() > 0:
            if update.installer_running():
                wait_for_installer(min(INSTALL_WAIT, time_left()))
            else:
                # A little longer each time: 2, 4, 6, 8, 10 seconds.
                time.sleep(min(RETRY_PAUSE * (restarts + 1), max(0.0, time_left())))
            if _restart(restarts + 1, since):
                update._log(f"starting again (try {restarts + 2} of {MAX_RESTARTS + 1})")
                return 0
        if not _tell(f"{APP_NAME} could not start.\n\nInstall it again to repair it."):
            raise  # the message could not be shown either: better the raw error than nothing at all
        return 1
    return run()
