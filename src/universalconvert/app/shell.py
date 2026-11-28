"""The desktop window: a pywebview window around the local server.

Kept thin on purpose. Everything that can be tested lives in ``server``; this
file only opens the window and hands the server three native abilities: the
file and folder dialogs, and the full paths of files dropped from Explorer.
"""

from __future__ import annotations

import json

from .. import APP_NAME, raster_io
from .server import AppServer


def _file_filters() -> tuple[str, ...]:
    exts = [e for group in raster_io.READ_EXTENSIONS.values() for e in group] + [".dxf"]
    patterns = ";".join(f"*{e}" for e in exts)
    return (f"Files UniversalConvert can open ({patterns})", "All files (*.*)")


def _hand_over_to_pending_update() -> bool:
    """True when a downloaded update was started and this process should exit
    at once so the installer can replace the app's files. Never raises."""
    try:
        from .. import __version__, update

        path = update.pending(__version__)
        return path is not None and bool(update.install_pending(path))
    except Exception:
        return False


def _start_update_check() -> None:
    """Look for a newer version in the background. Never raises."""
    try:
        from .. import __version__, update

        update.start_background_check(__version__)
    except Exception:
        pass


def main(hand_over: bool = True) -> int:
    """Open the window. ``hand_over=False`` when the caller (the packaged app's
    start-up) has already looked for a waiting update."""
    if hand_over and _hand_over_to_pending_update():
        return 0

    import webview
    from webview.dom import DOMEventHandler

    app = AppServer()
    window = webview.create_window(
        APP_NAME, app.url, width=1100, height=760, min_size=(900, 600), text_select=True,
    )
    _start_update_check()

    def pick_files() -> list[str]:
        chosen = window.create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=True, file_types=_file_filters(),
        )
        return list(chosen or [])

    def pick_folder() -> list[str]:
        chosen = window.create_file_dialog(webview.FileDialog.FOLDER)
        return list(chosen or [])

    app.set_native(pick_files, pick_folder)

    def on_drop(event: dict) -> None:
        # pywebview adds the full path to each dropped file on Windows (WebView2).
        files = (event.get("dataTransfer") or {}).get("files") or []
        paths = [f["pywebviewFullPath"] for f in files if f.get("pywebviewFullPath")]
        if paths:
            window.evaluate_js(f"window.uc && window.uc.addPaths({json.dumps(paths)})")

    registered = {"done": False}

    def on_loaded() -> None:
        if registered["done"]:
            return
        registered["done"] = True
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)

    window.events.loaded += on_loaded
    app.start()
    try:
        webview.start()
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
