"""Native OS folder / file dialogs, opened by the server on its own desktop.

Useful when the server runs on the user's machine (the usual case). Each
dialog runs as a separate process, so the server's threads are never blocked
by GUI toolkits that insist on the main thread (Tk on macOS). Without a
desktop (Docker, SSH) `available()` is False and the UI falls back to its web
browser.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# argv: start (dir; for "save" the suggested file path), title, mode
# ("folder" | "json" | "save"), and for "save" the file extension (".xml")
_TK_SCRIPT = """
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
start, title, mode = sys.argv[1:4]
ext = sys.argv[4] if len(sys.argv) > 4 else ".csv"
if mode == "folder":
    path = filedialog.askdirectory(initialdir=start, title=title)
elif mode == "save":
    import os
    path = filedialog.asksaveasfilename(
        initialdir=os.path.dirname(start), initialfile=os.path.basename(start),
        title=title, defaultextension=ext,
        filetypes=[(ext[1:].upper() + " file", "*" + ext), ("All files", "*")])
else:
    path = filedialog.askopenfilename(
        initialdir=start, title=title,
        filetypes=[("Collimation project", "*.json"), ("All files", "*")])
print(path or "")
"""


def _has_tk() -> bool:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    return True


def _command(start: Path, title: str, mode: str, ext: str = ".csv") -> list[str] | None:
    """Dialog command for this platform and mode, or None if none is usable.

    `ext`: the extension of the file to save (the dialog's filter and default).
    """
    tk = [sys.executable, "-c", _TK_SCRIPT, str(start), title, mode, ext]
    kind = f"{ext[1:].upper()} file"
    if sys.platform == "darwin":
        # Quotes would end the AppleScript string literals.
        safe_title, safe_start = title.replace('"', "'"), str(start).replace('"', "")
        if mode == "save":
            where, name = Path(safe_start).parent, Path(safe_start).name
            script = (
                f'POSIX path of (choose file name with prompt "{safe_title}" '
                f'default name "{name}" default location POSIX file "{where}")'
            )
            return ["osascript", "-e", script]
        what = "folder" if mode == "folder" else 'file of type {"public.json"}'
        script = (
            f'POSIX path of (choose {what} with prompt "{safe_title}" '
            f'default location POSIX file "{safe_start}")'
        )
        return ["osascript", "-e", script]
    if sys.platform == "win32":
        return tk if _has_tk() else None
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    if mode == "folder":
        kdialog = ["kdialog", "--getexistingdirectory", str(start)]
        zenity = ["zenity", "--file-selection", "--directory", f"--filename={start}/"]
    elif mode == "save":
        kdialog = ["kdialog", "--getsavefilename", str(start), f"*{ext}|{kind}"]
        zenity = [
            "zenity",
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            f"--filename={start}",
            f"--file-filter={kind} | *{ext}",
        ]
    else:
        kdialog = [
            "kdialog",
            "--getopenfilename",
            str(start),
            "*.json|Collimation project",
        ]
        zenity = [
            "zenity",
            "--file-selection",
            f"--filename={start}/",
            "--file-filter=Collimation project | *.json",
        ]
    kdialog += ["--title", title]
    zenity += [f"--title={title}"]
    kde = "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
    for cmd in (kdialog, zenity) if kde else (zenity, kdialog):
        if shutil.which(cmd[0]):
            return cmd
    return tk if _has_tk() else None


def available() -> bool:
    """Whether native dialogs can be shown on this machine."""
    return _command(Path.home(), "", "folder") is not None


def _run(start: Path | str | None, title: str, mode: str) -> Path | None:
    start = Path(start).expanduser() if start else Path.home()
    if start.is_file():
        start = start.parent
    if not start.is_dir():
        start = Path.home()
    cmd = _command(start, title, mode)
    if cmd is None:
        raise RuntimeError("no native dialog available (no desktop?)")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    path = result.stdout.strip()
    if result.returncode != 0 or not path:
        return None  # cancelled
    return Path(path).resolve()


def pick_folder(
    start: Path | str | None = None, title: str = "Select folder"
) -> Path | None:
    """Show a folder dialog and wait; returns the folder, or None if cancelled.

    Raises:
        RuntimeError: No dialog is available on this machine.
    """
    return _run(start, title, "folder")


def pick_project(
    start: Path | str | None = None, title: str = "Open collimation project"
) -> Path | None:
    """Show a `.json` file dialog and wait; returns the file, or None.

    Raises:
        RuntimeError: No dialog is available on this machine.
    """
    return _run(start, title, "json")


def pick_save(
    start_dir: Path | str | None,
    default_name: str,
    title: str = "Export as",
) -> Path | None:
    """Show a "Save as" dialog and wait; returns the chosen file, or None.

    The dialog offers the extension of `default_name` (`.csv` without one), and
    it is appended when the chosen name has none. Overwriting is confirmed by
    the dialog itself.

    Raises:
        RuntimeError: No dialog is available on this machine.
    """
    folder = Path(start_dir).expanduser() if start_dir else Path.home()
    if not folder.is_dir():
        folder = Path.home()
    ext = Path(default_name).suffix or ".csv"
    cmd = _command(folder / default_name, title, "save", ext)
    if cmd is None:
        raise RuntimeError("no native dialog available (no desktop?)")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    path = result.stdout.strip()
    if result.returncode != 0 or not path:
        return None  # cancelled
    chosen = Path(path)
    return chosen if chosen.suffix else chosen.with_suffix(ext)
