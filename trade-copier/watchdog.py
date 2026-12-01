"""Keeps the copier running: starts app.py if nothing answers on its port, else does nothing. Run at sign-in and every
5 minutes by the 'Trade Copier watchdog' scheduled task (and by the Startup shortcut), so a restart, crash or Windows
update never leaves it off for long. Safe to run any number of times: it never starts a second copier."""
import socket, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
PORT = 8765  # app.PORT (not imported: app.py starts heavy work on import)


def running():
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=3):
            return True
    except OSError:
        return False


if __name__ == "__main__" and not running():
    # pythonw runs this, so the copier also gets no console window; detached so it outlives this script
    subprocess.Popen([sys.executable, "-u", "app.py"], cwd=HERE, creationflags=0x00000008 | 0x00000200)
