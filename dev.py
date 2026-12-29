"""Start the FastAPI backend and the Vite dev server with one command.

Run from the project root:

    python dev.py

Press Ctrl+C to stop both processes.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
SRC = ROOT / "src"


def _stop(processes, exit_code: int) -> int:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
    return exit_code


def main() -> int:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm is None:
        print("npm was not found. Install Node.js 20+ first.")
        return 1
    if not (FRONTEND / "node_modules").is_dir():
        print("Frontend dependencies are missing. Run: cd frontend && npm install")
        return 1

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")

    backend = subprocess.Popen(
        [sys.executable, str(SRC / "api.py")], cwd=str(ROOT), env=env
    )
    if os.name == "nt":
        frontend_cmd = [os.environ.get("COMSPEC", "cmd.exe"), "/c", npm, "run", "dev"]
    else:
        frontend_cmd = [npm, "run", "dev"]
    frontend = subprocess.Popen(frontend_cmd, cwd=str(FRONTEND), env=env)

    print("Backend:  http://127.0.0.1:8000")
    print("Frontend: http://127.0.0.1:5173")
    print("Press Ctrl+C to stop both.")

    try:
        while True:
            for name, process in (("backend", backend), ("frontend", frontend)):
                code = process.poll()
                if code is not None:
                    print(f"The {name} process stopped with exit code {code}.")
                    return _stop([backend, frontend], code)
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nStopping backend and frontend...")
        return _stop([backend, frontend], 0)


if __name__ == "__main__":
    sys.exit(main())
