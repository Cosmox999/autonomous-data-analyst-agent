"""Sandboxed execution of LLM-generated Python: subprocess + timeout + stripped env."""
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from src.config import DB_PATH, SANDBOX_TIMEOUT

HARNESS = textwrap.dedent('''\
    # --- fixed harness (not written by the LLM) ---
    import sqlite3
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")                 # headless: render without a display
    import matplotlib.pyplot as plt
    DB_PATH = r"{db_path}"
    CHART_PATH = r"{chart_path}"          # save figures HERE (path chosen by harness)
    conn = sqlite3.connect(f"file:{{DB_PATH}}?mode=ro", uri=True)   # READ-ONLY
    # --- LLM-generated code below ---
''')


def run_in_sandbox(agent_code: str, chart_path: str = "",
                   timeout: int = SANDBOX_TIMEOUT) -> dict:
    """Execute LLM-generated code in an isolated subprocess. Never raises.

    Returns {ok, stdout, stderr, elapsed}.
    """
    full_code = HARNESS.format(db_path=DB_PATH,
                               chart_path=chart_path or "unused.png") + agent_code
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "attempt.py"
        script.write_text(full_code, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),   # NO api keys inherited
            "MPLCONFIGDIR": tmp,                  # writable matplotlib config dir
            "HOME": tmp,
        }
        if os.environ.get("SYSTEMROOT"):          # Windows portability
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        try:
            t0 = time.time()
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp, env=env,
            )
            return {"ok": proc.returncode == 0,
                    "stdout": proc.stdout.strip(),
                    "stderr": proc.stderr.strip(),
                    "elapsed": round(time.time() - t0, 2)}
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "",
                    "stderr": f"TimeoutError: execution exceeded {timeout}s and was killed.",
                    "elapsed": float(timeout)}
