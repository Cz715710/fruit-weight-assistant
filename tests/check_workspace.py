"""Run browser tests on loopback with a disposable database. Never use personal orders."""

import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def check(*command):
    subprocess.run(command, cwd=ROOT, check=True, timeout=120)


def main():
    check(sys.executable, "design-system/export_tokens.py", "--check")
    check("node", "--test", *(str(p) for p in sorted((ROOT / "tests").glob("*.test.mjs"))))
    with TemporaryDirectory(prefix="fruit-workspace-") as directory:
        command = [sys.executable, "-B", "server.py", "--port", "0", "--data-dir", directory]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("FRUIT_", "DEEPSEEK_"))}
        env["PYTHONUTF8"] = "1"
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as service:
            try:
                line = service.stdout.readline()
                match = re.match(r"http://127\.0\.0\.1:\d+\b", line)
                if not match:
                    raise RuntimeError("本地工作台未启动")
                origin = match.group(0)
                check(sys.executable, "competition/codearts_check.py", "--compact", origin)
                check("node", "tests/workspace.browser.cjs", origin)
            finally:
                if service.poll() is None:
                    service.terminate()
                    service.wait(timeout=10)


if __name__ == "__main__":
    main()
