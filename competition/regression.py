"""Re-run project tests with optional isolated database and Redis endpoints."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("FRUIT_DATABASE_", "FRUIT_REDIS_", "FRUIT_CACHE_",
                                "FRUIT_SCENE_CLOUD_", "DEEPSEEK_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    node = shutil.which("node")
    suites = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("*.test.mjs"))
    if not node or not suites:
        sys.exit("Node.js and the web test suite are required.")
    for name in ("FRUIT_TEST_DATABASE_URL", "FRUIT_TEST_REDIS_URL"):
        print(name, "enabled" if env.get(name) else "not configured", flush=True)
    codes = []
    for command in ([sys.executable, "-m", "pytest", "-q", "tests", "-rs", "--tb=short"],
                    [node, "--test", *suites]):
        codes.append(subprocess.run(command, cwd=ROOT, env=env, check=False).returncode)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
