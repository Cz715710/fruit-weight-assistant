"""Start the loopback service and open the browser on its actual port."""
import argparse
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="启动本地水果估重助手，按 Ctrl+C 停止")
    parser.add_argument("--model", type=Path, help="用真实开发果冻结的 JSON 模型")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "local-data")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, help="指定本机端口，默认优先使用 8765")
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("端口应在 0 到 65535 之间")
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 8765 if args.port is None else args.port))
        except OSError:
            if args.port is not None:
                parser.error("指定端口不可用，请换一个端口再试")
            probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = Path(__file__).resolve().parent
    command = [sys.executable, str(root / "server.py"), "--host", "127.0.0.1",
               "--port", str(port), "--data-dir", str(args.data_dir.resolve())]
    if args.model:
        command.extend(["--model", str(args.model.resolve())])
    proc = subprocess.Popen(command, cwd=str(root))
    address = "http://127.0.0.1:{}".format(port)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for _ in range(50):
            if proc.poll() is not None:
                return proc.returncode or 1
            try:
                with opener.open(address + "/api/health", timeout=.5) as res:
                    if res.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(.10)
        else:
            print("服务未就绪，请查看上方启动日志。", file=sys.stderr)
            return 1
        print("水果拍照估重 " + address + "   按 Ctrl+C 结束", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        return proc.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    sys.exit(main())
