"""Per-developer loopback launch. No cloud requests unless explicitly enabled."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="启动独立的水果估重开发服务")
    parser.add_argument("--port", type=int, default=0, help="默认自动分配空闲端口")
    parser.add_argument("--cloud", action="store_true", help="允许读取已配置的开发环境云端密钥")
    parser.add_argument("--models", type=Path, help="指向包含 rtdetr、sam2 等子目录的共享模型目录")
    args = parser.parse_args()
    if args.port and (not 1024 <= args.port <= 65535 or args.port == 8765):
        parser.error("请使用 1024 到 65535 的非正式服务端口，或省略 --port 自动分配。")
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    os.chdir(root)
    if not args.cloud:
        for name in list(os.environ):
            if name.startswith(("DEEPSEEK_", "FRUIT_SCENE_CLOUD_", "FRUIT_MASS_CLOUD_", "FRUIT_TAOBAO_", "FRUIT_EBAY_")):
                os.environ.pop(name)
    if args.models:
        model_root = args.models.expanduser().resolve(strict=True)
        for key, folder in (("FRUIT_RTDETR_DIR", "rtdetr"), ("FRUIT_SAM2_DIR", "sam2"),
                            ("FRUIT_YOLOS_DIR", "fruit-yolos")):
            if (model_root / folder).is_dir():
                os.environ[key] = str(model_root / folder)
    os.environ.setdefault("FRUIT_VISION_DEVICE", "cpu")
    os.environ.setdefault("FRUIT_VISION_TORCH_THREADS", "2")
    # Each checkout uses its own ignored database. Never accept a shared data path.
    data = root / "local-data" / "team"
    if not data.resolve().is_relative_to(root):
        parser.error("请检查数据目录，不能指向项目外部。")
    import server
    import sys
    sys.argv = ["server.py", "--host", "127.0.0.1", "--port", str(args.port), "--data-dir", str(data)]
    server.main()


if __name__ == "__main__":
    main()
