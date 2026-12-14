"""Check the review service without creating or modifying orders."""

import argparse
import getpass
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPBasicAuthHandler, HTTPPasswordMgrWithDefaultRealm, build_opener


STATIC_ASSETS = {
    "/": "text/html",
    "/order.html": "text/html",
    "/order.js": "application/javascript",
    "/fruit-mesh.js": "application/javascript",
    "/design-tokens.css": "text/css",
    "/order-workspace.css": "text/css",
    "/ui/api.js": "application/javascript",
    "/ui/domain.js": "application/javascript",
    "/ui/views.js": "application/javascript",
    "/ui/photo.js": "application/javascript",
    "/ui/fruit-picker.js": "application/javascript",
    "/ui/line-picker.js": "application/javascript",
    "/ui/practice.js": "application/javascript",
    "/ui/settings.js": "application/javascript",
    "/ui/icons.js": "application/javascript",
    "/ui/voice.js": "application/javascript",
    "/ui/base.css": "text/css",
    "/ui/home.css": "text/css",
    "/media/citrus.webp": "image/webp",
    "/media/mark.svg": "image/svg+xml",
}


def verify_frontend(opener, origin):
    pages = {}
    for path, mime in STATIC_ASSETS.items():
        with opener.open(origin + path, timeout=10) as response:
            body = response.read()
            if response.headers.get_content_type() != mime or not body:
                raise ValueError(f"静态资源为空或响应类型错误：{path}，预期 {mime}")
            if "no-store" not in response.headers.get("Cache-Control", "").lower():
                raise ValueError(f"静态资源缺少禁止缓存策略：{path}")
            if mime == "text/html":
                pages[path] = body
    if pages["/"] != pages["/order.html"]:
        raise ValueError("首页与拍照估重入口内容不一致")


def verify(origin, reviewer, require_mass_pair):
    opener = build_opener()
    if reviewer:
        for path in ("/", "/order.html", "/api/orders", "/ui/api.js", "/media/citrus.webp"):
            try:
                with opener.open(origin + path, timeout=10):
                    raise ValueError(f"{path} 未要求评审认证")
            except HTTPError as error:
                with error:
                    if error.code != 401:
                        raise ValueError(f"{path} 未认证时返回 {error.code}，预期为 401") from error
        passwords = HTTPPasswordMgrWithDefaultRealm()
        passwords.add_password(None, origin, reviewer, getpass.getpass("评审密码："))
        opener = build_opener(HTTPBasicAuthHandler(passwords))

    with opener.open(origin + "/api/health", timeout=10) as response:
        if json.load(response).get("ok") is not True:
            raise ValueError("健康接口未返回 ok=true")

    with opener.open(origin + "/api/config", timeout=25) as response:
        config = json.load(response)
        vision = config["vision"]
        if config.get("order_api") is not True or vision.get("models_ready") is not True:
            raise ValueError(f"订单接口或视觉权重未就绪：{vision.get('mode')}")
        if require_mass_pair and config.get("mass_pair", {}).get("available") is not True:
            raise ValueError("扩展双模型路由未就绪，请检查模型包路径和运行依赖")

    verify_frontend(opener, origin)

    print(f"HTTP 检查通过。模型 {config['version']}，校准状态 {config['calibrated']}，视觉配置 {vision['mode']}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="站点源地址，默认本机回环")
    parser.add_argument("--reviewer", help="测试 HTTPS 评审账号；密码由终端交互读取")
    parser.add_argument("--require-mass-pair", action="store_true", help="同时检查可选的研究双模型路由")
    args = parser.parse_args()
    origin = args.base_url.rstrip("/")
    url = urlsplit(origin)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.path or url.query or url.fragment:
        parser.error("--base-url 须为 HTTP(S) 源地址")
    if args.reviewer and url.scheme != "https":
        parser.error("评审认证检查须通过 HTTPS")
    try:
        verify(origin, args.reviewer, args.require_mass_pair)
    except (OSError, URLError, ValueError, KeyError) as error:
        parser.exit(1, f"评审服务未通过检查：{error}\n")


if __name__ == "__main__":
    main()
