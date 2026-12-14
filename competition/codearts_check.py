# -*- coding: utf-8 -*-
"""菜市场估重助手 · 发布检查（只读 / read-only）

对一个已启动的“菜市场估重助手”服务做一次只读发布体检，仅使用 Python 标准库：

  1. GET /api/health  —— 校验真实服务与数据库可用状态（要求 HTTP 200 且 {"ok": true}）
  2. GET /order.html  —— 校验整单主页面可加载（要求 HTTP 200 且返回 HTML）
  3. GET 主要交互资源  —— 解析页面引用的同源脚本 / 样式（含 JS 模块静态 import 的一层浅跟踪），
                        对其逐个要求 HTTP 200

安全边界（只读）：
  * 只发送 GET 请求，不写入、不上传、不创建任何资源；
  * 不读取本地订单、图片、环境变量、密钥或账号配置；
  * 只访问传入的基础地址；页面里出现的跨域引用一律跳过并记录，不做外部联网查询。

命令行：
    python competition/codearts_check.py [BASE_URL] [--timeout 秒] [--compact]

    BASE_URL 默认为本机 http://127.0.0.1:8765

输出：
    stdout 输出一段机器可读的 JSON，逐项给出 url / status / ok / detail。

退出码：
    0  全部检查通过
    1  存在检查失败（连接失败、超时、非 200、health 异常、资源缺失等）
    2  参数或配置错误（例如基础地址非法、超时值非法）
"""

import argparse
import http.client
import json
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser

DEFAULT_BASE = "http://127.0.0.1:8765"
DEFAULT_TIMEOUT = 5.0
MAX_BODY = 2 * 1024 * 1024          # 单个响应最多读取的字节数，避免读入超大文件
MAX_SCAN = 512 * 1024               # 解析 JS import 时最多扫描的字节数
MAX_RESOURCES = 80                  # 最多检查的交互资源数量上限
MAX_IMPORT_DEPTH = 4                # JS 静态 import 的跟踪深度上限
USER_AGENT = "CodeArts-PublishCheck/1 (read-only)"

# 匹配 `import ... from "x"`、`import "x"`、`export ... from "x"` 与动态 `import("x")`。
_STATIC_IMPORT = re.compile(
    r"""(?:\bimport|\bexport)\s+(?:[^;'"]*?\bfrom\s+)?['"]([^'"]+)['"]""", re.S
)
_DYNAMIC_IMPORT = re.compile(r"""\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)""", re.S)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """禁用自动重定向：发布检查需要如实看到实际状态码，而不是跟随到别处。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _error_kind(reason):
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "timeout"
    return "connection"


def _fetch(url, timeout):
    """发送只读 GET，返回含 status/content_type/body/error 的字典，从不抛出。"""
    request = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": USER_AGENT, "Accept": "*/*", "Cache-Control": "no-store"},
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            body = response.read(MAX_BODY)
            return {
                "status": response.getcode(),
                "content_type": response.headers.get("Content-Type") or "",
                "body": body,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(MAX_BODY)
        except Exception:  # noqa: BLE001 - 读取错误响应体不应影响检查
            body = b""
        content_type = exc.headers.get("Content-Type") if exc.headers else ""
        status = exc.code
        exc.close()
        return {"status": status, "content_type": content_type or "", "body": body, "error": None}
    except urllib.error.URLError as exc:
        return {"status": None, "content_type": "", "body": b"", "error": _error_kind(exc.reason)}
    except (socket.timeout, TimeoutError):
        return {"status": None, "content_type": "", "body": b"", "error": "timeout"}
    except (OSError, http.client.HTTPException):
        return {"status": None, "content_type": "", "body": b"", "error": "network"}


def _decode(body):
    if isinstance(body, bytes):
        return body.decode("utf-8", "replace")
    return body or ""


def _origin(url):
    parts = urllib.parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    return (parts.scheme.lower(), (parts.hostname or "").lower(), port)


def _same_origin(base_url, target_url):
    try:
        return _origin(base_url) == _origin(target_url)
    except ValueError:
        return False


def _canonical(url):
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")
    )


def _last_segment(url):
    path = urllib.parse.urlsplit(url).path
    return path.rsplit("/", 1)[-1] or path


def _is_js(url):
    return urllib.parse.urlsplit(url).path.lower().endswith((".js", ".mjs"))


def _extract_imports(text):
    text = text[:MAX_SCAN]
    found = []
    for pattern in (_STATIC_IMPORT, _DYNAMIC_IMPORT):
        found.extend(match.group(1) for match in pattern.finditer(text))
    return found


class _AssetParser(HTMLParser):
    """从 HTML 中抽取主要的交互资源：带 src 的脚本与样式类 link。"""

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.assets = []  # (原始 url, 来源说明)

    def handle_starttag(self, tag, attrs):
        values = {key.lower(): (value or "") for key, value in attrs}
        if tag == "script" and values.get("src"):
            self.assets.append((values["src"].strip(), "order.html"))
        elif tag == "link" and values.get("href"):
            rel = values.get("rel", "").lower().split()
            as_type = values.get("as", "").lower()
            if "stylesheet" in rel:
                self.assets.append((values["href"].strip(), "order.html"))
            elif "modulepreload" in rel:
                self.assets.append((values["href"].strip(), "order.html"))
            elif "preload" in rel and as_type in ("script", "style"):
                self.assets.append((values["href"].strip(), "order.html"))


def _normalize_base(value):
    value = (value or "").strip()
    if not value:
        raise ValueError("基础地址不能为空")
    if "://" not in value:
        value = "http://" + value
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("基础地址必须以 http:// 或 https:// 开头")
    if not parts.netloc or not parts.hostname:
        raise ValueError("基础地址缺少主机名")
    path = parts.path.rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme.lower(), parts.netloc, path, "", ""))


def _join(base, relative):
    return urllib.parse.urljoin(base.rstrip("/") + "/", relative)


def _network_detail(kind, timeout):
    if kind == "timeout":
        return "请求超时（超过 {:.1f} 秒）：请确认服务已启动，或增大 --timeout".format(timeout)
    if kind == "network":
        return "连接中途中断，请重试或检查网络设置"
    return "无法连接基础地址：请先运行 `python server.py` 并确认地址与端口正确"


def _health_check(url, info, timeout):
    status = info["status"]
    ok = False
    if info["error"]:
        detail = _network_detail(info["error"], timeout)
    elif status != 200:
        detail = "返回 HTTP {}，期望 200".format(status)
    else:
        try:
            payload = json.loads(_decode(info["body"]) or "")
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            detail = "响应不是 JSON 对象"
        elif payload.get("ok") is not True:
            detail = "服务已响应但状态异常：{}".format(
                json.dumps(payload, ensure_ascii=False)[:200]
            )
        else:
            ok = True
            detail = "服务与数据库可用（ok=true）"
    return {
        "name": "api_health",
        "kind": "api_health",
        "url": url,
        "method": "GET",
        "status": status,
        "ok": ok,
        "detail": detail,
    }


def _page_check(url, info, timeout):
    status = info["status"]
    body = _decode(info["body"])
    content_type = (info["content_type"] or "").lower()
    ok = False
    if info["error"]:
        detail = _network_detail(info["error"], timeout)
    elif status != 200:
        detail = "返回 HTTP {}，期望 200".format(status)
    else:
        head = body[:4096].lower()
        looks_html = (
            "text/html" in content_type
            or "<html" in head
            or "<!doctype" in head
            or "<script" in head
            or "<body" in head
        )
        if not looks_html:
            detail = "返回 200 但内容不像 HTML 页面（Content-Type={}）".format(
                content_type or "未知"
            )
        else:
            ok = True
            detail = "页面可加载（Content-Type={}）".format(content_type or "未知")
    return (
        {
            "name": "order_page",
            "kind": "page",
            "url": url,
            "method": "GET",
            "status": status,
            "ok": ok,
            "detail": detail,
        },
        body,
    )


def _resource_check(url, source, info, timeout):
    status = info["status"]
    ok = status == 200
    if info["error"]:
        detail = _network_detail(info["error"], timeout)
    elif status is None:
        detail = "未获得 HTTP 状态"
    elif status != 200:
        detail = "返回 HTTP {}，期望 200".format(status)
    else:
        detail = "HTTP 200（{}）".format(info["content_type"] or "未知类型")
    return {
        "name": "asset:" + urllib.parse.urlsplit(url).path,
        "kind": "resource",
        "source": source,
        "url": url,
        "method": "GET",
        "status": status,
        "content_type": info["content_type"],
        "ok": ok,
        "detail": detail,
    }


def _collect_resources(base, page_url, html_text, timeout, skipped):
    """解析页面引用与 JS 静态 import，逐项 GET 校验 200。"""
    parser = _AssetParser()
    try:
        parser.feed(html_text)
    except Exception:  # noqa: BLE001 - 容错：畸形 HTML 不应中断检查
        pass

    queue = []
    seen = set()

    def enqueue(raw, source, depth, relative_to):
        try:
            absolute = urllib.parse.urljoin(relative_to, raw)
        except ValueError:
            return
        scheme = urllib.parse.urlsplit(absolute).scheme.lower()
        if scheme not in ("http", "https"):
            skipped.append({"url": raw, "reason": "non_http"})
            return
        if not _same_origin(base, absolute):
            skipped.append({"url": absolute, "reason": "external"})
            return
        key = _canonical(absolute)
        if key in seen:
            return
        seen.add(key)
        queue.append((absolute, source, depth))

    for raw, source in parser.assets:
        enqueue(raw, source, 0, page_url)

    checks = []
    index = 0
    while index < len(queue) and len(checks) < MAX_RESOURCES:
        url, source, depth = queue[index]
        index += 1
        info = _fetch(url, timeout)
        checks.append(_resource_check(url, source, info, timeout))
        if info["status"] == 200 and _is_js(url) and depth < MAX_IMPORT_DEPTH:
            for raw in _extract_imports(_decode(info["body"])):
                enqueue(raw, "import:" + _last_segment(url), depth + 1, url)
    return checks


def _emit(result, compact):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    if compact:
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(result, ensure_ascii=False, indent=2)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _fail_config(message):
    _emit(
        {
            "tool": "codearts_check",
            "mode": "read-only",
            "ok": False,
            "error": "invalid_argument",
            "detail": message,
            "exit_code": 2,
        },
        False,
    )
    return 2


def _failure_hint(checks):
    for check in checks:
        if check["kind"] == "api_health" and not check["ok"] and check["status"] is None:
            return (
                "无法连接服务：请先在项目目录运行 `python server.py` 后重试；"
                "也可用 --timeout 调整等待时间。"
            )
    if any(not check["ok"] for check in checks):
        return "存在未通过的检查项，请查看 checks 中各项 detail 字段。"
    return ""


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="菜市场估重助手发布检查（只读）：校验 /api/health、/order.html 与主要交互资源。"
    )
    parser.add_argument(
        "base_url",
        nargs="?",
        default=DEFAULT_BASE,
        help="服务基础地址，默认 " + DEFAULT_BASE,
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="单次请求超时秒数，默认 {:.1f}".format(DEFAULT_TIMEOUT),
    )
    parser.add_argument("--compact", action="store_true", help="输出紧凑单行 JSON")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        return _fail_config("--timeout 必须大于 0")
    try:
        base = _normalize_base(args.base_url)
    except ValueError as exc:
        return _fail_config(str(exc))

    health_url = _join(base, "api/health")
    page_url = _join(base, "order.html")

    checks = []
    skipped = []

    # 1) 真实服务状态
    checks.append(_health_check(health_url, _fetch(health_url, args.timeout), args.timeout))

    # 2) 整单主页面可加载
    page_check, html_text = _page_check(page_url, _fetch(page_url, args.timeout), args.timeout)
    checks.append(page_check)

    # 3) 主要交互资源 HTTP 200
    if page_check["ok"]:
        checks.extend(_collect_resources(base, page_url, html_text, args.timeout, skipped))
    else:
        skipped.append({"url": "order.html", "reason": "page_unavailable"})

    passed = sum(1 for check in checks if check["ok"])
    total = len(checks)
    all_ok = total > 0 and passed == total

    result = {
        "tool": "codearts_check",
        "mode": "read-only",
        "base_url": base,
        "timeout_seconds": args.timeout,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": all_ok,
        "exit_code": 0 if all_ok else 1,
        "summary": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "resources_checked": sum(1 for check in checks if check["kind"] == "resource"),
            "resources_skipped": len(skipped),
        },
        "checks": checks,
        "skipped": skipped,
    }
    if not all_ok:
        result["hint"] = _failure_hint(checks)

    _emit(result, args.compact)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())