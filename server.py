"""Local fruit-weighing demo. Run python server.py --help for startup options."""

import argparse
import base64
import binascii
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import struct
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from workspace_read import load_asset, order_summaries
import mass_router
import orders
import reference_assistant
import standard_sizes
import vision
from scene_router_cloud import vision_enabled as cloud_scene_vision_enabled
from model import decide, estimate, features, load_config, priority


WEB = Path(__file__).resolve().parent / "web"
MAX_IMAGE = 5 * 1024 * 1024
MAX_AUDIO = 4 * 1024 * 1024
MAX_DETAIL_IMAGE = 2 * 1024 * 1024
MAX_BODY = 4 * ((MAX_IMAGE + 2) // 3) + 2 * 1024 * 1024
TASK_ROUTE = re.compile(r"/api/tasks/([0-9a-f]{32})(?:/(observe|verify|stop))?")
IMAGE_ROUTE = re.compile(r"/api/tasks/([0-9a-f]{32})/images/([12])\.jpg")
ORDER_ROUTE = re.compile(r"/api/orders/([0-9a-f]{32})(?:/(capture|select-fruit|clues|specs|surface|reference|reference-assist|alignment|mass-route|close|documents|audio|verify|amend-verify|stop))?")
ORDER_IMAGE_ROUTE = re.compile(r"/api/orders/([0-9a-f]{32})/images/([123])\.jpg")
ORDER_DOCUMENT_ROUTE = re.compile(r"/api/orders/([0-9a-f]{32})/documents/([0-9a-f]{32})\.jpg")
ORDER_AUDIO_ROUTE = re.compile(r"/api/orders/([0-9a-f]{32})/audio/([0-9a-f]{32})\.wav")
RID = re.compile(r"[a-zA-Z0-9._:-]{1,128}")
MASS_ROUTE_SLOT = threading.BoundedSemaphore(1)
REFERENCE_ASSIST_SLOTS = threading.BoundedSemaphore(2)


class Problem(Exception):
    def __init__(self, status, message, data=None):
        super().__init__(message)
        self.status = status
        self.data = data or {}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def pack(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def expect(value, message, status=400):
    if not value:
        raise Problem(status, message)


def number(value, label, limit):
    expect(type(value) in (int, float) and 0 < value <= limit and math.isfinite(value),
           "{}必须是大于 0 且不超过 {} 的有限数值".format(label, limit))
    return float(value)


def jpeg_data(value):
    prefix = "data:image/jpeg;base64,"
    expect(isinstance(value, str) and value.startswith(prefix), "请上传 JPEG 照片")
    try:
        data = base64.b64decode(value[len(prefix):], validate=True)
    except (binascii.Error, ValueError):
        raise Problem(400, "照片 Base64 编码无效")
    expect(len(data) <= MAX_IMAGE, "每张照片最多 5 MiB", 413)
    expect(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"), "JPEG 文件头或文件尾无效")
    # Read the frame size through marker segments before the first scan.
    pos = 2
    while pos + 4 < len(data) and data[pos] == 0xff:
        pos += 1
        while pos < len(data) and data[pos] == 0xff:
            pos += 1
        if pos + 3 >= len(data):
            break
        marker = data[pos]
        pos += 1
        size = int.from_bytes(data[pos:pos + 2], "big")
        if size < 2 or pos + size > len(data) or marker == 0xda:
            break
        if marker in (0xc0, 0xc1, 0xc2) and size >= 8:
            height, width = struct.unpack_from(">HH", data, pos + 3)
            expect(0 < width <= 16000 and 0 < height <= 16000 and width * height <= 24000000,
                   "照片尺寸超出支持范围，请选择较小照片。")
            return data, width, height
        pos += size
    raise Problem(400, "无法识别 JPEG 图像尺寸，请重新选择或拍摄")


def measure(fields, image_w, image_h):
    expect(isinstance(fields, dict), "请完成参照线和果实两条尺寸线的标注")
    diagonal = math.hypot(image_w, image_h) + 1
    ref_mm = number(fields.get("reference_mm"), "参照长度（毫米）", 1000)
    ref_px = number(fields.get("reference_px"), "参照像素长度", diagonal)
    w = number(fields.get("width_px"), "第一条果实尺寸线", diagonal)
    h = number(fields.get("height_px"), "第二条果实尺寸线", diagonal)
    expect(min(ref_px, w, h) >= 2, "标注线太短，请重画")
    scale = ref_mm / (10.0 * ref_px)
    dims = [w * scale, h * scale]
    expect(max(dims) <= 100 and min(dims) >= 0.1, "换算尺寸超出 0.1–100 厘米，请检查参照和标线")
    return {"reference_mm": ref_mm, "reference_px": ref_px, "width_px": w, "height_px": h}, dims


def make_task(payload, config):
    mode = payload.get("mode")
    policy = payload.get("policy")
    object_id = payload.get("object_id")
    expect(mode in ("real", "practice"), "请选择真实采集或练习模式")
    expect(policy in ("rule", "candidate"), "请选择固定规则或候选策略")
    expect(isinstance(object_id, str) and 0 < len(object_id.strip()) <= 96
           and all(ord(ch) >= 32 for ch in object_id), "请填写 1–96 字的果实编号")
    now = stamp()
    return {
        "id": uuid.uuid4().hex, "object_id": object_id.strip(), "mode": mode, "policy": policy,
        "status": "open", "message": "请拍摄顶视图，并标注参照与果实尺寸。",
        "prediction_g": None, "truth_g": None, "error_g": None, "observations": [],
        "model_version": str(config["version"]), "calibrated": bool(config["calibrated"]),
        "max_followups": 1, "followups_requested": 0, "followups_used": 0,
        "created_at": now, "updated_at": now, "locked_at": None, "verified_at": None,
    }


def transition(task, status, message):
    task.update(status=status, message=message, updated_at=stamp())
    if status in ("need_side", "need_reference"):
        task["followups_requested"] = 1
    if status in ("locked", "verified"):
        task[status + "_at"] = task["updated_at"]


def observe(db, task, payload, config):
    state = task["status"]
    expect(state in ("open", "need_reference", "need_side"), "此任务已结束采集", 409)
    view = payload.get("view")
    expected_view = "side" if state == "need_side" else "top"
    expect(view == expected_view, "当前需要提交{}视图".format("侧" if expected_view == "side" else "顶"))
    for flag in ("supported", "same_object", "reference_ok"):
        expect(type(payload.get(flag)) is bool, "{} 必须明确为 true 或 false".format(flag))
    data, width, height = jpeg_data(payload.get("image_data"))
    valid = all(payload[key] for key in ("supported", "same_object", "reference_ok"))
    measurement, dims = measure(payload.get("measurement"), width, height) if valid else (None, None)
    index = len(task["observations"]) + 1
    expect(index <= 2, "已达到一次补拍上限", 409)
    task["followups_used"] = index - 1
    url = "/api/tasks/{}/images/{}.jpg".format(task["id"], index)
    task["observations"].append({
        "index": index, "view": view, "supported": payload["supported"],
        "same_object": payload["same_object"], "reference_ok": payload["reference_ok"],
        "image_url": url, "image_width": width, "image_height": height,
        "measurement": measurement, "dimensions_cm": dims, "created_at": stamp(),
    })
    db.execute("INSERT INTO images(task_id, seq, jpeg) VALUES (?,?,?)", (task["id"], index, data))
    if valid and index == 1:
        policy = task["policy"]
        cutoff = config["axis_threshold" if policy == "rule" else "gain_threshold"]
        axis, thickness_gap = features(dims, config["thickness_ratio"])
        task["observations"][-1]["decision"] = dict(
            score=priority(dims, config, policy), threshold=cutoff,
            axis_deviation=axis, thickness_gap_cm=thickness_gap, request_side=decide(dims, config, policy))
    if not payload["supported"]:
        transition(task, "stopped", "超出单个受支持果实的范围，已停止估重，请使用实秤。")
    elif not payload["same_object"]:
        transition(task, "stopped", "果实身份无法确认，已停止估重，请使用实秤。")
    elif not payload["reference_ok"]:
        if index == 1:
            transition(task, "need_reference", "缺少有效尺度，请补拍同一果实和同平面参照的顶视图。")
        else:
            transition(task, "stopped", "一次补拍后参照仍无效，已停止估重，请使用实秤。")
    elif index == 1 and decide(tuple(dims), config, task["policy"]):
        transition(task, "need_side", "请补拍同一果实带有效参照的侧视图，并标注横宽与高度。")
    else:
        top = dims if view == "top" else task["observations"][0]["dimensions_cm"]
        side = dims if view == "side" else None
        prediction = float(estimate(tuple(top), tuple(side) if side else None, config))
        expect(math.isfinite(prediction) and prediction > 0, "模型未产生有效估重", 422)
        task["prediction_g"] = round(prediction, 2)
        expect(task["prediction_g"] > 0, "预测过小，请检查标注尺寸", 422)
        transition(task, "locked", "预测已锁定。现在可以揭示并录入实秤读数。")


def mutate(db, action, task_id, payload, config):
    request_id = payload.get("request_id")
    if action != "create" or request_id is not None:
        expect(isinstance(request_id, str) and RID.fullmatch(request_id), "请提供有效的 request_id")
    scope = task_id or "create"
    digest = hashlib.sha256(json.dumps([action, payload], sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    db.execute("BEGIN IMMEDIATE")
    if request_id is not None:
        replay = db.execute("SELECT digest, result FROM requests WHERE scope=? AND rid=?",
                            (scope, request_id)).fetchone()
        if replay:
            expect(replay[0] == digest, "该 request_id 已用于不同内容", 409)
            return json.loads(replay[1])
    if action == "create":
        task = make_task(payload, config)
        db.execute("INSERT INTO tasks(id, state, config) VALUES (?,?,?)",
                   (task["id"], pack(task), pack(config)))
    else:
        row = db.execute("SELECT state, config FROM tasks WHERE id=?", (task_id,)).fetchone()
        expect(row, "任务不存在", 404)
        task = json.loads(row[0])
        if action == "observe":
            observe(db, task, payload, json.loads(row[1]))
        elif action == "verify":
            expect(task["status"] == "locked", "请先完成并锁定预测，再录入实秤结果", 409)
            truth = number(payload.get("weight_g"), "实秤重量（克）", 100000)
            task.update(truth_g=truth, error_g=round(abs(task["prediction_g"] - truth), 2))
            transition(task, "verified", "已记录实秤重量及绝对误差。")
        elif action == "stop":
            expect(task["status"] in ("open", "need_reference", "need_side"),
                   "只有采集中的任务可以停止", 409)
            transition(task, "stopped", "已主动停止采集，请使用实秤。")
        db.execute("UPDATE tasks SET state=? WHERE id=?", (pack(task), task_id))
    if request_id is not None:
        db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
                   (scope, request_id, digest, pack(task)))
    return task


def selected_reference_photo(db, order, payload):
    pending = orders._pending_reference(order)
    option = next((item for item in pending.get("reference_options", [])
                   if item["id"] == payload.get("reference_id")), None)
    expect(option is not None and pending.get("capture_token")
           and payload.get("capture_token") == pending["capture_token"], "请从当前照片选择参照物。", 409)
    saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=?",
                       (order["id"], order_photo_index(pending["stage"]))).fetchone()
    return pending, option, saved[0] if saved else None


def extract_order_reference_clues(db, order_id, payload):
    from reference_multiphoto import collect
    from reference_visual_search import search as search_gallery

    request_id = payload.get("request_id")
    expect(isinstance(request_id, str) and RID.fullmatch(request_id), "请提供有效的 request_id")
    db.execute("BEGIN")
    row = db.execute("SELECT state FROM orders WHERE id=?", (order_id,)).fetchone()
    expect(row is not None, "订单不存在", 404)
    order = json.loads(row[0])
    expect(order.get("reference_policy") != "deepseek", "当前测量由 DeepSeek 识别参照信息。", 422)
    pending, option, image = selected_reference_photo(db, order, payload)
    expect(orders.whole_reference(option), "请先选择完整参照物。若只拍到局部，请重新拍摄。", 422)
    expect(image is not None, "找不到当前参照照片，请重新拍摄。", 404)
    db.commit()
    polygon = option["polygon"]
    clues = collect(image, polygon)
    gallery = search_gallery(image, polygon)
    if clues["status"] == "conflict":
        message = "提取到互相冲突的商品线索，请核对实物。"
    elif clues["status"] == "ok":
        message = "已从整件参照物提取商品线索，可核对后查询规格。"
    elif gallery["candidates"]:
        message = "找到外观相似的商品候选，请核对实物上的型号。"
    elif clues["photos"][0].get("text_lines"):
        message = "已从整件参照物读取文字。请核对其中是否有品牌或型号。"
    else:
        message = "已检查整件参照物。没有提取到可核对的品牌、型号或条码，可补拍铭牌或条码。"
    return {"status": clues["status"], "message": message, "photo_clues": clues, "visual_search": gallery,
            "reference_region": {"reference_id": option["id"], "capture_token": pending["capture_token"],
                                 "scope": "whole", "box": option["object_box"], "polygon": polygon}}


def query_order_specs(db, order, payload):
    import product_specs
    from reference_multiphoto import apply_to_query, collect
    from reference_visual_search import search as search_gallery

    pending, option, image = selected_reference_photo(db, order, payload)
    whole = orders.whole_reference(option)
    query = {key: payload[key] for key in ("query", "brand", "model", "sku", "barcode", "gtin",
                                           "item_id", "product_url", "layer", "edge", "provider")
             if key in payload}
    query["category"] = option.get("label", "")
    photos = payload.get("detail_images")
    legacy = photos is None
    if legacy:
        photos = [payload["detail_image"]] if payload.get("detail_image") else []
    expect(isinstance(photos, list) and len(photos) <= 3 and
           (legacy or not payload.get("detail_image")), "请一次提供最多三张参照物特写。")
    frames = [jpeg_data(photo) for photo in photos]
    if not legacy:
        expect(all(len(frame[0]) <= MAX_DETAIL_IMAGE for frame in frames), "每张特写最多 2 MiB。", 413)
    details = [frame[0] for frame in frames]
    target = image if whole else None
    polygon = option["polygon"] if whole else None
    gallery = search_gallery(target, polygon, details)
    clues = collect(target, polygon, details)
    identity = apply_to_query(query, clues)
    if identity["status"] == "conflict":
        result = {"status": "identity_conflict", "candidates": [], "provider": "manufacturer_catalog",
                  "message": "不同照片或填入的型号线索不一致。核对特写后重试，或者量图中亮线。"}
    else:
        result = product_specs.search(identity["query"])
    result["queried_at"] = stamp()
    if not whole:
        result["reference_warning"] = "当前未确认整件参照范围。只能实测图中标线的长度。"
        result["candidates"] = [dict(row, usable=False) for row in result.get("candidates", [])]
    documents = {}
    for detail_image, width, height in frames:
        digest = hashlib.sha256(detail_image).hexdigest()
        if digest in documents:
            continue
        document = {"document_id": digest[:32], "kind": "reference_detail", "created_at": stamp(),
                    "width": width, "height": height, "sha256": digest, "geometry_use": "identity_only"}
        db.execute("INSERT OR IGNORE INTO order_documents(order_id,id,jpeg,meta) VALUES (?,?,?,?)",
                   (order["id"], document["document_id"], detail_image, pack(document)))
        documents[digest] = document
    result.update(photo_clues=clues, identity_conflicts=identity.get("conflicts", []), visual_search=gallery,
                  detail_evidences=list(documents.values()))
    if documents:
        result["detail_evidence"] = next(iter(documents.values()))
    if "market_image_index" in payload:
        from market_image_search import search as search_market

        index = payload["market_image_index"]
        expect(payload.get("market_image_consent") is True and type(index) is int and 0 <= index < len(details),
               "请单独选择并明确授权发送一张参照物特写。")
        selected = details[index]
        expect(not image or (selected != image and not looks_like_same_photo(
            photo_frame_details(selected)[1], photo_frame_details(image)[1])),
            "整单原图保留在本地。请另拍独立商品特写。", 422)
        result["market_image_search"] = search_market(selected, consent=True, image_role="reference_detail")
    pending.setdefault("spec_queries", {})[option["id"]] = {
        "candidates": result.get("candidates", []), "status": result.get("status"),
        "checked_at": result.get("checked_at"), "queried_at": result["queried_at"],
        "provider": result.get("provider"),
        "photo_clues": clues, "detail_evidence": result.get("detail_evidence"),
        "detail_evidences": result["detail_evidences"],
    }
    db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order["id"]))
    return result


def order_photo_index(stage):
    return {"first": 1, "side": 2, "oblique": 3}.get(stage, 1) if isinstance(stage, str) else 1


def order_object_surface(db, order_id, payload):
    from object_surface import preview_in_worker

    image_index = payload.get("image_index", 1)
    fruit_id, reference_id = payload.get("instance_id"), payload.get("reference_id")
    expect(type(image_index) is int and image_index in (1, 2, 3), "请选择有效视图。")
    expect((isinstance(fruit_id, str) and reference_id is None) or
           (isinstance(reference_id, str) and fruit_id is None), "请选择一个已标出的果实或参照物。")
    row = db.execute("SELECT state FROM orders WHERE id=?", (order_id,)).fetchone()
    expect(row is not None, "订单不存在", 404)
    order = json.loads(row[0])
    observation = next((obs for obs in reversed(order["observations"])
                        if order_photo_index(obs["stage"]) == image_index), {})
    if reference_id is not None:
        expect(observation.get("capture_token") and observation["capture_token"] == payload.get("capture_token"),
               "参照物已换图，请使用当前候选。", 409)
        found = next((item for item in observation.get("reference_options", [])
                      if item["id"] == reference_id), {})
        polygon = found.get("polygon")
    else:
        instances = observation.get("detected_instances", [])
        if image_index == 1:
            instances += (order.get("draft") or {}).get("instances", [])
        found = next((item for item in instances if item.get("instance_id") == fruit_id and item.get("mask")), {})
        polygon = found.get("mask")
    expect(isinstance(polygon, list) and len(polygon) >= 3, "当前物体缺少可用的可见区域。", 422)
    image = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=?",
                       (order_id, image_index)).fetchone()
    expect(image is not None, "照片不存在", 404)
    result = preview_in_worker(image[0], polygon)
    result.update(image_index=image_index, object_id=fruit_id or reference_id,
                  object_label=found.get("label"), photo_sha256=hashlib.sha256(image[0]).hexdigest(),
                  measurement_scope=found.get("measurement_scope"))
    return result


def photo_frame_details(data):
    try:
        from PIL import Image
    except ImportError:
        return 1, None
    try:
        with Image.open(io.BytesIO(data)) as image:
            orientation = image.getexif().get(274, 1)
            thumbnail = image.resize((72, 72), Image.Resampling.LANCZOS).convert("RGB")
        return orientation, thumbnail.tobytes()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return 1, None


def looks_like_same_photo(signature, existing):
    if signature is None or existing is None:
        return False
    errors = [abs(left - right) for left, right in zip(signature, existing)]
    return sum(errors) <= 2 * len(errors) and sum(error > 8 for error in errors) <= .005 * len(errors)


def inspect_order_document(db, order, payload):
    from receipt_ocr import inspect_jpeg, rank_receipt_candidates

    kind = payload.get("kind")
    expect(kind in ("receipt", "scale"), "请选择小票或秤屏。")
    allowed = ("awaiting_choice", "locked") if kind == "receipt" else ("locked", "verified")
    expect(order["status"] in allowed, "当前阶段不能提交这类照片。", 409)
    data, width, height = jpeg_data(payload.get("image_data"))
    result = inspect_jpeg(data, kind)
    if kind == "receipt":
        result["candidates"] = rank_receipt_candidates(result.get("candidates", []), order.get("species"))
    doc_id = uuid.uuid4().hex
    result["document_id"] = doc_id
    meta = {"document_id": doc_id, "kind": kind, "created_at": stamp(), "status": result["status"],
            "width": width, "height": height, "sha256": hashlib.sha256(data).hexdigest(),
            "candidates": result.get("candidates", [])}
    db.execute("INSERT INTO order_documents(order_id,id,jpeg,meta) VALUES (?,?,?,?)",
               (order["id"], doc_id, data, pack(meta)))
    order.setdefault("documents", []).append({key: value for key, value in meta.items() if key != "candidates"})
    db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order["id"]))
    return result


def validate_document_candidate(db, order, action, payload):
    doc_id, candidate_id = payload.get("document_id"), payload.get("candidate_id")
    if doc_id is None and candidate_id is None:
        return None
    expect(isinstance(doc_id, str) and isinstance(candidate_id, str), "请重新选择票据或秤屏读数。")
    row = db.execute("SELECT meta FROM order_documents WHERE order_id=? AND id=?", (order["id"], doc_id)).fetchone()
    expect(row is not None, "未找到本单对应的照片。", 422)
    meta = json.loads(row[0])
    expected_kind = "receipt" if action == "close" else "scale"
    expected_value = payload.get("merchant_declared_g" if action == "close" else "gross_g")
    expect(meta["kind"] == expected_kind, "照片类型与所用读数不一致。", 422)
    item = next((entry for entry in meta["candidates"] if entry["id"] == candidate_id), None)
    if action == "close":
        valid = (item and item.get("kind") in ("explicit_net", "gross_minus_tare", "receipt_item")
                 and item.get("order_item_match") != "conflict"
                 and item.get("weight_g") == expected_value)
    else:
        valid = (item and ((item.get("kind") in ("gross_minus_tare", "explicit_gross")
                            and item.get("gross_g") == expected_value)
                           or (item.get("kind") in ("scale_reading", "labelled_weight")
                               and item.get("weight_g") == expected_value)))
    expect(valid,
           "已采用的候选与确认读数不一致，请重新选择或手动填写。", 422)
    return {"document_id": doc_id, "candidate": item}


def record_order_audio(db, order, payload):
    import wave

    expect(order["mode"] == "real" and order["status"] in ("awaiting_choice", "locked", "verified"),
           "请先拍照并获取真实订单的果实轮廓。", 409)
    instance_id = payload.get("instance_id")
    instances = (order.get("draft") or {}).get("instances", [])
    expect(isinstance(instance_id, str) and any(item["instance_id"] == instance_id for item in instances),
           "请先选择这笔订单中的一颗可见果实。", 422)
    value = payload.get("audio_data")
    prefix = "data:audio/wav;base64,"
    expect(isinstance(value, str) and value.startswith(prefix), "请提供 PCM WAV 文件。")
    expect(len(value) - len(prefix) <= 4 * ((MAX_AUDIO + 2) // 3), "单次录音最多 4 MiB。", 413)
    try:
        data = base64.b64decode(value[len(prefix):], validate=True)
    except (binascii.Error, ValueError):
        raise Problem(400, "录音 Base64 编码无效。")
    expect(len(data) <= MAX_AUDIO, "单次录音最多 4 MiB。", 413)
    expect(data[:4] == b"RIFF" and data[8:12] == b"WAVE", "录音文件头不是 WAV。")
    first_view = next((view for view in order.get("views", []) if view["image_index"] == 1), {})
    first_image_id = first_view.get("image_id")
    if not first_image_id:
        saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=1", (order["id"],)).fetchone()
        first_image_id = hashlib.sha256(saved[0]).hexdigest() if saved else None
    digest = hashlib.sha256(data).hexdigest()
    existing = next((item for item in order.get("audio_evidence", []) if item["sha256"] == digest), None)
    if existing:
        expect(existing["instance_id"] == instance_id and existing.get("image_id") == first_image_id,
               "这段录音已关联同单的其他果实或照片。", 409)
        return existing
    try:
        from density_training import wav_features
    except ImportError:
        status, features, quality = "unavailable", {}, {"reason": "服务未安装声学特征依赖。"}
    else:
        try:
            features, quality = wav_features(data)
            status = "accepted"
        except (ValueError, wave.Error, EOFError) as error:
            status, features, quality = "rejected", {}, {"reason": str(error) or "无法读取完整 WAV。"}
    record = {"record_id": uuid.uuid4().hex, "instance_id": instance_id, "status": status,
              "created_at": stamp(), "image_id": first_image_id, "sha256": digest,
              "quality": quality, "features": features, "protocol": "tap_once_quiet_then_decay_v1"}
    db.execute("INSERT INTO order_audio (order_id,id,wav) VALUES (?,?,?)",
               (order["id"], record["record_id"], data))
    order.setdefault("audio_evidence", []).append(record)
    db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order["id"]))
    return record


def refresh_order_view(order, observation, image_meta):
    index = order_photo_index(observation["stage"])
    views = order.setdefault("views", [])
    view = next((item for item in views if item["image_index"] == index), None)
    if view is None:
        view = {"image_index": index, "stage": observation["stage"]}
        views.append(view)
    if image_meta:
        view.update(image_meta)
    observation["photo_index"] = index
    view.update(quality=observation.get("quality"), state=order["status"],
                used=bool(observation.get("accepted") and observation["stage"] != "oblique"),
                reference=observation.get("selected_reference") or observation.get("reference"),
                reason=observation.get("message"))


def mass_route_inputs(db, order):
    expect(order.get("status") == "awaiting_choice", "请先确认参照尺寸，再运行双模型估重。", 409)
    try:
        scene = mass_router.scene_input(order)
    except orders.Rejected as error:
        raise Problem(error.status, str(error), error.data) from error
    expect(scene["reference_state"] == "confirmed", "双模型估重需要有效的参照标线和确认尺寸。", 422)
    saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=1", (order["id"],)).fetchone()
    expect(saved, "找不到这张首图，请重新采集。", 409)
    jpeg = saved[0]
    image_id = hashlib.sha256(jpeg).hexdigest()
    return scene, jpeg, image_id, mass_router.binding(scene, image_id)


def matches_mass_route(route, image_id, fingerprint):
    return (route.get("policy_version") == mass_router.POLICY_VERSION
            and route.get("reference_confirmed") is True and bool(route.get("token"))
            and route.get("image_id") == image_id and route.get("binding") == fingerprint)


def current_mass_route(db, order):
    route = order.get("mass_route") or {}
    if route.get("policy_version") != mass_router.POLICY_VERSION:
        return None
    # The user can keep the first result while reviewing a side photo.
    # Only validate the existing first-view binding here. Do not start a new run.
    if order.get("status") == "need_alignment" or orders._pending_reference(order).get("stage") == "side":
        order = dict(order, status="awaiting_choice")
    try:
        _, _, image_id, fingerprint = mass_route_inputs(db, order)
    except Problem:
        return None
    return route if matches_mass_route(route, image_id, fingerprint) else None


def current_order_response(db, order):
    if (order.get("status") not in ("locked", "verified") and order.get("mass_route")
            and current_mass_route(db, order) is None):
        order.pop("mass_route", None)
    return order


def replay_order_request(db, action, scope, request_id, digest):
    if request_id is None:
        return None
    replay = db.execute("SELECT digest, result FROM requests WHERE scope=? AND rid=?",
                        (scope, request_id)).fetchone()
    if not replay:
        return None
    expect(replay[0] == digest, "该 request_id 已用于不同内容", 409)
    stored = json.loads(replay[1])
    if ((action == "capture" and stored.get("capture_token"))
            or (action in ("select-fruit", "reference-assist", "reference") and stored.get("reference_policy") == "deepseek")):
        row = db.execute("SELECT state FROM orders WHERE id=?", (scope.removeprefix("order:"),)).fetchone()
        current = json.loads(row[0]) if row else {}
        if current.get("reference_policy") == "deepseek":
            if action == "reference":
                last = (stored.get("observations") or [{}])[-1]
                reference = last.get("selected_reference") or {}
                view = next((view for view in current.get("views", []) if view["stage"] == last.get("stage")), {})
                expect(orders.current_reference_input(reference)
                       and reference == view.get("reference"), "参照已更新，请使用当前测量。", 409)
            else:
                pending = orders._pending_reference(current)
                saved = stored if action == "capture" else orders._pending_reference(stored)
                expect(orders.current_reference_input(pending)
                       and saved.get("capture_token") == pending.get("capture_token")
                       and (action != "reference-assist" or
                            saved.get("reference_assist") == pending.get("reference_assist")),
                       "照片或参照已更新，请使用当前测量。", 409)
            if action != "capture":
                stored = current
    if action == "mass-route":
        row = db.execute("SELECT state FROM orders WHERE id=?", (scope.removeprefix("order:"),)).fetchone()
        order = json.loads(row[0]) if row else {}
        route = current_mass_route(db, order)
        previous = stored.get("mass_route") or {}
        expect(route and route.get("token") == previous.get("token") and route.get("binding") == previous.get("binding"),
               "双模型结果已失效，请根据当前照片和参照重新估重。", 409)
        stored = order
    status = 201 if action == "create" else 200
    if isinstance(stored, dict) and "_response_status" in stored:
        status = int(stored.pop("_response_status"))
    return stored, status


def resume_order_write(db, order_id, before, scope, request_id, digest, action="capture"):
    # Long detection runs without a write transaction. Recheck the snapshot before storing.
    db.execute("BEGIN IMMEDIATE")
    replay = replay_order_request(db, action, scope, request_id, digest)
    if replay is None:
        current = db.execute("SELECT state FROM orders WHERE id=?", (order_id,)).fetchone()
        expect(current is not None and current[0] == before,
               "识别期间该订单已更新。请查看最新订单状态再提交。", 409)
    return replay


GUIDED_MODES = ("guided", "guided-confirm", "guided-choice", "guided-plane", "guided-standard", "guided-coin")


def manual_coin_sizes():
    return [s for key in ("cny1", "cny5j", "cny1j") for s in standard_sizes.lookup(key)]


def confirm_drawn_coin(pending, previous, payload, request_id):
    """An explicit same-surface diameter selected by the user, without a model claim."""
    revision = previous.get("selection_revision") or previous.get("guidance", {}).get("id")
    expect(previous.get("guided") and revision and revision == payload.get("selection_revision"),
           "照片或标线已更新，请重新标线。", 409)
    allowed = {"mode", "capture_token", "selection_revision", "draw_new", "line", "same_plane",
               "standard_code", "request_id", "cloud_consent"}
    spec = next((s for s in manual_coin_sizes() if s["code"] == payload.get("standard_code")), None)
    expect(not set(payload) - allowed and spec and payload.get("draw_new") is True
           and payload.get("same_plane") is True, "请核对硬币规格，确认水果与硬币放在同一平面。", 422)
    # Preserve both endpoints. A manually stated diameter is not a verified outline.
    option, _ = reference_assistant._edited_option(pending, [], payload.get("line"))
    option.update(label=spec["label"], axis_label="手标硬币直径", shopper_drawn=True)
    turn = dict(id=request_id, message=spec["label"] + "，与水果同一平面",
                reply=f"已按手标直径 {spec['length_mm']:g} 毫米计算。", reference_id=option["id"])
    return dict(guided=True, reference_id=option["id"], label=spec["label"], source="manual_coin",
                selection_revision=request_id, placement="same_surface", measured_length_mm=spec["length_mm"],
                standard_code=spec["code"], guidance=turn, chat_turns=[turn]), option


def update_reference_assist(db, order, before, scope, request_id, digest, payload):
    pending = orders._pending_reference(order)
    expect(not pending.get("fruit_selection_required"), "请先选择本次要估重的水果。", 409)
    expect(order["mode"] == "real" and pending.get("stage") in ("first", "side", "oblique")
           and pending.get("analysis_source") == "auto_requested"
           and pending.get("capture_token") and payload.get("capture_token") == pending["capture_token"],
           "请从当前自动识别的照片核对参照物。", 409)
    options = pending.get("reference_options") or []
    mode = payload.get("mode")
    expect(order.get("reference_policy") != "deepseek" or mode in GUIDED_MODES,
           "当前测量由 DeepSeek 选择参照物。", 422)
    guided = mode in GUIDED_MODES
    if guided:
        expect(orders.current_reference_input(pending),
               "这张照片需重新识别后才能选择参照。", 409)
    stored_assist = pending.get("reference_assist") or {}
    previous = orders.current_reference_assist(pending) if guided else stored_assist
    if guided:
        options = reference_assistant.current_options(options, previous.get("reference_id"))
        if ("selection_revision" in payload or payload.get("find_another") is True
                or payload.get("draw_new") is True):
            expected = previous.get("selection_revision") or previous.get("guidance", {}).get("id")
            expect(expected and payload.get("selection_revision") == expected,
                   "参照已更新，请刷新后重新选择。", 409)
    expect(options or mode in ("chat", "guided") or
           (mode in ("guided-confirm", "guided-coin") and payload.get("draw_new") is True),
           "当前照片没有可用的参照候选。", 422)
    assist = dict(previous)
    recovered = None
    db.commit()
    expect(REFERENCE_ASSIST_SLOTS.acquire(blocking=False), "参照查询正在处理其他照片，请稍后重试。", 429)
    try:
        if mode == "inspect":
            use_cloud = payload.get("cloud_consent") is True and bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
            if not assist or (use_cloud and not assist.get("cloud_requested")):
                photo_index = order_photo_index(pending["stage"])
                saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=?",
                                   (order["id"], photo_index)).fetchone()
                expect(saved, "找不到当前参照照片。", 409)
                prior = assist
                assist = reference_assistant.inspect(saved[0], options, use_cloud)
                if prior.get("reference_id") == assist["reference_id"] and prior.get("approximate"):
                    assist["approximate"] = prior["approximate"]
        elif mode == "guided-coin":
            assist, recovered = confirm_drawn_coin(pending, previous, payload, request_id)
        elif mode == "guided-choice":
            assist = reference_assistant.accept_choice(options, previous, payload, request_id)
        elif mode == "guided-plane":
            assist = reference_assistant.accept_plane(options, previous, payload, request_id)
        elif mode == "guided-standard":
            assist = reference_assistant.accept_standard(options, previous, payload, request_id)
        elif mode in ("chat", "guided", "guided-confirm"):
            expect(payload.get("cloud_consent") is True, "发送问题前请确认联网。", 422)
            expect(bool(os.getenv("DEEPSEEK_API_KEY", "").strip()), "此设备暂未开启 DeepSeek 对话。", 503)
            photo_index = order_photo_index(pending["stage"])
            saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=?",
                               (order["id"], photo_index)).fetchone()
            expect(saved, "找不到当前参照照片。", 409)
            if mode == "guided-confirm":
                assist, recovered = reference_assistant.accept_geometry(saved[0], pending, options, previous, payload, request_id)
            else:
                assist, recovered = reference_assistant.chat(
                    saved[0], pending, options, previous, payload, request_id, guided=mode == "guided")
        else:
            option = next((entry for entry in options if entry["id"] == assist.get("reference_id")), None)
            expect(option is not None and payload.get("reference_id") == option["id"], "当前参照建议已失效。", 409)
            if mode == "lookup":
                expect(payload.get("cloud_consent") is True, "查网上规格需要允许查询该物品的型号。", 422)
                brand, model = reference_assistant.typed_identity(payload)
                assist.update(spec=reference_assistant.find_spec(option, brand, model),
                              brand_hint=brand, model_hint=model, lookup_attempted=True)
            else:
                raise Problem(422, "未知的参照辅助操作。")
    except orders.Rejected as error:
        raise Problem(error.status, str(error), error.data) from error
    finally:
        REFERENCE_ASSIST_SLOTS.release()
    replay = resume_order_write(db, order["id"], before, scope, request_id, digest, "reference-assist")
    if replay is not None:
        return replay
    if guided:
        expect(orders.current_reference_input(pending), "识别模型已更新，请重新识别照片。", 409)
        assist.update(reference_input_version=orders.REFERENCE_INPUT_VERSION, capture_token=pending["capture_token"])
        candidates = [*options, *assist.pop("_extra_options", [])]
        if recovered:
            candidates.append(recovered)
        if previous.get("scene_choices") and not assist.get("scene_choices"):
            assist["scene_choices"] = previous["scene_choices"]
        pending["reference_options"] = reference_assistant.current_options(candidates, assist.get("reference_id"))
    if assist != stored_assist or recovered:
        if stored_assist.get("approximate") != assist.get("approximate"):
            order.pop("mass_route", None)
        pending["reference_assist"] = assist
        if recovered and not guided:
            pending["reference_options"] = [*options[:11], recovered]
        order["updated_at"] = orders.next_updated_at(order)
        db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order["id"]))
    db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
               (scope, request_id, digest, pack(order)))
    return order, 200


def update_mass_route(db, order, before, scope, request_id, digest):
    scene, jpeg, image_id, fingerprint = mass_route_inputs(db, order)
    prior = order.get("mass_route") or {}
    if prior.get("status") != "estimated" or not matches_mass_route(prior, image_id, fingerprint):
        # Do not hold the SQLite write lock during network and CPU inference.
        db.commit()
        expect(MASS_ROUTE_SLOT.acquire(blocking=False), "模型正在处理另一单，请稍后重试。", 429)
        try:
            route = mass_router.run_pair(scene, jpeg)
        finally:
            MASS_ROUTE_SLOT.release()
        replay = resume_order_write(db, order["id"], before, scope, request_id, digest, "mass-route")
        if replay is not None:
            return replay
        _, _, current_image_id, current_binding = mass_route_inputs(db, order)
        expect(current_image_id == image_id and current_binding == fingerprint,
               "照片或估重模型配置已更新，请重新估重。", 409)
        route.update(token=uuid.uuid4().hex, binding=fingerprint, image_id=image_id, created_at=stamp())
        order["mass_route"] = route
        order["updated_at"] = orders.next_updated_at(order)
        db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order["id"]))
    db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
               (scope, request_id, digest, pack(order)))
    return order, 200


def mutate_order(db, action, order_id, payload, server):
    if action == "reference-assist":
        expect(payload.get("mode") in ("inspect", "lookup", "chat", *GUIDED_MODES),
               "请使用实测长度或核对后的商品规格完成参照确认。", 422)
    request_id = payload.get("request_id")
    if action != "create" or request_id is not None:
        expect(isinstance(request_id, str) and RID.fullmatch(request_id), "请提供有效的 request_id")
    scope = "order:" + order_id if order_id else "order-create"
    digest = hashlib.sha256(json.dumps([action, payload], sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    db.execute("BEGIN IMMEDIATE")
    replay = replay_order_request(db, action, scope, request_id, digest)
    if replay is not None:
        return replay
    if action == "create":
        try:
            order = orders.make_order(payload, {
                "references": server.order_catalog,
                "density": server.order_density,
                "templates": server.order_templates,
                "config": server.order_config,
                "assumptions": orders.ASSUMPTIONS,
                "vision": vision.status(),
            })
        except orders.Rejected as exc:
            raise Problem(exc.status, str(exc), exc.data)
        db.execute("INSERT INTO orders(id, state, config) VALUES (?,?,?)",
                   (order["id"], pack(order), pack(server.order_config)))
    else:
        row = db.execute("SELECT state, config FROM orders WHERE id=?", (order_id,)).fetchone()
        expect(row, "订单不存在", 404)
        order = json.loads(row[0])
        if action == "reference-assist":
            return update_reference_assist(db, order, row[0], scope, request_id, digest, payload)
        if action == "mass-route":
            expect(set(payload) == {"request_id"}, "双模型估重只接受 request_id，使用已保存的首图。", 422)
            return update_mass_route(db, order, row[0], scope, request_id, digest)
        if action == "close" and current_mass_route(db, order) is None:
            # Saving the first view must not silently switch a stale pair to geometry.
            lost_first_pair = ("expect_side_capture_token" in payload
                               and (order.get("mass_route") or {}).get("status") == "estimated")
            expect(payload.get("mass_route_token") is None and not lost_first_pair,
                   "双模型结果已失效，请根据当前照片和参照重新估重。", 409)
            order.pop("mass_route", None)
        if (action == "select-fruit" or action == "capture" and payload.get("stage") == "first"
                or action == "reference" and orders._pending_reference(order).get("stage") != "side"):
            order.pop("mass_route", None)
        if action in ("specs", "documents", "audio"):
            expect(action != "specs" or order.get("reference_policy") != "deepseek", "当前测量由 DeepSeek 查询参照规格。", 422)
            handlers = {"specs": query_order_specs, "documents": inspect_order_document, "audio": record_order_audio}
            result = handlers[action](db, order, payload)
            db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
                       (scope, request_id, digest, pack(result)))
            return result, 200
        if action == "capture":
            expect(order.get("reference_policy") != "deepseek" or (
                payload.get("analysis") == "auto" and payload.get("suggest_references") is True),
                "请自动识别当前照片，由 DeepSeek 选择参照。", 422)
            try:
                orders.check_catalog(order, server.order_catalog)
            except orders.Rejected as exc:
                raise Problem(exc.status, str(exc), exc.data)
            data, width, height = jpeg_data(payload.get("image_data"))
            stage = payload.get("stage")
            multi = payload.get("multi_view") is True
            image_index = order_photo_index(stage)
            image_id = hashlib.sha256(data).hexdigest()
            orientation, signature = photo_frame_details(data)
            expect(orientation == 1, "照片带旋转标记，请通过手机页面重新选取照片，或将 JPEG 转正后再提交。", 422)
            if multi and stage in ("side", "oblique"):
                other_images = db.execute("SELECT seq,jpeg FROM order_images WHERE order_id=?", (order_id,)).fetchall()
                expect(all(hashlib.sha256(item[1]).hexdigest() != image_id for item in other_images),
                       "这张照片已用过。请保持摆放，换一个拍摄方向。", 409)
                expect(not any(looks_like_same_photo(signature, photo_frame_details(item[1])[1])
                               for item in other_images),
                       "这张照片与已提交的视图几乎相同。请保持摆放，换一个拍摄方向。", 409)
            image_meta = {"image_id": image_id, "width": width, "height": height,
                          "orientation": orientation, "view": stage}
            def analyze(image, image_width, image_height, body):
                return vision.analyze(image, image_width, image_height, body,
                                      server.order_catalog, server.order_config)
            independent_inference = payload.get("analysis") == "auto"
            reference_vision_signature = vision.reference_runtime_signature() if independent_inference else None
            if independent_inference:
                db.commit()
            try:
                order, seq = orders.apply_action(order, "capture", payload, image=data,
                                                 width=width, height=height, analyze=analyze)
            except orders.Rejected as exc:
                if not exc.persist_state:
                    raise Problem(exc.status, str(exc), exc.data)
                if independent_inference:
                    replay = resume_order_write(db, order_id, row[0], scope, request_id, digest)
                    if replay is not None:
                        return replay
                seq = image_index
                db.execute("INSERT OR REPLACE INTO order_images(order_id, seq, jpeg) VALUES (?,?,?)",
                           (order_id, seq, data))
                order["status"] = exc.persist_state
                order["message"] = str(exc)
                if seq == 2:
                    order["followups_used"] = 1
                if isinstance(exc.data.get("missing_models"), list):
                    order["missing_models"] = exc.data["missing_models"]
                order["updated_at"] = orders.next_updated_at(order)
                detected = exc.data.get("detected_instances", [])
                observation = {
                    "seq": len(order["observations"]) + 1,
                    "stage": payload.get("stage"),
                    "analysis_source": "auto_requested",
                    "accepted": False,
                    "instance_count": len(detected),
                    "message": str(exc),
                    "image_width": width,
                    "image_height": height,
                    "created_at": stamp(),
                    "multi_view": multi,
                }
                for key in ("vision_status", "quality", "reference_candidates",
                            "reference_state", "metrics", "detected_instances",
                            "detected_species", "reference_options", "model_version", "routing",
                            "fruit_selection_required", "cloud_scene_vision"):
                    if key in exc.data and exc.data[key] is not None:
                        observation[key] = exc.data[key]
                if (exc.persist_state == "need_reference" and "reference_options" in observation
                        and detected and observation.get("model_version")):
                    expect(reference_vision_signature == vision.reference_runtime_signature(),
                           "识别模型已更新，请重新识别照片。", 409)
                    observation["capture_token"] = uuid.uuid4().hex
                    observation["reference_input_version"] = orders.REFERENCE_INPUT_VERSION
                    observation["reference_vision_signature"] = reference_vision_signature
                order["observations"].append(observation)
                refresh_order_view(order, observation, image_meta)
                current_order_response(db, order)
                db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order_id))
                data = dict(exc.data)
                if observation.get("capture_token"):
                    data["capture_token"] = observation["capture_token"]
                    data["reference_input_version"] = observation["reference_input_version"]
                    data["reference_vision_signature"] = observation["reference_vision_signature"]
                data.update(error=str(exc), order_state=exc.persist_state, order_id=order["id"])
                if request_id is not None:
                    db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
                               (scope, request_id, digest,
                                pack(dict(data, _response_status=exc.status))))
                return dict(data), exc.status
            if independent_inference:
                replay = resume_order_write(db, order_id, row[0], scope, request_id, digest)
                if replay is not None:
                    return replay
            db.execute("INSERT OR REPLACE INTO order_images(order_id, seq, jpeg) VALUES (?,?,?)",
                       (order_id, seq, data))
            refresh_order_view(order, order["observations"][-1], image_meta)
        elif action == "select-fruit":
            pending = orders._pending_reference(order)
            image = None
            if pending.get("cloud_scene_vision") is True:
                saved = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=1",
                                   (order_id,)).fetchone()
                expect(saved, "找不到当前照片，请重新拍摄。", 409)
                image = saved[0]
            # Scene advice may involve an inference request. Keep the write lock short.
            db.commit()
            try:
                order, _ = orders.apply_action(order, action, payload, image=image)
            except orders.Rejected as exc:
                raise Problem(exc.status, str(exc), exc.data)
            replay = resume_order_write(db, order_id, row[0], scope, request_id, digest, action)
            if replay is not None:
                return replay
            expect(orders.current_reference_input(pending), "识别模型已更新，请重新识别照片。", 409)
            refresh_order_view(order, order["observations"][-1], None)
        else:
            document = (validate_document_candidate(db, order, action, payload)
                        if action in ("close", "verify", "amend-verify") else None)
            try:
                order, _ = orders.apply_action(order, action, payload)
            except orders.Rejected as exc:
                raise Problem(exc.status, str(exc), exc.data)
            if action in ("reference", "alignment"):
                refresh_order_view(order, order["observations"][-1], None)
            if document:
                if action == "close":
                    order["merchant_evidence"] = document
                else:
                    order["verification_evidence"] = document
        if action in ("capture", "reference", "alignment"):
            current_order_response(db, order)
        db.execute("UPDATE orders SET state=? WHERE id=?", (pack(order), order_id))
    if request_id is not None:
        db.execute("INSERT INTO requests(scope,rid,digest,result) VALUES(?,?,?,?)",
                   (scope, request_id, digest, pack(order)))
    return order, (201 if action == "create" else 200)


def init_db(path):
    with closing(sqlite3.connect(str(path))) as db:
        db.executescript("""
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, state TEXT NOT NULL, config TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS images(task_id TEXT NOT NULL REFERENCES tasks(id),
            seq INTEGER NOT NULL, jpeg BLOB NOT NULL, PRIMARY KEY(task_id,seq));
          CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, state TEXT NOT NULL, config TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS order_images(order_id TEXT NOT NULL REFERENCES orders(id),
            seq INTEGER NOT NULL, jpeg BLOB NOT NULL, PRIMARY KEY(order_id,seq));
          CREATE TABLE IF NOT EXISTS order_documents(order_id TEXT NOT NULL REFERENCES orders(id),
            id TEXT NOT NULL, jpeg BLOB NOT NULL, meta TEXT NOT NULL, PRIMARY KEY(order_id,id));
          CREATE TABLE IF NOT EXISTS order_audio(order_id TEXT NOT NULL REFERENCES orders(id),
            id TEXT NOT NULL, wav BLOB NOT NULL, PRIMARY KEY(order_id,id));
          CREATE TABLE IF NOT EXISTS requests(scope TEXT NOT NULL, rid TEXT NOT NULL, digest TEXT NOT NULL,
            result TEXT NOT NULL, PRIMARY KEY(scope,rid));
        """)


def read_web_asset(path):
    try:
        return load_asset(WEB, path)
    except FileNotFoundError as exc:
        raise Problem(404, "资源不存在") from exc


class API(BaseHTTPRequestHandler):
    server_version = "FruitDemo/1"

    def reply(self, code, payload, mime="application/json; charset=utf-8"):
        data = pack(payload).encode("utf-8") if isinstance(payload, (dict, list)) else payload
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, writing):
        try:
            path = unquote(urlsplit(self.path).path)
            if not writing and path != "/api" and not path.startswith("/api/"):
                data, mime = read_web_asset(path)
                return self.reply(200, data, mime)
            with closing(sqlite3.connect(str(self.server.database), timeout=15)) as db, db:
                if writing:
                    self.handle_write(db, path)
                else:
                    self.handle_read(db, path)
        except Problem as exc:
            payload = dict(exc.data)
            payload["error"] = str(exc)
            self.reply(exc.status, payload)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, RecursionError):
            self.reply(400, {"error": "请求参数无效，请检查输入"})
        except sqlite3.OperationalError as exc:
            if (getattr(exc, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                self.reply(503, {"error": "本机存储暂忙，可重试原提交。", "retryable": True})
            else:
                self.log_error("存储请求失败，请检查数据目录和磁盘空间")
                self.reply(500, {"error": "服务处理失败，本次写入已回滚"})
        except Exception:
            self.log_error("服务处理失败，请检查数据目录、磁盘空间及模型配置")
            self.reply(500, {"error": "服务处理失败，本次写入已回滚"})

    def handle_write(self, db, path):
        host = self.headers.get("Host", "").lower()
        host_name = urlsplit("//" + host).hostname
        public_origin = getattr(self.server, "public_origin", None)
        if public_origin:
            expect(host == urlsplit(public_origin).netloc, "请求主机与评审域名不符", 403)
        elif self.server.server_address[0] == "127.0.0.1":
            expect(host_name in ("localhost", "127.0.0.1"), "主机名不匹配本地服务", 403)
        origin = self.headers.get("Origin")
        if origin is not None:
            expected = public_origin or "http://" + host
            expect(origin.lower() == expected, "请求来源与服务地址不符", 403)
        expect(self.headers.get("Sec-Fetch-Site") != "cross-site", "拒绝跨站写请求", 403)
        expect(self.headers.get_content_type() == "application/json", "请使用 application/json", 415)
        length = self.headers.get("Content-Length", "")
        expect(length.isascii() and length.isdecimal() and len(length) < 12, "请求缺少有效长度", 411)
        length = int(length)
        expect(length <= MAX_BODY, "请求超出照片大小限制", 413)
        task_match = TASK_ROUTE.fullmatch(path)
        order_match = ORDER_ROUTE.fullmatch(path)
        if path == "/api/tasks":
            kind, target_id, action = "task", None, "create"
        elif path == "/api/orders":
            kind, target_id, action = "order", None, "create"
        elif task_match and task_match[2]:
            kind, target_id, action = "task", task_match[1], task_match[2]
        elif order_match and order_match[2]:
            kind, target_id, action = "order", order_match[1], order_match[2]
        else:
            raise Problem(404, "接口不存在")
        raw = self.rfile.read(length)
        expect(len(raw) == length, "请求数据不完整")
        def bad_constant(_):
            raise Problem(400, "JSON 中不能包含非有限数值")
        payload = json.loads(raw.decode("utf-8"), parse_constant=bad_constant)
        expect(isinstance(payload, dict), "请求正文必须是 JSON 对象")
        if kind == "task":
            result = mutate(db, action, target_id, payload, self.server.config)
            code = 201 if action == "create" else 200
        elif action == "surface":
            result, code = order_object_surface(db, target_id, payload), 200
        elif action == "clues":
            result, code = extract_order_reference_clues(db, target_id, payload), 200
        else:
            result, code = mutate_order(db, action, target_id, payload, self.server)
        db.commit()  # Commit before any success response is sent.
        self.reply(code, result)

    def handle_read(self, db, path):
        if path == "/api/health":
            db.execute("SELECT 1 FROM tasks LIMIT 1")
            return self.reply(200, {"ok": True})
        if path == "/api/config":
            config = self.server.config
            current = {key: config.get(key) for key in ("version", "calibrated", "species", "source")}
            current.update({
                "order_api": True,
                "vision": vision.status(),
                "references": self.server.order_catalog.get("registrations", []),
                "catalog_version": self.server.order_catalog.get("catalog_version"),
                "density_catalog": orders.density_catalog_summary(self.server.order_density),
                "order_assumptions": orders.ASSUMPTIONS,
                "cloud_scene_vision": cloud_scene_vision_enabled(),
                "reference_assist_cloud": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
                "manual_coins": manual_coin_sizes(),
                "reference_input_version": orders.REFERENCE_INPUT_VERSION,
                "reference_vision_signature": vision.reference_runtime_signature(),
                "mass_pair": {"available": mass_router.available(), "policy_version": mass_router.POLICY_VERSION,
                              "categories": sorted(mass_router.METRIC_PAIR_CATEGORIES)},
            })
            return self.reply(200, current)
        if path == "/api/references":
            return self.reply(200, {
                "catalog_version": self.server.order_catalog.get("catalog_version"),
                "registrations": self.server.order_catalog.get("registrations", []),
                "note": self.server.order_catalog.get("note"),
            })
        if path == "/api/tasks":
            rows = db.execute("SELECT state FROM tasks ORDER BY rowid DESC")
            return self.reply(200, {"tasks": [json.loads(row[0]) for row in rows]})
        if path == "/api/orders/summary":
            return self.reply(200, {"orders": order_summaries(db)})
        if path == "/api/orders":
            rows = db.execute("SELECT state FROM orders ORDER BY rowid DESC")
            return self.reply(200, {"orders": [current_order_response(db, json.loads(row[0])) for row in rows]})
        match = TASK_ROUTE.fullmatch(path)
        if match and not match[2]:
            row = db.execute("SELECT state FROM tasks WHERE id=?", (match[1],)).fetchone()
            expect(row, "任务不存在", 404)
            return self.reply(200, json.loads(row[0]))
        order_match = ORDER_ROUTE.fullmatch(path)
        if order_match and not order_match[2]:
            row = db.execute("SELECT state FROM orders WHERE id=?", (order_match[1],)).fetchone()
            expect(row, "订单不存在", 404)
            return self.reply(200, current_order_response(db, json.loads(row[0])))
        image = IMAGE_ROUTE.fullmatch(path)
        if image:
            row = db.execute("SELECT jpeg FROM images WHERE task_id=? AND seq=?", image.groups()).fetchone()
            expect(row, "照片不存在", 404)
            return self.reply(200, row[0], "image/jpeg")
        order_image = ORDER_IMAGE_ROUTE.fullmatch(path)
        if order_image:
            row = db.execute("SELECT jpeg FROM order_images WHERE order_id=? AND seq=?",
                             order_image.groups()).fetchone()
            expect(row, "整单照片不存在", 404)
            return self.reply(200, row[0], "image/jpeg")
        document = ORDER_DOCUMENT_ROUTE.fullmatch(path)
        if document:
            row = db.execute("SELECT jpeg FROM order_documents WHERE order_id=? AND id=?", document.groups()).fetchone()
            expect(row, "票据或秤屏照片不存在", 404)
            return self.reply(200, row[0], "image/jpeg")
        audio = ORDER_AUDIO_ROUTE.fullmatch(path)
        if audio:
            row = db.execute("SELECT wav FROM order_audio WHERE order_id=? AND id=?", audio.groups()).fetchone()
            expect(row, "录音不存在", 404)
            return self.reply(200, row[0], "audio/wav")
        raise Problem(404, "接口不存在")


def main():
    parser = argparse.ArgumentParser(description="菜市场水果拍照估重服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--model", type=Path, help="独立开发集冻结的模型 JSON")
    parser.add_argument("--vision-python", type=Path, help="外部视觉适配器 Python 文件；缺失时自动识别返回 503")
    parser.add_argument("--references", type=Path, help="普通参照物登记目录 JSON")
    parser.add_argument("--densities", type=Path, help="整果密度库 JSON")
    parser.add_argument("--templates", type=Path, help="真实形状模板库 JSON")
    parser.add_argument("--public-origin", help="受控 HTTPS 代理的唯一外部源；代理须保留外部 Host")
    args = parser.parse_args()
    if args.public_origin:
        args.public_origin = args.public_origin.lower()
        if not re.fullmatch(r"https://[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::[1-9][0-9]{0,4})?", args.public_origin):
            parser.error("--public-origin 必须为单一 HTTPS 源，例如 https://demo.example.org")
    directory = args.data_dir.resolve()
    if directory == WEB or WEB in directory.parents:
        parser.error("数据目录必须位于 web 静态目录之外")
    directory.mkdir(parents=True, exist_ok=True)
    database = directory / "fruit.sqlite3"
    config = load_config(str(args.model) if args.model else None)
    context = orders.load_context(args.references, args.densities, args.templates, args.vision_python)
    init_db(database)
    with ThreadingHTTPServer((args.host, args.port), API) as server:
        server.database, server.config = database, config
        server.public_origin = args.public_origin
        server.order_catalog = context["references"]
        server.order_density = context["density"]
        server.order_templates = context["templates"]
        server.order_config = context["config"]
        print("http://{}:{}  model={}  calibrated={}  vision={}".format(
              args.host, server.server_port, config["version"], config["calibrated"],
              context["vision"]["mode"]), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
