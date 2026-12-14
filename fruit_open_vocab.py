"""本地水果候选框。扩展预览使用 Grounding DINO，草莓检测使用独立的水果 YOLOS。

10 个提示词是候选目录。公开样照仅检出过梨、草莓、香蕉；在一张芒果照片上误报苹果。
葡萄串框不代表逐颗计数。本模块没有物种确认、分割或估重职责。
模型 https://huggingface.co/IDEA-Research/grounding-dino-tiny （Apache 2.0）。
水果 YOLOS https://huggingface.co/MohamedKhayat/fruit-detector-yolos-base （Apache 2.0）。
"""
import json
import math
import os
from functools import lru_cache
from pathlib import Path


TAXONOMY = {
    "pear": "pear", "peach": "peach", "grapes": "grape", "strawberry": "strawberry",
    "lemon": "lemon", "mango": "mango", "watermelon": "watermelon", "banana": "banana",
    "apple": "apple", "orange": "orange",
}
PROMPT = ". ".join(TAXONOMY) + "."
VERSION = "grounding-dino-local:fruit-prompts-v1"


class Unavailable(RuntimeError):
    """Local optional model or its inference runtime is unavailable."""


def _directory(value):
    value = value or os.environ.get("FRUIT_OPEN_VOCAB_DIR", "").strip()
    if not value:
        raise Unavailable("未配置可选水果识别模型 FRUIT_OPEN_VOCAB_DIR")
    path = (Path(__file__).resolve().parent / value).resolve()
    required = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
                "tokenizer.json", "model.safetensors")
    if not all((path / name).is_file() for name in required):
        raise Unavailable("本地 Grounding DINO Tiny 所需权重或配置不完整")
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "grounding-dino":
            raise Unavailable("本地模型不是 Grounding DINO")
    except (OSError, ValueError) as exc:
        raise Unavailable("无法读取 Grounding DINO 配置") from exc
    return path


@lru_cache(maxsize=1)
def _load(path, device_name):
    try:
        import torch
        from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor
        device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cpu":
            torch.set_num_threads(max(1, int(os.getenv("FRUIT_VISION_TORCH_THREADS", "4"))))
        processor = GroundingDinoProcessor.from_pretrained(str(path), local_files_only=True)
        model = GroundingDinoForObjectDetection.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True).to(device).eval()
    except (OSError, ImportError, RuntimeError, ValueError, TypeError) as exc:
        raise Unavailable("本地 Grounding DINO 模型或运行库无法加载：" + str(exc)) from exc
    return torch, device, processor, model


def _iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    combined = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / combined if combined > 0 else 0.0


def _candidates(predictions, width, height):
    items = []
    for text, score, box in zip(predictions["text_labels"], predictions["scores"], predictions["boxes"]):
        label = TAXONOMY.get(str(text).strip().lower().strip("."))
        score = float(score)
        coords = list(map(float, box))
        if label is None or not math.isfinite(score) or not 0.45 <= score <= 1:
            continue
        if len(coords) != 4 or not all(map(math.isfinite, coords)):
            continue
        bounded = [max(0.0, min(dim - 1.0, coord)) for coord, dim in zip(coords, (width, height, width, height))]
        if bounded[2] - bounded[0] < 4 or bounded[3] - bounded[1] < 4:
            continue
        items.append({"label": label, "score": score, "box": bounded})
    result = []
    for item in sorted(items, key=lambda v: -v["score"]):
        if any(_iou(item["box"], other["box"]) >= 0.75 for other in result):
            continue
        result.append(item)
        if len(result) == 12:
            break
    result.sort(key=lambda v: (v["box"][0], v["box"][1]))
    for index, item in enumerate(result, 1):
        item["instance_id"] = "ov{}".format(index)
    return result


def detect(image, *, directory=None):
    """Return candidate boxes in original BGR image pixels and detector version."""
    path = _directory(directory)
    if getattr(image, "ndim", None) != 3 or image.shape[2] != 3 or image.dtype.name != "uint8":
        raise ValueError("输入应为 BGR 三通道 uint8 图像")
    torch, device, processor, model = _load(path, os.getenv("FRUIT_VISION_DEVICE", "").strip())
    from PIL import Image
    rgb = Image.fromarray(image[:, :, ::-1].copy())
    with torch.inference_mode():
        inputs = processor(images=rgb, text=PROMPT, return_tensors="pt").to(device)
        outputs = model(**inputs)
        predictions = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.25, text_threshold=0.24,
            target_sizes=[(rgb.height, rgb.width)])[0]
    return _candidates(predictions, rgb.width, rgb.height), VERSION


@lru_cache(maxsize=1)
def _load_yolos(path, device_name):
    try:
        import torch
        from transformers import YolosForObjectDetection, YolosImageProcessorFast
        device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cpu":
            torch.set_num_threads(max(1, int(os.getenv("FRUIT_VISION_TORCH_THREADS", "4"))))
        processor = YolosImageProcessorFast.from_pretrained(str(path), local_files_only=True)
        model = YolosForObjectDetection.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True).to(device).eval()
        ids = {int(i) for i, name in model.config.id2label.items() if name.lower() == "strawberry"}
        if not ids:
            raise Unavailable("水果 YOLOS 的类别表缺少草莓")
    except (OSError, ImportError, RuntimeError, ValueError, TypeError) as exc:
        raise Unavailable("本地水果 YOLOS 无法加载：" + str(exc)) from exc
    return torch, device, processor, model, ids


def _red_regions(image):
    """Propose close-ups only. Colour never assigns a fruit label or count."""
    import cv2
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = (((h <= 12) | (h >= 167)) & (s > 80) & (v > 55)).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    regions = []
    for x, y, w, h, area in sorted(stats.tolist(), key=lambda row: -row[4]):
        if area < mask.size * .002 or min(w, h) < 24 or area < w * h * .25:
            continue
        regions.append((x, y, x + w, y + h))
        if len(regions) >= 12:
            break
    return regions


def _yolos_crop(image, region, pad, engine):
    """Map detections on the padded YOLOS canvas back to full photo pixels."""
    from PIL import Image
    torch, device, processor, model, ids = engine
    x, y, r, b = region
    border = int(max(r - x, b - y) * pad)
    height, width = image.shape[:2]
    left, top = max(0, x - border), max(0, y - border)
    crop = Image.fromarray(image[top:b + border, left:r + border, ::-1].copy())
    # Give a tightly cropped studio photo the same context as a wider view,
    # but never fabricate a continuation of the fruit at a frame boundary.
    if (r - x) * (b - y) > .75 * width * height:
        import numpy as np
        edge = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
        if (edge.min(axis=1) >= 240).mean() >= .6:
            border = min(border, round(max(width, height) * .35))
            canvas = Image.new("RGB", (r-x+border*2, b-y+border*2), "white")
            canvas.paste(crop, (left - x + border, top - y + border))
            crop, left, top = canvas, x - border, y - border
    x, y = left, top
    with torch.inference_mode():
        inputs = processor(images=crop, return_tensors="pt").to(device)
        outputs = model(**inputs)
        scores, labels = outputs.logits[0].softmax(-1)[:, :-1].max(dim=-1)
        valid = inputs["pixel_mask"][0]
        w = crop.width * valid.shape[1] / float(valid[0, :].sum())
        h = crop.height * valid.shape[0] / float(valid[:, 0].sum())
        boxes = outputs.pred_boxes[0].tolist()
    for score, label, (cx, cy, bw, bh) in zip(scores.tolist(), labels.tolist(), boxes):
        if label not in ids or not .35 <= score <= 1:
            continue
        if not all(map(math.isfinite, (cx, cy, bw, bh))):
            continue
        left = max(0., x, x + (cx - bw / 2) * w)
        top = max(0., y, y + (cy - bh / 2) * h)
        right = min(width - 1., x + crop.width - 1., x + (cx + bw / 2) * w)
        bottom = min(height - 1., y + crop.height - 1., y + (cy + bh / 2) * h)
        if min(right - left, bottom - top) < 16:
            continue
        yield dict(label="strawberry", score=score, box=[left, top, right, bottom])


def detect_strawberries(image, *, directory=None, known=()):
    """Inspect red regions at fruit scale, then use context for doubtful neighbours."""
    folder = directory or os.getenv("FRUIT_YOLOS_DIR", "").strip() or "models/fruit-yolos"
    path = (Path(__file__).resolve().parent / folder).resolve()
    if not (path / "model.safetensors").is_file():
        raise Unavailable("未安装本地草莓识别模型，请检查 FRUIT_YOLOS_DIR")
    version = "fruit-yolos-local:{}".format(path.name[:48])
    regions = []
    for region in _red_regions(image):
        x, y, r, b = region
        if known and (x == 0 or y == 0 or r == image.shape[1] or b == image.shape[0]) and (
                max(r-x, b-y) > 2 * min(r-x, b-y)):
            # An elongated, clipped sliver is poor evidence of another species.
            continue
        if not any(d["box"][0] <= (x+r)/2 <= d["box"][2]
                   and d["box"][1] <= (y+b)/2 <= d["box"][3] for d in known):
            regions.append(region)
    if not regions:
        return [], version
    engine = _load_yolos(path, os.getenv("FRUIT_VISION_DEVICE", "").strip())
    proposals = []
    missing = []
    close_matches = {}
    for region in regions:
        # A single connected component may contain multiple touching fruit.
        matches = []
        for pad in (.22, .4):
            for item in _yolos_crop(image, region, pad, engine):
                overlap = _iou(item["box"], region)
                if item["score"] >= .5 and overlap >= .15:
                    matches.append(item)
                elif item["score"] >= .4 and overlap >= .85:
                    # A tight but uncertain local detection may be useful once
                    # independent berries in this same photo are established.
                    if region not in close_matches or item["score"] > close_matches[region]["score"]:
                        close_matches[region] = item
            if matches:
                break
        if not matches:
            missing.append(region)
        proposals.extend(matches)
    # A slightly softer fruit can still be recognised in the context of the group.
    # Require strong peer evidence and a tight match to the missed component.
    if missing and any(item["score"] >= .8 for item in proposals):
        left, top, right, bottom = zip(*regions)
        group = (min(left), min(top), max(right), max(bottom))
        for item in _yolos_crop(image, group, .4, engine):
            if any(_iou(item["box"], region) >= .65 for region in missing):
                proposals.append(item)
        # Whole-group resizing can make a distant fruit too small. Retry at
        # neighbour scale only when the model already supports a group.
        if len(proposals) >= 2:
            for region in missing:
                if any(_iou(item["box"], region) >= .65 for item in proposals):
                    continue
                proposals.extend(item for item in _yolos_crop(image, region, .6, engine)
                                 if item["score"] >= .5 and _iou(item["box"], region) >= .65)
        # Count distinct, confident neighbours only. Repeated boxes on one
        # strawberry and other tentative recoveries cannot establish a group.
        strongest = max(proposals, key=lambda item: item["score"])
        if any(item["score"] >= .5 and _iou(item["box"], strongest["box"]) < .15 for item in proposals):
            for region in missing:
                candidate = close_matches.get(region)
                if candidate and not any(_iou(candidate["box"], d["box"]) >= .15 for d in proposals):
                    proposals.append(candidate)
    found = []
    for item in sorted(proposals, key=lambda d: -d["score"]):
        if not any(_iou(item["box"], other["box"]) > .5 for other in found):
            found.append(item)
    return found[:12], version
