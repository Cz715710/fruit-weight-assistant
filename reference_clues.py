"""Extract identifiers locally from the selected object or a separate detail photo."""
import os
import re
import shutil
import tempfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock


_PREDICTOR_LOCK = Lock()


def _valid_gtin(value):
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal() or len(value) not in (8, 12, 13, 14):
        return False
    total = sum(int(digit) * (3 if i % 2 == 0 else 1)
                for i, digit in enumerate(reversed(value[:-1])))
    return (total + int(value[-1])) % 10 == 0


@lru_cache(maxsize=1)
def _ocr_engine(detection_dir, recognition_dir):
    from paddleocr import PaddleOCR

    return PaddleOCR(text_detection_model_dir=detection_dir, text_recognition_model_dir=recognition_dir,
                     use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=False, device="cpu")


@lru_cache(maxsize=1)
def _mobile_predictors(detection_dir, recognition_dir):
    import paddle.inference as inference
    import yaml

    predictors = []
    for path, task in ((Path(detection_dir), "det"), (Path(recognition_dir), "rec")):
        cfg = yaml.safe_load((path / "inference.yml").read_text(encoding="utf-8"))
        if cfg["Global"]["model_name"] != "PP-OCRv5_mobile_" + task:
            raise ValueError("所选原生后端要求官方 PP-OCRv5 mobile 模型目录")
        # Paddle's Windows CPU runtime opens model files through a narrow path API.
        staging = (tempfile.TemporaryDirectory(prefix="fruit-ocr-", dir=os.environ.get("FRUIT_OCR_ASCII_TEMP"))
                   if os.name == "nt" and not str(path).isascii() else nullcontext(None))
        with staging as scratch:
            native_path = Path(scratch) if scratch else path
            if scratch:
                if not str(native_path).isascii():
                    raise ValueError("请将 FRUIT_OCR_ASCII_TEMP 指向可写的英文路径")
                for filename in ("inference.json", "inference.pdiparams"):
                    shutil.copyfile(path / filename, native_path / filename)
            config = inference.Config(str(native_path / "inference.json"), str(native_path / "inference.pdiparams"))
            config.disable_gpu()
            config.disable_mkldnn()
            config.disable_glog_info()
            config.set_cpu_math_library_num_threads(2)
            predictors.append(inference.create_predictor(config))
    characters = [""] + cfg["PostProcess"]["character_dict"] + [" "]
    return predictors[0], predictors[1], characters


def _infer(predictor, tensor):
    handle = predictor.get_input_handle(predictor.get_input_names()[0])
    handle.reshape(tensor.shape)
    handle.copy_from_cpu(tensor)
    predictor.run()
    return predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()


def _mobile_text(image, detection_dir, recognition_dir):
    import cv2
    import numpy as np

    detector, recognizer, characters = _mobile_predictors(detection_dir, recognition_dir)
    height, width = image.shape[:2]
    factor = min(1, 960 / max(width, height))
    rw, rh = (max(32, 32 * round(n * factor / 32)) for n in (width, height))
    resized = cv2.resize(image, (rw, rh)).astype("float32") / 255
    mean, std = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])
    probability = _infer(detector, ((resized - mean) / std).transpose(2, 0, 1)[None].copy())[0, 0]
    contours, _ = cv2.findContours((probability > .3).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:1000]:
        center, (a, b), angle = cv2.minAreaRect(contour)
        if min(a, b) < 3 or max(a, b) < 8:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        mask = np.zeros((h, w), dtype="uint8")
        cv2.drawContours(mask, [contour - [x, y]], -1, 1, -1)
        if cv2.mean(probability[y:y+h, x:x+w], mask)[0] < .6:
            continue
        padding = 1.5 * cv2.contourArea(contour) / max(1, cv2.arcLength(contour, True))
        pts = cv2.boxPoints((center, (a+2*padding, b+2*padding), angle))
        pts *= [width/rw, height/rh]
        pts[:,0] = np.clip(pts[:,0], 0, width-1)
        pts[:,1] = np.clip(pts[:,1], 0, height-1)
        # Choose the upper and lower points of each left/right pair. This also handles axis-aligned lines.
        left, right = np.split(pts[np.argsort(pts[:,0],kind="stable")], 2)
        tl, bl = left[np.argsort(left[:,1])]
        tr, br = right[np.argsort(right[:,1])]
        boxes.append(np.float32([tl, tr, br, bl]))
    boxes.sort(key=lambda p:(round(float(p[:,1].min()) / 16), float(p[:,0].min())))
    detections = []
    for box in boxes[:40]:
        line_w = max(1, round(float(np.linalg.norm(box[1]-box[0]))))
        line_h = max(1, round(float(np.linalg.norm(box[3]-box[0]))))
        target = np.float32([[0,0], [line_w-1,0], [line_w-1,line_h-1], [0,line_h-1]])
        crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(box,target), (line_w,line_h),
                                   borderMode=cv2.BORDER_REPLICATE)
        if line_h > 1.5 * line_w:
            crop = np.rot90(crop)
        rec_w = min(1920, max(1, round(48 * crop.shape[1] / crop.shape[0])))
        rec_image = cv2.resize(crop, (rec_w,48)).astype("float32") / 127.5 - 1
        tensor = np.zeros((1,3,48,max(320,rec_w)),dtype=np.float32)
        tensor[0,:,:,:rec_w] = rec_image.transpose(2,0,1)
        scores = _infer(recognizer,tensor)[0]
        indices = scores.argmax(axis=1)
        mask = np.r_[True, indices[1:] != indices[:-1]] & (indices != 0)
        if not mask.any():
            continue
        confidence = float(scores.max(axis=1)[mask].mean())
        text = "".join(characters[int(i)] for i in indices[mask]).strip()[:160]
        if text and confidence >= .55:
            detections.append({"text":text, "confidence":confidence, "box":box.round(2).tolist()})
    return {"status":"ok", "engine":"ppocr_v5_mobile_paddle_cpu", "detections":detections,
            "lines":[d["text"] for d in detections]}


def read_text(image):
    detection_dir = os.environ.get("FRUIT_OCR_DET_DIR")
    recognition_dir = os.environ.get("FRUIT_OCR_REC_DIR")
    if not all(value and Path(value).is_dir() for value in (detection_dir, recognition_dir)):
        return {"status": "not_configured", "lines": []}
    try:
        if os.environ.get("FRUIT_OCR_BACKEND") == "paddle_inference":
            # Paddle predictors reuse mutable input/output handles across invocations.
            with _PREDICTOR_LOCK:
                return _mobile_text(image, detection_dir, recognition_dir)
        pages = _ocr_engine(detection_dir, recognition_dir).predict(image)
        lines = []
        for page in pages:
            values = page.get("rec_texts")
            if values is None:
                continue
            scores = page.get("rec_scores")
            for index, value in enumerate(values):
                if isinstance(value, str) and value.strip() and (scores is None or float(scores[index]) >= .55):
                    lines.append(value.strip()[:160])
        return {"status": "ok", "lines": lines[:40]}
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, IndexError, KeyError, AttributeError):
        return {"status": "unavailable", "lines": []}


def from_jpeg(data, polygon=None):
    if not data:
        return {"status": "no_image", "barcodes": [], "model_hints": [], "ocr_status": "not_run"}
    try:
        import cv2
        import numpy as np
    except ImportError:
        image = None
    else:
        try:
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (ValueError, cv2.error):
            image = None
    if image is None:
        return {"status": "unavailable", "barcodes": [], "model_hints": [], "ocr_status": "not_run"}
    if polygon:
        xs, ys = zip(*polygon)
        x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
        x1, y1 = min(image.shape[1], int(max(xs)) + 1), min(image.shape[0], int(max(ys)) + 1)
        image = image[y0:y1, x0:x1].copy()
        if image.size:
            selection = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(selection, [np.rint(np.asarray(polygon) - (x0, y0)).astype(np.int32)], 255)
            image[selection == 0] = 255
    if not image.size:
        return {"status": "no_region", "barcodes": [], "model_hints": [], "ocr_status": "not_run"}
    values = []
    try:
        import zxingcpp
    except ImportError:
        pass
    else:
        formats = (zxingcpp.BarcodeFormat.EAN8, zxingcpp.BarcodeFormat.EAN13, zxingcpp.BarcodeFormat.UPCA)
        values.extend(barcode.text for barcode in zxingcpp.read_barcodes(image) if barcode.format in formats)
    try:
        result = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(image)
        if result[0]:
            values.extend(result[1])
    except (AttributeError, cv2.error):
        pass
    text = read_text(image)
    from product_specs import identification_from_text

    models = []
    brands = []
    for line in text["lines"]:
        explicit = re.search(r"(?:型号|\bmodel(?:\s+no\.?)?\b)\s*[:：]?\s*([\w][^|，,；;]{1,79})", line, re.I)
        if explicit:
            full = re.split(r"\s+(?:品牌|条码|序列号|sn\s*[:：]|sku\s*[:：])", explicit.group(1), flags=re.I)[0].strip()
            known = identification_from_text([full])
            if len(known) == 1:
                brands.append(known[0][0])
                models.append(known[0][1])
            else:
                models.append(full)
        brand = re.search(r"(?:品牌|brand)\s*[:：]\s*([^\s:：]{2,30})", line, re.I)
        if brand:
            brands.append(brand.group(1))
        values.extend(re.findall(r"(?<!\d)(?:\d{14}|\d{13}|\d{12}|\d{8})(?!\d)", line))
    if text["lines"]:
        for brand, model in identification_from_text(text["lines"]):
            brands.append(brand)
            models.append(model)
    return {"status": "ok", "barcodes": list(dict.fromkeys(x for x in values if _valid_gtin(x))),
            "model_hints": list(dict.fromkeys(models)), "brand_hints": list(dict.fromkeys(brands)),
            "ocr_status": text["status"], "text_lines": text["lines"][:12]}
