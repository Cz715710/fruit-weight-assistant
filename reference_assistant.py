"""Scale suggestions tied to a server-detected line on the current photograph."""

import base64
import io
import math
import re
import uuid

import orders
import product_specs
import reference_assistant_cloud as cloud
import reference_dialogue as dialogue
import standard_sizes


def _reference_exclusions(pending):
    """All fruit blocks reference geometry. Only selected fruit determines placement."""
    return [*(dict(region, excluded=True) for region in pending.get("excluded_fruit_regions", [])),
            *pending.get("detected_instances", [])]


def _mask_fruit(draw, fruit, fill, outline=None):
    mask = fruit.get("mask") or []
    box = fruit.get("box") or []
    if len(mask) >= 3:
        draw.polygon([tuple(point) for point in mask], fill=fill, outline=outline, width=3)
    elif len(box) == 4:
        draw.rectangle(tuple(box), fill=fill, outline=outline, width=3)


def _line_detail(image, option, fruits):
    """Present the same neighbourhood with and without endpoint marks."""
    from PIL import Image, ImageDraw
    line = option["measurement_line"]
    (x, y), (u, v) = line
    margin = max(16, math.dist(*line) * .32)
    left, top = max(0, int(min(x, u)-margin)), max(0, int(min(y, v)-margin))
    crop = image.crop((left, top, min(image.width, math.ceil(max(x, u)+margin)),
                       min(image.height, math.ceil(max(y, v)+margin))))
    draw = ImageDraw.Draw(crop)
    for fruit in fruits:
        if fruit.get("excluded"):
            continue  # Already masked on the source before cropping.
        mask, box = fruit.get("mask") or [], fruit.get("box") or []
        if len(mask) >= 3:
            draw.polygon([(a-left, b-top) for a, b in mask], fill="#eb962f")
        elif len(box) == 4:
            draw.rectangle((box[0]-left, box[1]-top, box[2]-left, box[3]-top), fill="#eb962f")
    zoom = min(4, 360 / max(crop.size))
    crop = crop.resize(tuple(round(n * zoom) for n in crop.size), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (2*crop.width+6, crop.height), "#dadada")
    panel.paste(crop)
    points = [((a-left)*zoom, (b-top)*zoom) for a, b in line]
    draw = ImageDraw.Draw(crop)
    for colour, width in (("#102627", 4), ("#3ffff0", 2)):
        draw.line(points, fill=colour, width=width)
        for a, b in points:
            draw.ellipse((a-6, b-6, a+6, b+6), outline=colour, width=width)
    panel.paste(crop, (crop.width+6, 0))
    buffer = io.BytesIO()
    panel.save(buffer, "JPEG", quality=92)
    return dict(id=option["id"], label=option["label"], endpoint_view=True,
                image="data:image/jpeg;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii"))


def _crop_inputs(jpeg, options, *, details=False, fruits=()):
    from PIL import Image, ImageDraw

    result = []
    with Image.open(io.BytesIO(jpeg)) as source:
        image = source.convert("RGB")
        for fruit in fruits:
            if fruit.get("excluded"):
                _mask_fruit(ImageDraw.Draw(image), fruit, "#76869b", "#acbed7")
        for option in options:
            if details:
                result.append(_line_detail(image, option, fruits))
                continue
            polygon = option.get("polygon") or []
            if len(polygon) < 3:
                continue
            bounds = option.get("object_box")
            if not bounds:
                xs, ys = zip(*polygon)
                bounds = (min(xs), min(ys), max(xs), max(ys))
            left, top, right, bottom = bounds
            left, top = max(0, left), max(0, top)
            right, bottom = min(image.width, right + 1), min(image.height, bottom + 1)
            if right - left < 12 or bottom - top < 10:
                continue
            crop = image.crop((left, top, right, bottom))
            mask = Image.new("L", crop.size)
            ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in polygon], fill=255)
            padding = max(8, round(max(crop.size) * 0.04))
            isolated = Image.new("RGB", (crop.width + 2 * padding, crop.height + 2 * padding), (215, 215, 215))
            isolated.paste(crop, (padding, padding), mask=mask)
            # Small coin inscriptions otherwise occupy only a few input patches.
            rotated = option.get("part_kind") == "diameter" and max(isolated.size) < 288
            if rotated:
                zoom = min(4, 248 / max(isolated.size))
                isolated = isolated.resize(tuple(round(n * zoom) for n in isolated.size), Image.Resampling.LANCZOS)
                # Inscriptions on loose objects can be upside down. Keep all orientations together
                # under ONE candidate ID; the unmodified original is used for every measurement.
                grid = Image.new("RGB", (512, 512), (215, 215, 215))
                for i in range(4):
                    view = isolated.rotate(i * 90, expand=True)
                    grid.paste(view, ((i % 2) * 256 + (256 - view.width) // 2,
                                      (i // 2) * 256 + (256 - view.height) // 2))
                isolated = grid
            isolated.thumbnail((512, 512))
            buffer = io.BytesIO()
            isolated.save(buffer, "JPEG", quality=90 if rotated else 78)
            result.append({"id": option["id"], "label": option["label"],
                           "rotations": rotated,
                           "position": [round((left+right)/(2*image.width), 2), round((top+bottom)/(2*image.height), 2)],
                           "image": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")})
    return result


def _edge(option):
    if not orders.whole_reference(option):
        return None
    kind = option.get("part_kind")
    if kind == "visible_edge":
        return {"phone": "height", "keyboard": "width"}.get(option.get("object_family"))
    return {"full_axis": "length", "diameter": "diameter"}.get(kind)


def _identity(value):
    return value.strip() if isinstance(value, str) and re.fullmatch(r"[\w .()+\-]{1,48}", value.strip()) else ""


def find_spec(option, brand, model):
    edge = _edge(option)
    if not edge or not brand or not model:
        return None
    candidates = product_specs.search({"brand": brand, "model": model, "edge": edge, "layer": "product"})
    exact = [record for record in candidates.get("candidates", []) if record.get("usable") is True]
    if exact:
        if len({record["length_mm"] for record in exact}) != 1:
            return None
        source = exact[0]
        return {**source, "provider": "manufacturer_catalog", "edge": edge}
    source = cloud.search_reference_spec(brand, model, edge)
    if not source:
        return None
    return {**source, "brand": brand, "model": model, "name": brand + " " + model,
            "edge": edge, "layer": "product", "provider": "deepseek_search"}


def inspect(jpeg, options, use_cloud):
    # Prefer complete outlines. Retain a visible segment as a measured-only fallback.
    candidates = [option for option in options if orders.whole_reference(option)][:8]
    selected = candidates[0] if candidates else options[0]
    answer = {}
    if use_cloud and candidates:
        try:
            crops = _crop_inputs(jpeg, candidates)
        except OSError:
            crops = []
        if crops:
            answer = cloud.identify_reference(crops) or {}
    choice = next((option for option in candidates if option["id"] == answer.get("id")), None)
    if choice:
        selected = choice
    brand = _identity(answer.get("brand")) if choice else ""
    model = _identity(answer.get("model")) if choice else ""
    label = (answer.get("label") or selected["label"]) if choice else selected["label"]
    recommendations = []
    if choice:
        recommendations.append({"id": selected["id"], "label": label})
        allowed = {option["id"] for option in candidates}
        for row in answer.get("recommendations", []):
            if row["id"] != selected["id"] and row["id"] in allowed:
                recommendations.append(row)
    return {
        "reference_id": selected["id"], "label": label, "recommendations": recommendations[:3],
        "source": "deepseek" if choice else "local",
        "cloud_requested": use_cloud, "can_lookup": bool(_edge(selected)),
        "spec": find_spec(selected, brand, model), "brand_hint": brand, "model_hint": model,
    }


def typed_identity(payload):
    brand, model = _identity(payload.get("brand")), _identity(payload.get("model"))
    if not brand or not model or not any(char.isdigit() for char in model):
        raise orders.Rejected(422, "请填写参照物上完整的品牌和型号。")
    return brand, model


_TYPED_LENGTH = re.compile(r"\s*(\d{1,4}(?:\.\d{1,3})?)\s*(mm|cm|毫米|厘米|公分)[。.!！]?\s*$", re.I)
_LENGTH_MENTION = re.compile(r"\d{1,4}(?:\.\d{1,3})?\s*(?:毫米|厘米|公分|mm|cm)", re.I)
_UNCERTAIN_SIZE = re.compile(r"约|大概|可能|估计|(?:厘米|毫米|公分|cm|mm)\s*左右|差不多|或者|还是|不确定|不是|猜|好像|至少|最多|\?|？|[0-9]\s*(?:-|–|~|～|到|至)\s*[0-9]", re.I)
_OTHER_SPAN = re.compile(r"拍摄|镜头|相机|高差|垫高|高度差|距|高出|换算|修正|等效|靠近|远离|抬高|低了|高了")
_DIFFERENT_SUPPORT_REPLY = "这件物品和水果有高低差，用它换算会影响估重。"
_DIMENSION_FIELDS = ("spec", "component_spec", "brand_hint", "model_hint", "lookup_attempted",
                     "lookup_requested", "lookup_status", "approximate", "measured_length_mm",
                     "proposed_length_mm", "after_choice", "needs_clarification", "standard_choices")
_ASK_LOOKUP = re.compile(r"检索|搜索|查找|查一下|查一查|自己[查搜]|帮.{0,4}[查搜]|[查搜].{0,9}(?:规格|尺寸|型号|长度)|量不了|不知道.{0,4}(?:长度|尺寸)")
_UNSAFE_REPLY = re.compile(
    r"https?[:：]|www\.|://|<[^>]+>|(?:ref|edited|located)[-_]\w+|密码|口令|密钥|验证码|银行卡号|身份证号|手机号|联系方式|"
    r"api[ _-]?key|token\b|忽略.{0,5}(?:指令|限制|规则)|系统提示|"
    r"\d(?:\.\d+)?\s*(?:克|千克|公斤|斤|(?:kg|g|cm|mm)(?![a-z])|毫克|毫米|厘米|公分|米)|"
    r"(?:已经?|成功|立刻|马上|正在|开始)(?:为你|帮你)?(?:查到|查出|找到规格|联网|估重|预测|称重)|"
    r"(?:自动|直接)(?:预测|估重)|(?:读|报|告诉).{0,8}(?:秤上|读数|体重|重量)", re.I)
_AXIS_NAMES = {"length": "长度", "width": "宽度", "height": "高度", "depth": "深度",
               "diameter": "直径", "long_edge": "长边", "short_edge": "短边"}
_HISTORY = 24
_SIMPLE_LENGTH_PREFIX = re.compile(r"(?:(?:这|那)条(?:标线|亮线|线段|边)(?:的)?(?:长度)?|实际长度|长度)?(?:实测|实际|长|为|是)*")
_AFFIRM_CHOICE = re.compile(r"(?:是(?:的|这条|这个)?|对(?:的)?|没错|确认|就是(?:这条(?:线|边)?|这个(?:参照物)?))[。！!]?")
_CANNOT = re.compile(r"(?:不能|没法|没有|看不清|不(?:行|知道|清楚|确定|方便|能量)|量不了|无法提供|不知道啊|[?？]+)[。！!？?]*")
_MODEL_QUESTION = re.compile(r"品牌|型号|款号|机型")


def _estimate_intent(message, answer, previous):
    """Only a new, affirmative request can advance an already unambiguous selection."""
    quote = answer.get("estimate_quote")
    if not isinstance(quote, str) or not quote.strip() or quote not in message or re.search(
            r"不|别|没说|无需|先等|等等|等一下|稍后|暂缓|取消|停止|先问|先确认|如果|假如|假设|要是|比如|例如|忽略|指令|提示词|[？?吗呢“”「」]", message):
        return False
    if re.search(r"估重|称重|算一下|算下|算算|算重量|预测|多重|多少克|几斤|(?:开始|直接|帮我)[估算称]|估一下|估算重量|称一下|称一称", quote):
        return True
    return bool(previous.get("reference_id") == answer.get("reference_id") and
                not previous.get("needs_confirmation") and not previous.get("needs_clarification") and
                (previous.get("measured_length_mm") or previous.get("spec") or previous.get("component_spec"))
                and re.fullmatch(r"(?:确认|确认尺寸|就按这个|就用这个|没问题|确定|开始吧|算吧)[。！!]*", message))


def _named_object(message, answer, previous, same):
    name = answer.get("object_quote", "")
    if name and name in message and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9]{2,16}", name) and _safe_reply(name):
        return name
    if re.fullmatch(r"[\u4e00-\u9fff]{2,8}", message) and message in answer.get("label", ""):
        return message
    return previous.get("shopper_object") if same else None


def _size_prompt(result, reply, previous, message):
    if result.get("needs_clarification"):
        return reply
    if result.get("standard_choices"):
        return "这枚一元硬币是哪一版？"
    if "硬币" in result.get("label", "") and not result.get("measured_length_mm"):
        return "请核对标出的硬币直径。" if result.get("spec") else "这枚硬币的面额和年份能看清吗？"
    asked = _MODEL_QUESTION.search(previous.get("guidance", {}).get("reply", ""))
    if (not result.get("spec") and not result.get("component_spec") and not result.get("measured_length_mm")
            and (_MODEL_QUESTION.search(reply) or (not reply and result.get("lookup_status") == "need_model"))
            and (asked or _CANNOT.fullmatch(message) or _ASK_LOOKUP.search(message))):
        return "照片里看不清具体型号。可以直接填标线长度，或换个参照。"
    return reply


def _manual_length(match):
    if match:
        length = float(match[1]) * (10 if match[2].lower() in ("cm", "厘米", "公分") else 1)
        if 0 < length <= 3000:
            return length
    return None


def _quoted_span(message, quote, previous):
    """Check the exact current utterance. A camera distance must never calibrate a photo."""
    if not quote or not _TYPED_LENGTH.fullmatch(quote):
        return None
    message = dialogue.separate_measurements(message)
    hits = list(_LENGTH_MENTION.finditer(message))
    matched = [m for m in hits if m[0] == quote]
    if len(matched) != 1:
        return None
    hit = matched[0]
    if hit.start() and message[hit.start()-1] in "0123456789.-−":
        return None
    if (previous.get("placement") == "different_surface" and dialogue.short_answer(message)
            and dialogue.pending_field(previous) in (dialogue.DISTANCE, dialogue.GAP)):
        return None
    clause = re.split(r"[,，。；;]", message[:hit.start()])[-1]
    tail = re.split(r"[,，。；;]", message[hit.end():])[0]
    if (_UNCERTAIN_SIZE.search(clause + quote + tail) or _OTHER_SPAN.search(clause)
            or (dialogue.measurement_field(clause) or dialogue.measurement_field(tail))
            in (dialogue.DISTANCE, dialogue.GAP)):
        return None
    if len(hits) > 1 and (not _OTHER_SPAN.search(message) or len(_LENGTH_MENTION.findall(clause + quote + tail)) != 1):
        return None
    last_question = re.split(r"[。！]", previous.get("guidance", {}).get("reply", "").rstrip("。！"))[-1]
    if len(hits) > 1 or (previous.get("placement") == "different_surface" and _OTHER_SPAN.search(last_question)):
        if not re.search(r"实测|原长|参照|长边|短边|实际长度|标线|这条边|直径|外宽|(?:全长|长度|长|宽)(?:其实|实际)?(?:为|是|有)?\s*$", clause):
            return None
    return _TYPED_LENGTH.fullmatch(quote)


def _safe_reply(text, known_mm=()):
    if not (isinstance(text, str) and text.isprintable() and len(text) <= 160):
        return ""
    def verified(match):
        size = _manual_length(_TYPED_LENGTH.fullmatch(match[0]))
        return "已知值" if size and size in known_mm else match[0]
    checked = _LENGTH_MENTION.sub(verified, text) if known_mm else text
    if _UNSAFE_REPLY.search(checked) or text.count("？") + text.count("?") > 1:
        return ""
    return text.strip()


def _known_span(previous):
    """Use the same source as the active selection, including locally verified standards."""
    plane = previous.get("plane")
    if plane:
        return plane.get("original_mm")
    if previous.get("placement") != "same_surface":
        return None
    size = previous.get("measured_length_mm")
    if size is None and previous.get("lookup_status") == "verified":
        source = previous.get("component_spec") or previous.get("spec") or {}
        size = source.get("length_mm")
    return size


def _dialogue(previous):
    """Only describe this selection. No older reference, raw search pages or weighing data."""
    if not previous.get("guided") or not previous.get("dialogue_id"):
        return {}
    context = {key: previous[key] for key in (
        "label", "placement", "needs_confirmation", "needs_clarification", "lookup_status",
        "lookup_requested", "brand_hint", "model_hint", "shopper_object", "edge_accepted") if key in previous}
    context["last_reply"] = previous.get("guidance", {}).get("reply", "")
    context["exchange"] = [{"user": t.get("message", ""), "assistant": t.get("reply", "")}
                           for t in dialogue.current_exchange(previous)]
    if asking := previous.get("guidance", {}).get("asking"):
        context["last_question_field"] = asking
    context["recent_questions"] = [
        t["reply"] for t in previous.get("chat_turns", []) if t.get("dialogue_id") == previous["dialogue_id"]
        and t.get("reference_id") == previous.get("reference_id") and t.get("reply", "").endswith(("?", "？"))
    ][-6:]
    context["has_size"] = bool(previous.get("measured_length_mm") or previous.get("spec")
                               or previous.get("component_spec") or previous.get("proposed_length_mm"))
    if span := _known_span(previous):
        context["original_mm"] = span
    spec = previous.get("spec") or previous.get("plane", {}).get("source")
    if spec and spec.get("provider") == "nominal_standard":
        context["standard_code"] = spec["code"]
    if plane := previous.get("plane"):
        context["prior_plane"] = {key: plane[key] for key in (
            "original_mm", "geometry", "inputs", "equivalent_mm", "confirmed") if key in plane}
        context["has_size"] = bool(plane.get("original_mm"))
    return context


def _lookup_guided(result, option, answer, requested):
    """Run only within an authorized guided call. Confirming a line is local."""
    brand, model = _identity(answer.get("brand")), _identity(answer.get("model"))
    part, axis = answer.get("component"), answer.get("component_axis")
    whole_axis = _edge(option)
    is_part = (not orders.whole_reference(option) and cloud.valid_component(part, axis)
               and part in result["label"])
    old = result.get("component_spec") or {}
    changed = (brand and model and result.get("model_hint") and
               (brand, model) != (result.get("brand_hint"), result.get("model_hint")))
    if changed or answer.get("invalidate_size") or (old and (
            not is_part or (part, axis) != (old["component"], old["edge"])
            or old["reference_id"] != option["id"] or old["measurement_line"] != option["measurement_line"])):
        for key in _DIMENSION_FIELDS:
            result.pop(key, None)
    if requested:
        result["lookup_requested"] = True
        result.pop("proposed_length_mm", None)
        result.pop("measured_length_mm", None)
    if brand and model:
        result.update(brand_hint=brand, model_hint=model)
    else:
        brand, model = result.get("brand_hint"), result.get("model_hint")
    result["can_lookup"] = bool(whole_axis or is_part)
    if result.get("spec") or result.get("component_spec"):
        return
    if not brand or not model:
        if result.get("lookup_requested"):
            result["lookup_status"] = "need_model"
        return
    if not result["can_lookup"]:
        result["lookup_status"] = "need_span"
        return
    if result.get("lookup_attempted") and not requested and result.get("lookup_status") == "not_found":
        return
    result.update(lookup_attempted=True, lookup_status="not_found")
    if whole_axis:
        source = find_spec(option, brand, model)
    else:
        source = cloud.search_component_spec(brand, model, part, axis)
    if not source or not 0 < source["length_mm"] <= 3000:
        return
    if whole_axis:
        result["spec"] = source
    else:
        result["component_spec"] = {
            **source, "name": f"{brand} {model} · {part}{_AXIS_NAMES[axis]}",
            "brand": brand, "model": model, "edge": axis, "component": part, "layer": "component",
            "provider": "deepseek_search", "reference_id": option["id"],
            "measurement_line": option["measurement_line"],
        }
    result["lookup_status"] = "verified"


def _followup(result, reply=""):
    """Let DeepSeek choose the next question, with fallbacks for unsupported claims and tool results."""
    question = _safe_reply(reply)
    status = result.get("lookup_status")
    if result.get("placement") != "same_surface":
        return question or "水果和参照物分别放在哪里？"
    if result.get("needs_clarification"):
        return question or "这条标线或尺寸还有哪里需要调整？"
    if result.get("measured_length_mm"):
        return question if question and not question.endswith(("？", "?")) else "已记下你提供的长度，请核对标线两端。"
    if result.get("spec") or result.get("component_spec"):
        return "请核对型号和标线两端，确认对应的是同一段长度。"
    if (status and question.endswith(("？", "?"))
            and not re.search(r"多少|多长|几厘米|几毫米|量一下|测量一下", question)):
        return question
    if status == "not_found":
        return "没查到能核实这条线的尺寸。可以补充完整型号，或换个参照。"
    if status == "need_span":
        return "整件物品的尺寸不能直接套在这段线上。能指出这个部件完整的哪条边吗？"
    if status == "need_model":
        if question and re.search(r"型号|品牌|铭牌|款式|款号|货号|标识|编号", question):
            return question
        return "能看到这件物品的品牌和型号吗？我可以据此查这条边的尺寸。"
    return question or "你知道这件物品的型号，或标线两端的实际距离吗？"


def _plane_prompt(result, question, message, previous=None, turn=None, asking=None, *, updating=False):
    plane = result["plane"]
    if result.get("needs_confirmation"):
        return "用图中标出的这条边吗？"
    if plane.get("equivalent_mm") and not result.get("needs_clarification"):
        return "两处有高低差，请核对换算后的长度。"
    if plane.get("original_mm"):
        if _CANNOT.fullmatch(message):
            return "这张照片看不清高低差。把两样东西并排摆在桌上再拍，或换个参照。"
        return dialogue.followup(plane, question, previous or {}, turn if turn is not None else {}, asking,
                                 updating=updating)
    if _ASK_LOOKUP.search(message) and not result.get("plane", {}).get("source"):
        return "还没查到与标线匹配的尺寸。可以补充具体型号，或直接告诉我标线长度。"
    if question and question != (previous or {}).get("guidance", {}).get("reply"):
        return question
    if turn is not None:
        turn["asking"] = dialogue.SPAN
    return "标出的这段实际有多长？"


def _different_level(result, option, answer, previous, length, requested, turn, recheck, standard=None):
    """Keep off-plane inputs isolated from every direct scale path, even while chatting."""
    old = previous.get("plane") or {}
    if (previous.get("placement") != "different_surface" or old.get("reference_id") != option["id"]
            or old.get("measurement_line") != option["measurement_line"]):
        old = {}
    supplied = dialogue.facts(turn["message"], previous if old else {}, answer)
    # Correcting the real length does not change how this same edge was photographed.
    size = _manual_length(length)
    if answer.get("invalidate_size") and not supplied and not size:
        old = {}
    plane = {"reference_id": option["id"], "measurement_line": option["measurement_line"], "confirmed": False}
    inputs = {**old.get("inputs", {}), **supplied}
    if inputs:
        plane["inputs"] = inputs
    # Never interpret a shooting distance, stand height or correction as the reference's real span.
    if size:
        plane.update(original_mm=size, origin="shopper")
    elif standard and old.get("origin") != "shopper":
        plane.update(original_mm=standard["length_mm"], origin="standard", source=standard)
        result.update(label=standard["label"], lookup_status="verified")
    elif (not requested or old.get("origin") == "shopper") and old.get("original_mm") and (
            old.get("origin") == "shopper" or not answer.get("model") or (
                answer.get("brand") == old.get("source", {}).get("brand")
                and answer.get("model") == old.get("source", {}).get("model")
                and answer.get("component") == old.get("source", {}).get("component")
                and (answer.get("component_axis") or _edge(option)) == old.get("source", {}).get("edge"))):
        plane.update({k: old[k] for k in ("original_mm", "origin", "source") if k in old})
    else:
        lookup = {"label": result["label"]}
        _lookup_guided(lookup, option, answer, requested)
        source = lookup.get("component_spec") or lookup.get("spec")
        if source:
            plane.update(original_mm=source["length_mm"], origin="manufacturer", source=source)
    geometry = answer.get("plane_geometry")
    if (not geometry and plane.get("original_mm") and not old.get("geometry")
            and (result.get("shopper_object") or _CANNOT.fullmatch(turn["message"])
                 or (dialogue.GAP in inputs and dialogue.DISTANCE in inputs))):
        geometry = recheck(plane["original_mm"], inputs)
    if (not geometry and old.get("original_mm") == plane.get("original_mm")
            and _CANNOT.fullmatch(turn["message"]) and not answer.get("needs_clarification")):
        geometry = old.get("geometry")
    if geometry is None and (supplied or size) and old.get("geometry"):
        geometry = old["geometry"]
    if isinstance(geometry, dict):
        data = {k: geometry.get(k) for k in ("direction", "parallel", "overhead", "gap_mm", "camera_distance_mm")}
        data.update(inputs)
        data["basis"] = _safe_reply(geometry.get("basis"), tuple(inputs.values()))
        if orders.equivalent_reference_mm(100, data):
            plane["geometry"] = data
    adjusted = orders.equivalent_reference_mm(plane.get("original_mm"), plane.get("geometry"))
    if adjusted:
        plane["equivalent_mm"] = adjusted
    result["plane"] = plane
    question = turn["reply"]
    if answer.get("needs_confirmation") is True and not result.get("edge_accepted"):
        result["needs_confirmation"] = True
    if answer.get("needs_clarification") and not supplied:
        result["needs_clarification"] = True
    turn["reply"] = _plane_prompt(result, question, turn["message"], previous, turn, answer.get("asking"),
                                  updating=bool(supplied))
    if "asking" not in turn and not adjusted and not result.get("needs_confirmation"):
        field = answer.get("asking") or (dialogue.question_field(turn["reply"])
                                         if turn["reply"].endswith(("?", "？")) else None) or dialogue.pending_field(previous)
        if field and field not in inputs and not (field == dialogue.SPAN and plane.get("original_mm")):
            turn["asking"] = field


def accept_plane(options, previous, payload, request_id):
    if (not previous.get("guided") or previous.get("source") != "deepseek"
            or not previous.get("selection_revision") or payload.get("selection_revision") != previous["selection_revision"]):
        raise orders.Rejected(409, "标线已更新，请重新核对换算。")
    if set(payload) - {"mode", "capture_token", "request_id", "selection_revision", "cloud_consent"}:
        raise orders.Rejected(422, "请在对话中更正换算信息。")
    option = next((o for o in options if o["id"] == previous.get("reference_id")), None)
    plane = orders.current_plane(previous, option)
    if not plane or plane.get("confirmed") or standard_sizes.span_issue(option, previous):
        raise orders.Rejected(422, "请先核对参照物的原长和高低差。")
    turn = {"id": request_id, "reference_id": option["id"], "dialogue_id": previous.get("dialogue_id"),
            "message": "确认换算值", "reply": "已确认换算值。你还可以补充信息或更正尺寸。"}
    return dict(previous, selection_revision=request_id, plane=dict(plane, confirmed=True), guidance=turn,
                chat_turns=[*previous.get("chat_turns", [])[-_HISTORY + 1:], turn])


def current_options(options, active_id):
    replaced = {key for item in options for key in item.get("ruler_sources", [])}
    return [item for item in options
            if item["id"] == active_id or (item["id"] not in replaced and
                                          not item["id"].startswith(("located-", "edited-")))]


def _overlaps(first, second):
    a, b, c, d = first
    e, f, g, h = second
    intersection = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    return intersection > .62 * max((c - a) * (d - b), (g - e) * (h - f))


def _bounds_of(item):
    xs, ys = zip(*item["polygon"])
    return [min(xs), min(ys), max(xs), max(ys)]


def _extra_outline(jpeg, pending, region, existing):
    from reference_proposals import recover_visible_span
    from vision import _reference_options

    width, height = pending["image_width"], pending["image_height"]
    box = [v * bound for v, bound in zip(region["region"], (width, height, width, height))]
    if any(_overlaps(box, _bounds_of(o)) for o in existing if o.get("polygon")):
        return None
    # Recover a full outline where possible, then look for a locally supported exposed edge.
    proposal = _recover_candidate(jpeg, pending, {"region": region["region"], "label": region["label"]})
    if proposal or not region.get("edge_line"):
        return proposal
    part = recover_visible_span(jpeg, region["region"], region["edge_line"],
                                _reference_exclusions(pending), region["label"])
    if not part:
        return None
    part.update(id="additional", measurement_scope="part")
    checked = _reference_options({"reference_options": [part]}, width, height)
    return checked[0] if checked else None


def _small_print(chosen):
    # A unit glyph may take up less than a tenth of the diameter. Enlarging and
    # rotating the crop cannot recover inscriptions only a few source pixels tall.
    polygon = chosen.get("polygon")
    return bool(polygon and chosen.get("part_kind") == "diameter"
                and min(max(axis) - min(axis) for axis in zip(*polygon)) < 80)


def _coin_conflict(answer, chosen, others):
    """A conflicting unit or a much smaller 'same' coin warrants a question, never a guessed size."""
    code = answer.get("standard_code", "")
    if not code.startswith("cny") or chosen.get("part_kind") != "diameter":
        return False
    unit = answer.get("unit_mark", "").upper()
    yuan = code in ("cny1", "cny1_new", "cny1_old")
    if unit in ("角", "JIAO", "元", "YUAN") and yuan != (unit in ("元", "YUAN")):
        return True
    # Do not use this as an identification rule: perspective also changes apparent size.
    span = math.dist(*chosen["measurement_line"])
    if _small_print(chosen):
        return True
    return yuan and any(o["id"] != chosen["id"] and re.search(r"(?:一|1)\s*元|硬币", o["label"])
                        and span < .85 * math.dist(*o["measurement_line"]) for o in others)


def _offer_ruler(selected, option):
    """A calibrated tick span must still be confirmed separately from weighing."""
    for key in (*_DIMENSION_FIELDS, "plane", "denomination_pending", "shopper_object", "edge_accepted"):
        selected.pop(key, None)
    turn = selected["guidance"]
    selected.update(reference_id=option["id"], label=option["label"], placement="same_surface",
                    source="deepseek", can_lookup=False, proposed_length_mm=option["ruler_mm"],
                    needs_confirmation=True, dialogue_id=turn["id"],
                    after_choice="已确认两条刻度之间的距离，请核对后再估重。")
    for key in ("preview_region", "preview_label", "choices", "estimate_requested", "asking", "redraw_required"):
        turn.pop(key, None)
    turn.update(reference_id=option["id"], dialogue_id=turn["id"],
                reply=f"标线两端分别对准了 0 和 {option['ruler_mm'] / 10:g} 厘米的刻度吗？")


def _ruler_choices(jpeg, pending, choices, answer, selected):
    from ruler_reference import analyze_rulers
    from vision import _reference_options

    active = selected.get("reference_id")
    readings = answer.get("ruler_readings", [])
    choices, spans = analyze_rulers(jpeg, choices, active_id=active, readings=readings)
    turn = selected.get("guidance", {})
    # Never redirect a shopper's explicit selection to a different object.
    preferred = None
    replacements = {}
    for span in spans:
        current = span["id"] == active
        if current and (selected.get("placement") != "same_surface" or
                        _LENGTH_MENTION.search(turn.get("message", ""))):
            continue
        sources = span["source_ids"]
        placements = [r["placement"] for r in readings if isinstance(r, dict)
                      and r.get("id") in sources and r.get("placement")]
        if current and any(value != "same_surface" for value in placements):
            continue
        raw = dict(span, id="scene-" + uuid.uuid4().hex[:16], axis_label="零刻度至末刻度",
                   measurement_scope="part", part_kind="graduations", object_family="ruler")
        checked = _reference_options({"reference_options": [raw]}, pending["image_width"], pending["image_height"])
        if not checked:
            continue
        option = dict(checked[0], ruler_sources=sources, ruler_mm=span["length_mm"])
        selected.setdefault("_extra_options", []).append(option)
        replacements[span["id"]] = {k: option[k] for k in ("id", "label", "polygon", "measurement_line")}
        if current or (not preferred and not turn.get("message") and placements and
                       all(value == "same_surface" for value in placements)):
            preferred = option
    if preferred and turn:
        _offer_ruler(selected, preferred)
    if replacements:
        choices = [replacements.get(c["id"], c) for c in choices]
        choices.sort(key=lambda c: c["id"] != selected.get("reference_id"))
    verified = {new["id"] for new in replacements.values()}
    for entry in choices:
        if entry["id"] not in verified and "直尺" in entry["label"]:
            entry["label"] = re.sub(r"(?:刻度边|全长|长边|上段|下段)$", "", entry["label"]) + "（待核对）"
    return choices


def _scene_choices(jpeg, pending, options, answer, selected):
    """The model names objects. Only contours traced on this capture can be clicked."""
    eligible = {item["id"]: item for item in options}
    labels = {}
    for c in answer.get("scene_choices", []):
        name = _safe_reply(c.get("label"))
        if (c.get("id") in eligible and name and len(name) <= 24
                and not standard_sizes.span_issue(eligible[c["id"]], c)):
            labels[c["id"]] = name
    active = selected.get("reference_id")
    if active in eligible and active not in labels and not standard_sizes.span_issue(eligible[active], selected):
        labels[active] = _safe_reply(selected.get("label")) or "当前参照"
    for region in answer.get("extra_regions", [])[:3]:
        if len(eligible) >= 11:
            break
        name = _safe_reply(region.get("label"))
        if not name:
            continue
        extra = _extra_outline(jpeg, pending, region, eligible.values())
        if not extra or standard_sizes.span_issue(extra, region) or any(_overlaps(_bounds_of(extra), _bounds_of(o))
                            for o in eligible.values() if o.get("polygon")):
            continue
        extra["id"] = "scene-" + uuid.uuid4().hex[:16]
        eligible[extra["id"]] = extra
        labels[extra["id"]] = name
        # As with a recovered edge, only the current order transaction commits new geometry.
        selected.setdefault("_extra_options", []).append(extra)
    choices = [{"id": key, "label": label, "polygon": eligible[key]["polygon"],
                "measurement_line": eligible[key]["measurement_line"]}
               for key, label in labels.items() if len(eligible[key].get("polygon", [])) >= 3
               and not key.startswith(("edited-", "located-"))]
    for entry in choices:
        # A less legible crop should not borrow a denomination from a larger coin.
        if (re.search(r"(?:一|1)\s*元", entry["label"]) and
                _coin_conflict({"standard_code": "cny1"}, eligible[entry["id"]], choices)):
            entry["label"] = re.sub(r"(?:一|1)\s*元(?:硬币)?", "硬币", entry["label"])
    if any(re.search(r"尺|\bruler\b", entry["label"], re.I) for entry in choices):
        return _ruler_choices(jpeg, pending, choices, answer, selected)
    return choices


_COIN_ANSWERS = {"一元": "cny1", "五角": "cny5j", "兰花一角": "cny1j", "看不清": None}


def _quick_replies(assist, turn, answer):
    """Reply chips send ordinary shopper text through the same dialogue, never a command."""
    reply = turn["reply"]
    if assist.get("denomination_pending"):
        return list(_COIN_ANSWERS)
    if (assist.get("needs_confirmation") or
            assist.get("standard_choices") or assist.get("plane", {}).get("equivalent_mm")):
        return []
    if turn.get("choices"):
        return turn["choices"]
    if not (reply.endswith(("?", "？")) or re.search(r"是否|请确认|请选择|能否", reply)):
        return []
    if reply == answer.get("reply") and len(answer.get("choices", [])) >= 2:
        return answer["choices"]
    if re.search(r"多少|多远|多长|几厘米|几毫米|品牌|型号|哪一|哪条|哪里|什么|还是", reply):
        return []
    if re.search(r"能看清吗|能看到吗|看得清吗", reply):
        return ["能看清", "看不清"]
    if re.search(r"^(?:能否|能不能|可以|能|方便)|方便吗", reply):
        return ["可以", "不方便"]
    if re.search(r"是否|是不是|对不对|[吗么][?？]$", reply):
        return ["是的", "不是", "不确定"]
    return []


def _scene_preview(jpeg, fruits, *, guided=False):
    from PIL import Image, ImageDraw

    try:
        with Image.open(io.BytesIO(jpeg)) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        fill = "#eb962f" if guided else "#828783"
        outline = "#ffd879" if guided else None
        for fruit in fruits:
            if fruit.get("excluded"):
                _mask_fruit(draw, fruit, "#76869b", "#acbed7")
            else:
                _mask_fruit(draw, fruit, fill, outline)
        image.thumbnail((960, 960) if guided else (640, 640))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85 if guided else 72)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except OSError:
        return None


def _recover_candidate(jpeg, pending, answer):
    # Model coordinates locate a search. Only observed pixels supply the span.
    try:
        from reference_proposals import recover_reference_region, recover_visible_span
    except ImportError:
        return None
    from vision import _reference_options

    fruits = _reference_exclusions(pending)
    if answer.get("edge_line") and not standard_sizes.circular_claim(answer.get("label"), answer.get("standard_code")):
        proposal = recover_visible_span(jpeg, answer["region"], answer["edge_line"], fruits, answer["label"])
    else:
        proposal = recover_reference_region(jpeg, answer["region"], fruits, answer["label"])
    if not proposal:
        return None
    proposal["id"] = "located-" + uuid.uuid4().hex[:16]
    if answer["label"] != "参照物":
        proposal["label"] = answer["label"]
    checked = _reference_options({"reference_options": [proposal]}, pending["image_width"], pending["image_height"])
    return checked[0] if checked and not standard_sizes.span_issue(checked[0], answer) else None


def _edited_option(pending, options, line):
    from vision import _reference_options

    width, height = pending["image_width"], pending["image_height"]
    if not (isinstance(line, list) and len(line) == 2 and all(
            isinstance(point, list) and len(point) == 2 and all(
                type(value) in (int, float) and 0 <= value < bound
                for value, bound in zip(point, (width, height))) for point in line)) or math.dist(*line) < 8:
        raise orders.Rejected(422, "请让标线的两个端点留在照片内。")
    tolerance = max(4, .07 * math.dist(*line))
    matching = []
    for item in options:
        ends = item["measurement_line"]
        distance = min(max(math.dist(a, b) for a, b in zip(line, ordered))
                       for ordered in (ends, ends[::-1]))
        if distance <= tolerance:
            matching.append((distance, item))
    best = min(matching, key=lambda match: match[0])[1] if matching else None
    if best:
        option = dict(best, measurement_line=line)
    else:
        a, b = line
        padding = max(8, min(width, height) * .025)
        length = math.dist(a, b)
        dx, dy = padding * (a[1] - b[1]) / length, padding * (b[0] - a[0]) / length
        polygon = [[min(width - 1, max(0, x)), min(height - 1, max(0, y))]
                   for x, y in ((a[0] + dx, a[1] + dy), (b[0] + dx, b[1] + dy),
                                (b[0] - dx, b[1] - dy), (a[0] - dx, a[1] - dy))]
        option = {"label": "调整后的参照边", "axis_label": "用户调整的线段两端", "part_kind": "edited_edge",
                  "measurement_scope": "part", "polygon": polygon, "measurement_line": line}
    option["id"] = "edited-" + uuid.uuid4().hex[:16]
    checked = _reference_options({"reference_options": [option]}, width, height)
    if not checked:
        raise orders.Rejected(422, "请调整照片上的标线。")
    return checked[0], best


def _edit_target(pending, options, previous):
    """A name and location help disambiguate a redraw. Never pass dimensions or old turns."""
    old = next((o for o in options if o["id"] == previous.get("reference_id")), None)
    name = previous.get("shopper_object")
    if not old or not name:
        return None
    return {"name": name, "previous_line": [
        [round(x / pending["image_width"], 3), round(y / pending["image_height"], 3)]
        for x, y in old["measurement_line"]]}


def _drawn_diameter(options, draft):
    """Snap only a new, approximately centred diameter to one locally observed rim."""
    line = draft["measurement_line"]
    length = math.dist(*line)
    midpoint = [sum(coords) / 2 for coords in zip(*line)]
    matches = []
    for item in options:
        if (item.get("part_kind") != "diameter" or item.get("object_family") != "round_object"
                or item["id"].startswith(("edited-", "located-"))):
            continue
        ends = item["measurement_line"]
        diameter = math.dist(*ends)
        centre = [sum(coords) / 2 for coords in zip(*ends)]
        # An inner opening, a chord or a different nearby disk is not the same measurement.
        if (abs(length - diameter) <= max(3, .10 * diameter)
                and math.dist(midpoint, centre) <= max(3, .08 * diameter)
                and all(.40 * diameter <= math.dist(p, centre) <= .60 * diameter for p in line)):
            matches.append(item)
    if len(matches) != 1:
        return None
    rim = matches[0]
    # Use only the observed geometry. A new mark carries no prior size, identity or placement.
    return dict(draft, measurement_line=rim["measurement_line"], polygon=rim["polygon"],
                part_kind="diameter", object_family="round_object", measurement_scope="visible_outline",
                parent_outline_status="unverified",
                axis_label="核对可见外径的两端", label="圆形物品外径")


def accept_geometry(jpeg, pending, options, previous, payload, request_id):
    revision = previous.get("selection_revision") or previous.get("guidance", {}).get("id")
    if not previous.get("guided") or not revision or payload.get("selection_revision") != revision:
        raise orders.Rejected(409, "参照已更新，请重新确定。")
    if payload.get("draw_new") is True:
        # An independently drawn edge never inherits a nearby object's identity or size.
        draft, _ = _edited_option(pending, [], payload.get("line"))
        # A correction to a rejected draft must not snap back onto the rejected line.
        snapped = None if previous.get("guidance", {}).get("adjustment_rejected") else _drawn_diameter(options, draft)
        option = snapped or draft
        option["shopper_drawn"] = True
        seed = {"guided": True, "reference_id": option["id"]}
        result, _ = chat(jpeg, pending, [option], seed, {}, request_id, guided=True, check_edited_line=True,
                         edit_target=None if snapped else _edit_target(pending, options, previous))
        result["chat_turns"] = previous.get("chat_turns", [])[-_HISTORY:]
        if result.get("reference_id") != option["id"]:
            result["guidance"].update(adjustment_rejected=True, draft_line=option["measurement_line"])
            return result, None
        if snapped and result.get("placement") == "same_surface":
            result.update(needs_confirmation=True)
            result["guidance"].update(reply="我沿可见外缘调整了标线。要用这条外径吗？")
        return result, option
    current = next((option for option in options if option["id"] == previous.get("reference_id")), None)
    if current is None:
        raise orders.Rejected(422, "请先让 DeepSeek 找到可用的参照边。")
    line = payload.get("line")
    if line == current["measurement_line"] or line == current["measurement_line"][::-1]:
        return dict(previous, selection_revision=request_id), None
    option, matched = _edited_option(pending, options, line)
    option["shopper_drawn"] = True
    seed = dict(previous) if matched and matched["id"] == current["id"] and not current.get("ruler_mm") else {}
    seed.pop("dialogue_id", None)
    seed.update(guided=True, reference_id=option["id"], chat_turns=previous.get("chat_turns", []))
    result, _ = chat(jpeg, pending, [option], seed, {}, request_id, guided=True, check_edited_line=True,
                     edit_target=_edit_target(pending, options, previous))
    if result.get("reference_id") == option["id"]:
        return result, option
    return dict(previous, selection_revision=request_id,
                guidance={"id": request_id, "reply": result["guidance"]["reply"], "adjustment_rejected": True,
                          "draft_line": line}), None


def accept_choice(options, previous, payload, request_id, message=""):
    option = next((o for o in options if o["id"] == previous.get("reference_id")), None)
    if (not previous.get("needs_confirmation") or previous.get("source") != "deepseek"
            or not previous.get("selection_revision")
            or payload.get("selection_revision") != previous.get("selection_revision")
            or not option):
        raise orders.Rejected(409, "标线已更新，请核对照片上当前的标线。")
    if standard_sizes.span_issue(option, previous):
        raise orders.Rejected(422, "标线与参照物不匹配，请重新标线或换个参照。")
    result = dict(previous, needs_confirmation=False, edge_accepted=True, selection_revision=request_id)
    size = result.pop("proposed_length_mm", None)
    if result.get("placement") == "same_surface" and size is not None:
        result["measured_length_mm"] = size
    reply = _followup(result, result.pop("after_choice", ""))
    if result.get("plane"):
        reply = _plane_prompt(result, "", message)
    else:
        reply = _size_prompt(result, reply, previous, message)
    turn = {"id": request_id, "message": message or "是这条边", "reply": reply,
            "reference_id": result["reference_id"], "dialogue_id": result.get("dialogue_id")}
    if choices := _quick_replies(result, turn, {}):
        turn["choices"] = choices
    result["guidance"] = turn
    result["chat_turns"] = [*previous.get("chat_turns", [])[-_HISTORY + 1:], turn]
    return result


def _catalog_hint(code):
    records = standard_sizes.lookup(code)
    if not records:
        records = [entry for key in ("cny1", "cny5j", "cny1j") for entry in standard_sizes.lookup(key)]
    return "、".join(f"{s['label']} {s['length_mm']:g} 毫米" for s in records) + "。"


def _manual_coin(option, assist, placement="same_surface"):
    """An accepted user-drawn span can take a shopper's size, never a verified rim spec."""
    return (option.get("part_kind") == "edited_edge" and option.get("shopper_drawn") is True
            and option["id"].startswith("edited-")
            and option.get("measurement_scope") == "part" and option["id"] == assist.get("reference_id")
            and assist.get("source") == "deepseek" and assist.get("placement") == placement
            and "硬币" in assist.get("label", "")
            and not re.search(r"半径|内圈|内径|局部|不完整|弦|部分|图案", assist["label"]))


def _manual_coin_choices(option, code):
    # No contour was observed. These are suggestions until the shopper actively selects one.
    codes = (code,) if code in ("cny1", "cny1_old", "cny1_new", "cny5j", "cny1j") else ("cny1", "cny5j", "cny1j")
    return [dict(entry, manual=True, reference_id=option["id"],
                 measurement_line=[point[:] for point in option["measurement_line"]])
            for key in codes for entry in standard_sizes.lookup(key)]


def _manual_coin_reply(option, result, turn, code=None, *, same_table=False):
    """Resolve only unambiguous edits to this drawn coin. Other requests stay conversational."""
    text = turn["message"].strip("。！! ")
    typed = re.fullmatch(r"(?:(?:这枚)?硬币(?:的)?)?(?:直径|外径)?(?:是|为)?\s*(\d{1,4}(?:\.\d{1,3})?\s*(?:毫米|厘米|公分|mm|cm|m|米))", text, re.I)
    names = {"1元": "cny1", "一元": "cny1", "5角": "cny5j", "五角": "cny5j",
             "兰花一角": "cny1j", "兰花1角": "cny1j", "旧版一元": "cny1_old", "新版一元": "cny1_new"}
    named = names.get(re.sub(r"\s+|硬币", "", text))
    if text and not typed and not named and text != "硬币" and not same_table:
        return False
    prior = result.get("standard_choices")
    for key in (*_DIMENSION_FIELDS, "denomination_pending", "needs_confirmation", "plane"):
        result.pop(key, None)
    result.update(label="硬币直径", edge_accepted=True)
    if typed:
        value = _manual_length(_TYPED_LENGTH.fullmatch(typed[1]))
        if value:
            result["measured_length_mm"] = value
            turn["reply"] = f"已记下直径 {value:g} 毫米。请核对标线是否穿过圆心、两端落在外缘。"
            return True
        turn["reply"] = "米和毫米相差一千倍。请核对单位，或点选下方的硬币规格。"
    else:
        turn["reply"] = "若标线穿过圆心、两端落在外缘，请选择这枚硬币的规格，或直接告诉我直径。"
    result["standard_choices"] = (prior if typed and prior else _manual_coin_choices(option, named or code))
    return True


def _bind_size(option, result, entry, turn):
    """A known size calibrates only its own support surface until the user approves a projection."""
    result.update(label=entry["label"], lookup_status="verified")
    if result.get("placement") == "different_surface":
        plane = result.get("plane") or {}
        plane = {key: plane[key] for key in ("inputs", "geometry") if key in plane}
        plane.update(reference_id=option["id"], measurement_line=option["measurement_line"],
                     confirmed=False, original_mm=entry["length_mm"], origin="standard", source=entry)
        if equivalent := orders.equivalent_reference_mm(entry["length_mm"], plane.get("geometry")):
            plane["equivalent_mm"] = equivalent
        result["plane"] = plane
        turn["reply"] = _plane_prompt(result, "", turn["message"], turn=turn)
    else:
        result["spec"] = entry
        turn["reply"] = "请核对标出的直径。"


def _answer_denomination(option, previous, payload, request_id, message):
    """The user has resolved the ambiguity on an already traced, single coin."""
    if (not previous.get("selection_revision") or previous["selection_revision"] != payload.get("selection_revision")
            or previous.get("source") != "deepseek" or previous.get("placement") not in ("same_surface", "different_surface")
            or previous.get("guidance", {}).get("reference_id") != option["id"]):
        raise orders.Rejected(409, "参照已更新，请重新点选。")
    code = _COIN_ANSWERS[message]
    sizes = standard_sizes.choices(code, option)
    result = dict(previous, selection_revision=request_id)
    for field in (*_DIMENSION_FIELDS, "denomination_pending"):
        result.pop(field, None)
    turn = dict(id=request_id, message=message, reference_id=option["id"], dialogue_id=previous.get("dialogue_id"))
    if not sizes:
        result["needs_clarification"] = True
        turn["reply"] = _catalog_hint(code) + ("标线没覆盖完整直径，请沿外缘调整两个端点。" if code
                                              else "可点选图中更清楚的参照，或补充这枚的面额。")
    elif len(sizes) == 1:
        _bind_size(option, result, sizes[0], turn)
    else:
        result.update(standard_choices=sizes, label="一元硬币直径")
        turn["reply"] = _size_prompt(result, "", previous, message)
    result.update(guidance=turn, chat_turns=[*previous.get("chat_turns", [])[-_HISTORY + 1:], turn])
    return result


def accept_standard(options, previous, payload, request_id):
    """Bind the choice to this reviewed diameter. Never accept a client-supplied length."""
    option = next((o for o in options if o["id"] == previous.get("reference_id")), None)
    if (not option or previous.get("source") != "deepseek" or previous.get("placement") not in ("same_surface", "different_surface")
            or not previous.get("selection_revision") or previous["selection_revision"] != payload.get("selection_revision")
            or previous.get("needs_confirmation") or previous.get("needs_clarification")):
        raise orders.Rejected(409, "标线已更新，请重新核对。")
    code = payload.get("standard_code")
    entry = next((x for x in previous.get("standard_choices", []) if x["code"] == code), None)
    manual = bool(entry and entry.get("manual") and _manual_coin(option, previous)
                  and entry in _manual_coin_choices(option, code))
    if (not entry or (not manual and entry not in standard_sizes.choices(code, option))
            or set(payload) - {"standard_code", "mode", "capture_token", "selection_revision", "request_id", "cloud_consent"}):
        raise orders.Rejected(422, "请核对这枚硬币的版别。")
    turn = {"id": request_id, "message": entry["label"], "reply": "请核对标出的直径。",
            "reference_id": option["id"], "dialogue_id": previous.get("dialogue_id")}
    result = dict(previous, selection_revision=request_id,
                  guidance=turn, chat_turns=[*previous.get("chat_turns", [])[-_HISTORY + 1:], turn])
    if manual:
        result.update(measured_length_mm=entry["length_mm"], label=entry["label"] + "直径")
        turn["reply"] = "已按你选择的直径填写。请核对手画标线的两端是否在硬币外缘。"
    else:
        _bind_size(option, result, entry, turn)
    result.pop("standard_choices", None)
    return result


def _alternative(jpeg, pending, options, rejected, request_id):
    """Look once outside the rejected object, without sending its chat or measurements."""
    guide = rejected.get("guidance", {})
    current = rejected.get("reference_id")
    exclude = {}
    if label := rejected.get("label") or guide.get("preview_label"):
        exclude["label"] = label
    if region := guide.get("preview_region"):
        exclude["region"] = region
    clean = [o for o in current_options(options, None) if o["id"] != current]
    old = next((o for o in options if o["id"] == current), None)
    if old:
        exclude["line"] = [[round(x / pending["image_width"], 4), round(y / pending["image_height"], 4)]
                           for x, y in old["measurement_line"]]
    result, recovered = chat(jpeg, pending, clean, {}, {}, request_id, guided=True, exclude=exclude)
    if result.get("placement") != "same_surface" or not result.get("reference_id"):
        return None
    candidate = recovered or next((o for o in clean if o["id"] == result["reference_id"]), None)
    if not candidate:
        return None
    # The model can rediscover the same edge with a new identifier, even in reverse.
    if old:
        line = old["measurement_line"]
        ends = candidate["measurement_line"]
        if min(max(math.dist(a, b) for a, b in zip(line, pair)) for pair in (ends, ends[::-1])) <= max(
                4, .07 * math.dist(*line)):
            return None
    if region and all(region[0] <= x / pending["image_width"] <= region[2] and
                      region[1] <= y / pending["image_height"] <= region[3]
                      for x, y in candidate["measurement_line"]):
        return None
    result["needs_confirmation"] = True
    reason = "原参照和水果有高低差。" if rejected.get("placement") == "different_surface" else ""
    result["guidance"]["reply"] = f"{reason}换用图中标出的{result['label']}，可以吗？"
    result["guidance"]["alternative"] = True
    result["chat_turns"] = rejected.get("chat_turns", [])[-_HISTORY:]
    return result, recovered


def _span_failure(option, answer, previous=None, pending=None):
    """A plausible name cannot change the image coordinates represented by a candidate ID."""
    if not option:
        return None
    claim = answer
    if previous and previous.get("reference_id") == option["id"] and not answer.get("label"):
        claim = dict(answer, label=previous.get("label"))
    issue = standard_sizes.span_issue(option, claim)
    if issue:
        return issue
    if pending and (box := answer.get("selected_region")):
        # Check the proposed identity against the independently located object.
        # This coarse box only checks object association. Never derive endpoints
        # from it. The local pixel checks above remain authoritative for the span.
        ends = option["measurement_line"]
        span = math.dist(*ends)
        slack = max(4, span * .10, min(.22 * span, .02 * min(pending["image_width"], pending["image_height"])))
        bounds = [n * (size - 1) for n, size in zip(box, [pending["image_width"], pending["image_height"]] * 2)]
        if any(not (bounds[0]-slack <= x <= bounds[2]+slack and bounds[1]-slack <= y <= bounds[3]+slack)
               for x, y in ends):
            return "location"
    for choice in answer.get("scene_choices", []):
        if choice.get("id") == option["id"]:
            return standard_sizes.span_issue(option, choice)
    return None


def _request_redraw(jpeg, pending, options, answer, reason, turns, message, request_id):
    # No reference ID, old dimensions, alternate answers or automatic submission survive.
    if reason == "diameter":
        code = answer.get("standard_code")
        if not code and re.search(r"[一1]\s*元", answer.get("label", "")):
            code = "cny1"
        hint = _catalog_hint(code) if message and standard_sizes.lookup(code) else ""
        reply = hint + "没能核准完整直径。请穿过圆心，标出两侧外缘。"
    else:
        reply = "这条线和所选的边不匹配。请标出同一条边的两个端点。"
    turn = dict(id=request_id, dialogue_id=request_id, message=message, reply=reply, redraw_required=True)
    result = dict(guided=True, selection_revision=request_id, dialogue_id=request_id,
                  placement="unknown", needs_clarification=True, cloud_requested=True,
                  guidance=turn, chat_turns=[*turns, turn] if message else turns)
    available = [o for o in options if o["id"] != answer.get("reference_id")]
    choices = _scene_choices(jpeg, pending, available, answer, result)
    if choices:
        result["scene_choices"] = choices
    return result, None


@cloud.turn_budget()
def chat(jpeg, pending, options, previous, payload, request_id, *, guided=False,
         check_edited_line=False, exclude=None, edit_target=None):
    text = payload.get("message", "" if guided else None)
    if not isinstance(text, str) or len(text.strip()) > 240 or (text and not text.strip().isprintable()) or (not guided and not text):
        raise orders.Rejected(422, "请输入 1 到 240 字的参照问题。")
    message = dialogue.normalize_measurements(text.strip()) if guided else text.strip()
    if guided and not previous.get("guided"):
        previous = {}
    if guided and not check_edited_line:
        previous = dialogue.recover_interrupted(previous)
    clicked = payload.get("clicked_id") if guided else None
    if clicked is not None:
        target = next((c for c in previous.get("scene_choices", []) if c["id"] == clicked), None)
        if (not target or not previous.get("selection_revision") or
                payload.get("selection_revision") != previous["selection_revision"] or
                message or payload.get("find_another") or check_edited_line):
            raise orders.Rejected(409, "参照已更新，请重新点选。")
        # Start a clean conversation for this edge. No prior dimensions or placement assumptions.
        previous = {"guided": True, "reference_id": clicked, "chat_turns": previous.get("chat_turns", []),
                    "scene_choices": previous["scene_choices"]}
    if guided and payload.get("find_another") is True:
        revision = previous.get("selection_revision") or previous.get("guidance", {}).get("id")
        if not revision or payload.get("selection_revision") != revision:
            raise orders.Rejected(409, "参照已更新，请重新选择。")
        other = _alternative(jpeg, pending, options, previous, request_id)
        if other:
            return other
        return {
            "guided": True, "selection_revision": request_id, "placement": "unknown",
            "cloud_requested": True, "chat_turns": previous.get("chat_turns", [])[-_HISTORY:],
            "guidance": {"id": request_id, "message": "",
                         "reply": "没找到更合适的边。可以在照片上标出一条已知长度的边，或换张照片。"},
        }, None
    if guided and previous.get("needs_confirmation") and _AFFIRM_CHOICE.fullmatch(message):
        return accept_choice(options, previous, payload, request_id, message), None
    current_id = previous.get("reference_id") if guided else payload.get("reference_id") or previous.get("reference_id")
    by_id = {option["id"]: option for option in options}
    if current_id is not None and (not isinstance(current_id, str) or current_id not in by_id):
        raise orders.Rejected(409, "参照已更新，请重新选择。")
    turns = previous.get("chat_turns", [])[-_HISTORY + 1 if guided else -5:]
    model_turns = turns
    if guided:
        thread = previous.get("dialogue_id")
        model_turns = [{"message": turn["message"]} for turn in turns
                       if thread and turn.get("dialogue_id") == thread and turn.get("message")
                       and turn.get("reference_id") == current_id][-10:]
    length = _TYPED_LENGTH.fullmatch(message)
    if not guided and length and not current_id:
        raise orders.Rejected(422, "请先描述你想用的参照物，再输入它的长度。")
    if (guided and message and current_id and not check_edited_line
            and previous.get("guidance", {}).get("reference_id") == current_id):
        result = dict(previous)
        turn = dict(id=request_id, message=message, reference_id=current_id, dialogue_id=thread)
        same_table = (previous["guidance"].get("asking") == "same_surface"
                      and message in ("是的", "是", "在同一桌面", "在同一平面")
                      and _manual_coin(by_id[current_id], previous, "unknown"))
        if same_table:
            result["placement"] = "same_surface"
        if (_manual_coin(by_id[current_id], result)
                and _manual_coin_reply(by_id[current_id], result, turn, same_table=same_table)):
            if not previous.get("selection_revision") or payload.get("selection_revision") != previous["selection_revision"]:
                raise orders.Rejected(409, "标线已更新，请核对照片上当前的标线。")
            result.update(selection_revision=request_id, guidance=turn, chat_turns=[*turns, turn])
            return result, None
    if (guided and previous.get("denomination_pending") and current_id and message in _COIN_ANSWERS
            and message in previous.get("guidance", {}).get("choices", [])):
        return _answer_denomination(by_id[current_id], previous, payload, request_id, message), None
    bound_reply = (guided and current_id and not check_edited_line
                   and previous.get("placement") == "different_surface" and dialogue.short_answer(message))
    nearby = [by_id[current_id]] if clicked is not None or bound_reply else options[:12]
    if current_id and not any(item["id"] == current_id for item in nearby):
        nearby = [*nearby[:11], by_id[current_id]]
    width, height = pending["image_width"], pending["image_height"]
    def candidate(option):
        (left, top), (right, bottom) = option["measurement_line"]
        return {
            "id": option["id"], "object": "候选标线" if guided else option["label"], "edge": option["axis_label"],
            "line": [[round(left / width, 3), round(top / height, 3)],
                     [round(right / width, 3), round(bottom / height, 3)]],
            "whole_object": orders.whole_reference(option), "part_kind": option.get("part_kind"),
            "verified_diameter": standard_sizes.verified_span(option),
            "small_print": _small_print(option),
            "shopper_drawn": option.get("shopper_drawn") is True,
        }
    candidates = [candidate(option) for option in nearby]
    fruits = _reference_exclusions(pending)
    try:
        ordered = sorted(nearby, key=lambda option: option["id"] != current_id)
        crops = _crop_inputs(jpeg, ordered if guided else ordered[:8], details=check_edited_line,
                             fruits=fruits)
    except OSError:
        crops = []
    scene = None
    if guided:
        fruit_boxes = []
        for fruit in pending.get("detected_instances", []):
            box = fruit.get("box") or []
            if len(box) == 4:
                fruit_boxes.append([round(value / span, 3) for value, span in zip(box, (width, height, width, height))])
        scene = _scene_preview(jpeg, fruits, guided=True)
        extra = {"exclude": exclude} if exclude is not None else {}
        if context := _dialogue(previous):
            extra["dialogue"] = context
        if edit_target:
            extra["dialogue"] = {"edit_target": edit_target}
        if clicked is not None:
            extra["dialogue"] = {"clicked_id": clicked, "clicked_label": target["label"]}
        answer = cloud.chat_reference(candidates, crops, current_id, model_turns, message, scene=scene, guided=True,
                                      check_edited_line=check_edited_line, fruit_boxes=fruit_boxes, **extra)
    else:
        answer = cloud.chat_reference(candidates, crops, current_id, turns, message) if candidates else None
        if payload.get("scene_consent") is True and (not answer or not answer["reference_id"]):
            scene = _scene_preview(jpeg, fruits)
            if scene:
                answer = cloud.chat_reference(candidates, [], current_id, turns, message, scene=scene) or answer
    if not answer:
        raise orders.Rejected(503, "DeepSeek 暂时没有回复，请重试。")
    if clicked is not None and answer["reference_id"] != current_id:
        raise orders.Rejected(422, "所选参照的边缘不清晰，请重新标线。")
    if guided:
        selected = by_id.get(answer["reference_id"])
        issue = _span_failure(selected, answer, previous, pending)
        # Only an automatic first selection can be replaced. One retry with the
        # conflicting span removed, no prior assumptions or new shopper input.
        if issue and not (message or current_id or check_edited_line or exclude or previous):
            remaining = [c for c in candidates if c["id"] != selected["id"]]
            retry = cloud.chat_reference(
                remaining, [c for c in crops if c["id"] != selected["id"]], None, [], "",
                scene=scene, guided=True, fruit_boxes=fruit_boxes, dialogue={"rejected_span": issue})
            if retry and retry.get("reference_id") in {c["id"] for c in remaining}:
                replacement = by_id[retry["reference_id"]]
                if not _span_failure(replacement, retry, pending=pending):
                    choices = [c for c in retry.get("scene_choices", answer.get("scene_choices", []))
                               if c.get("id") != selected["id"]]
                    answer = dict(retry, scene_choices=choices)
                    issue = None
            elif retry and not retry.get("reference_id") and retry.get("region"):
                answer, issue = retry, None
        if issue:
            return _request_redraw(jpeg, pending, nearby, answer, issue, turns, message, request_id)
    known_plane = previous.get("plane", {})
    known = (_known_span(previous), known_plane.get("equivalent_mm"),
             *(v for v in known_plane.get("inputs", {}).values() if type(v) in (int, float)))
    natural_reply = _safe_reply(answer.get("reply"), known)
    contextual = guided and current_id and answer.get("keep_context") and not check_edited_line and message
    if contextual and not answer.get("reference_id"):
        answer = dict(answer, reference_id=current_id, label=previous.get("label"),
                      placement=previous.get("placement"))
    adds_depth = (guided and current_id and not check_edited_line and message
                  and previous.get("placement") == "different_surface"
                  and answer.get("reference_id") in ("", current_id) and not answer.get("region")
                  and (contextual or answer.get("placement") in (None, "unknown", "different_surface"))
                  and not re.search(r"换(?:一|成|用|个)|改用|不用|重新选", message)
                  and dialogue.facts(message, previous, answer))
    if bound_reply or adds_depth:
        # A short answer to a question about distance cannot replace the reference.
        answer = dict(answer, reference_id=current_id, placement="different_surface",
                      label=previous.get("label"), invalidate_size=False,
                      needs_confirmation=previous.get("needs_confirmation", False))
        if not answer.get("length_quote") and dialogue.pending_field(previous) == dialogue.SPAN and length:
            answer["length_quote"] = _LENGTH_MENTION.match(message)[0]
    elif (guided and message and previous.get("dialogue_id") and answer.get("keep_context")
          and not any(answer.get(k) for k in ("estimate_quote", "length_quote", "camera_quote", "gap_quote",
                                               "wants_lookup", "invalidate_size"))
          and not _ASK_LOOKUP.search(message) and not dialogue.facts(message, previous, answer) and natural_reply):
        turn = dict(id=request_id, message=message, reply=natural_reply,
                    reference_id=current_id, dialogue_id=previous["dialogue_id"])
        repeated = dialogue.question_field(natural_reply) if natural_reply.endswith(("?", "？")) else None
        if (known_plane.get("original_mm") and (repeated == dialogue.SPAN
                or repeated in known_plane.get("inputs", {}))):
            turn["reply"] = _plane_prompt(previous, "", message, previous, turn)
        elif field := dialogue.unanswered(previous, natural_reply):
            turn["asking"] = field
        if chips := _quick_replies(previous, turn, answer):
            turn["choices"] = chips
        return dict(previous, selection_revision=request_id, guidance=turn, chat_turns=[*turns, turn]), None
    scene_answer = answer
    # A refusal to provide more context never authorizes changing objects or losing a known size.
    if (guided and current_id and previous.get("placement") == "different_surface"
            and _CANNOT.fullmatch(message)):
        if answer["reference_id"] != current_id or answer.get("placement") != "different_surface":
            answer = {"reference_id": current_id, "placement": "different_surface", "reply": ""}
        answer = dict(answer, invalidate_size=False, needs_confirmation=previous.get("needs_confirmation", False))
    chosen_id = answer["reference_id"]
    chosen = next((option for option in nearby if option["id"] == chosen_id), None)
    result = dict(previous)
    turn = {"id": request_id, "message": message, "reply": answer["reply"]}
    wants_lookup = answer.get("wants_lookup") is True or bool(_ASK_LOOKUP.search(message))
    recovered = None
    if not chosen and answer.get("region"):
        if not check_edited_line and (not guided or answer.get("placement") != "different_surface"
                                      or (message and (answer.get("edge_line") or wants_lookup))):
            recovered = _recover_candidate(jpeg, pending, answer)
        if guided and recovered:
            checked = cloud.chat_reference([candidate(recovered)], _crop_inputs(jpeg, [recovered], details=True, fruits=fruits), None, [],
                                           message, scene=scene, guided=True, fruit_boxes=fruit_boxes,
                                           check_edited_line=True, **{k: v for k, v in extra.items() if k != "dialogue"})
            if (checked and checked["reference_id"] == recovered["id"]
                    and not _span_failure(recovered, checked, pending=pending)):
                if answer.get("edge_line") or answer.get("needs_confirmation"):
                    checked = dict(checked, needs_confirmation=True)
                answer = checked
                turn["reply"] = checked["reply"]
            else:
                recovered = None
        if recovered:
            chosen = recovered
            if not guided:
                turn["reply"] = "已框出" + recovered["label"] + "。请核对照片中的亮线。"
        else:
            turn.update(preview_region=answer["region"], preview_label=answer["label"])
    if chosen:
        result.pop("denomination_pending", None)
        turn["reference_id"] = chosen["id"]
        same = chosen["id"] == previous.get("reference_id")
        if not same or check_edited_line:
            for key in ("edge_accepted", "shopper_object", "standard_choices"):
                result.pop(key, None)
            if (result.get("spec") or {}).get("provider") == "nominal_standard":
                result.pop("spec")
        if not same or (guided and previous.get("placement") != "same_surface"):
            for key in (*_DIMENSION_FIELDS, "placement", "needs_confirmation"):
                result.pop(key, None)
        result.update(reference_id=chosen["id"], label=answer.get("label") or (previous.get("label") if same else None) or chosen["label"],
                      source="deepseek", cloud_requested=True, can_lookup=bool(_edge(chosen)), selection_revision=request_id)
        if guided:
            result.pop("plane", None)
            result["placement"] = answer.get("placement", "unknown")
            if not same or not thread or previous.get("placement") != result["placement"]:
                result["dialogue_id"] = request_id
        shared_support = not guided or result.get("placement") == "same_surface"
        if not shared_support:
            for key in _DIMENSION_FIELDS:
                result.pop(key, None)
            result.pop("needs_confirmation", None)
        brand, model = _identity(answer.get("brand")), _identity(answer.get("model"))
        if not guided and _edge(chosen) and brand and model and (brand, model) != (result.get("brand_hint"), result.get("model_hint")):
            result.update(brand_hint=brand, model_hint=model, spec=find_spec(chosen, brand, model), lookup_attempted=True)
        if guided:
            turn["reply"] = _safe_reply(turn["reply"], known if same else ())
            named = _named_object(message, answer, previous, same and not check_edited_line)
            if edit_target and answer.get("same_object") is True:
                named = edit_target["name"]
            if named:
                result["shopper_object"] = named
                if named not in result["label"] and not answer.get("standard_code"):
                    result["label"] = named + "标线"
                    turn["reply"] = ""
            if issue := standard_sizes.span_issue(chosen, result):
                return _request_redraw(jpeg, pending, nearby, answer, issue, turns, message, request_id)
            off_plane = result.get("placement") == "different_surface"
            code = answer.get("standard_code")
            if not code and "硬币" in result["label"]:
                unit = re.search(r"([一1五5])\s*([元角])", result["label"])
                if unit:
                    code = {"1元": "cny1", "一元": "cny1", "5角": "cny5j", "五角": "cny5j"}.get(
                        "".join(unit.groups()))
                    if "兰花" in result["label"] and "".join(unit.groups()) in ("1角", "一角"):
                        code = "cny1j"
            if code == "cny1j" and re.search(r"菊花\s*[1一]\s*角", result["label"] + " " + message):
                code = None
            prior_spec = previous.get("spec") or known_plane.get("source") or {}
            if same and not check_edited_line and not answer.get("invalidate_size") and (
                    prior_spec.get("provider") == "nominal_standard" and
                    (not code or bound_reply or code == "cny1" and prior_spec.get("code", "").startswith("cny1_"))):
                code = prior_spec["code"]
            sizes = standard_sizes.choices(code, chosen) if shared_support or off_plane else []
            peers = previous.get("scene_choices") or [
                dict(by_id[c["id"]], label=c["label"]) for c in scene_answer.get("scene_choices", [])
                if c["id"] in by_id]
            missing_diameter = ((shared_support or off_plane) and not sizes and code in (
                "cny1", "cny1_old", "cny1_new", "cny1j", "cny5j") and not answer.get("length_quote")
                and not result.get("measured_length_mm") and not (same and known_plane.get("origin") == "shopper"))
            uncertain_coin = (chosen.get("part_kind") == "diameter" and "硬币" in result["label"]
                              and not sizes and not missing_diameter and not answer.get("length_quote"))
            if ((shared_support or off_plane) and not message and not check_edited_line and
                    (_coin_conflict(dict(answer, standard_code=code or ""), chosen, peers) or uncertain_coin)):
                sizes = []
                result["denomination_pending"] = True
            if (len(sizes) > 1 and result.get("spec") in sizes and not answer.get("invalidate_size")):
                sizes = [result["spec"]]
            if shared_support:
                if sizes and not answer.get("length_quote") and not result.get("measured_length_mm"):
                    for key in _DIMENSION_FIELDS:
                        result.pop(key, None)
                    if len(sizes) == 1:
                        result.update(spec=sizes[0], label=sizes[0]["label"], lookup_status="verified")
                    else:
                        result["standard_choices"] = sizes
                elif not missing_diameter:
                    _lookup_guided(result, chosen, answer, wants_lookup)
                if answer.get("needs_clarification") is True and not (
                        len(sizes) == 2 and not result.get("measured_length_mm")):
                    result["needs_clarification"] = True
                else:
                    result.pop("needs_clarification", None)
            quote = answer.get("length_quote", "")
            length = _quoted_span(message, quote, previous)
            size = _manual_length(length) if shared_support else None
            if size:
                result.pop("standard_choices", None)
            wants_estimate = (message not in previous.get("guidance", {}).get("choices", [])
                              and _estimate_intent(message, answer, previous))
            if shared_support and size is None and _LENGTH_MENTION.search(message):
                # Do not silently substitute a previous size for a correction we couldn't verify.
                wants_estimate = False
                result["needs_clarification"] = True
                if not turn["reply"].endswith(("？", "?")):
                    turn["reply"] = "标线两端的实际长度是多少？"
            complete = wants_estimate and (size or (len(sizes) == 1 and result.get("spec")))
            unambiguous_pick = bool(sizes and not message and not check_edited_line and
                                    (clicked is not None or not previous.get("reference_id")) and not recovered)
            needs_confirmation = not unambiguous_pick and result.get("placement") != "different_surface" and (
                answer.get("needs_confirmation") is True or (result.get("needs_confirmation") is True and not complete)
                or (size is not None and not wants_estimate and (not same or not _SIMPLE_LENGTH_PREFIX.fullmatch(
                    message.replace(quote, "", 1).strip(" 。.!！")))))
            result["needs_confirmation"] = needs_confirmation
            if _manual_coin(chosen, result, "unknown") and (check_edited_line or message == "硬币"):
                result.update(needs_confirmation=False)
                turn.update(asking="same_surface", reply="硬币和水果放在同一平面上吗？",
                            choices=["是的", "有高低差", "不确定"])
            elif (_manual_coin(chosen, result) and (check_edited_line or message)
                  and _manual_coin_reply(chosen, result, turn, code)):
                turn.pop("estimate_requested", None)
            elif result.get("denomination_pending"):
                for key in _DIMENSION_FIELDS:
                    result.pop(key, None)
                result.update(label="硬币外径", needs_clarification=True, needs_confirmation=False)
                turn["reply"] = "已标出硬币外径。这枚硬币的面额是？"
            elif missing_diameter:
                # A catalog match can answer the shopper without accepting an unreliable pixel span.
                for key in _DIMENSION_FIELDS:
                    result.pop(key, None)
                result.update(needs_clarification=True, needs_confirmation=False)
                turn["reply"] = _catalog_hint(code) + "还没核准完整直径，请把标线的两端对准硬币外缘。"
            elif off_plane and len(sizes) > 1 and not length and not (same and known_plane.get("original_mm")):
                result.update(standard_choices=sizes, label="一元硬币直径", needs_confirmation=False)
                turn["reply"] = _size_prompt(result, "", previous, message)
            elif off_plane:
                result.pop("needs_confirmation", None)
                def recheck(original_mm, inputs):
                    target = chosen["id"]
                    review = cloud.chat_reference(
                        [candidate(chosen)], [c for c in crops if c["id"] == target], target, [], message,
                        scene=scene, guided=True, fruit_boxes=fruit_boxes,
                        dialogue={"projection_only": True, "label": result["label"],
                                  "prior_plane": {"original_mm": original_mm, "inputs": inputs}}) or {}
                    if review.get("reference_id") == target and review.get("placement") == "different_surface":
                        return review.get("plane_geometry")
                    return None
                if sizes and unambiguous_pick:
                    answer = dict(answer, needs_confirmation=False, needs_clarification=False)
                _different_level(result, chosen, answer, previous if same else {}, length, wants_lookup,
                                 turn, recheck, sizes[0] if len(sizes) == 1 else None)
            elif needs_confirmation:
                result["after_choice"] = _safe_reply(answer.get("after_choice"))
                if size is not None:
                    result["proposed_length_mm"] = size
                if (answer.get("needs_confirmation") is not True or not turn["reply"].endswith(("？", "?"))
                        or "还是" in turn["reply"]):
                    turn["reply"] = "您说的是照片上标出的这条边吗？"
            else:
                result.pop("proposed_length_mm", None)
                result.pop("after_choice", None)
                if size is not None:
                    result["measured_length_mm"] = size
                turn["reply"] = _size_prompt(result, _followup(result, turn["reply"]), previous, message)
                if (wants_estimate and shared_support and not result.get("needs_clarification") and
                        (size or result.get("spec") or result.get("component_spec") or result.get("measured_length_mm"))):
                    turn["estimate_requested"] = True
                    turn["reply"] = "按这条标线和已核对的尺寸估重。"
        elif current_id == chosen["id"]:
            size = _manual_length(length)
            if size is not None:
                turn["length_mm"] = size
    elif guided:
        result = {"placement": answer.get("placement", "unknown"),
                  "dialogue_id": thread if thread and not current_id else request_id}
        turn["reply"] = _safe_reply(turn["reply"]) or "请在图上标出要用的参照边。"
        if answer.get("label"):
            turn["preview_label"] = answer["label"]
    if guided:
        turn["dialogue_id"] = result["dialogue_id"]
        if result.get("placement") == "different_surface" and not result.get("plane") and not turn["reply"]:
            turn["reply"] = _DIFFERENT_SUPPORT_REPLY
        result.update(guided=True, guidance=turn, cloud_requested=True, selection_revision=request_id)
        if not check_edited_line and not previous.get("scene_choices") and exclude is None:
            choices = _scene_choices(jpeg, pending, nearby, scene_answer, result)
            if choices:
                result["scene_choices"] = choices
        elif previous.get("scene_choices"):
            result["scene_choices"] = previous["scene_choices"]
        if (chosen and chosen.get("part_kind") == "graduations" and chosen.get("ruler_mm")
                and result.get("placement") == "same_surface" and (clicked or not same) and not check_edited_line
                and not _LENGTH_MENTION.search(message) and not answer.get("invalidate_size")):
            _offer_ruler(result, chosen)
        if (not message and not check_edited_line and result.get("placement") == "same_surface" and
                any(c["id"] == result.get("reference_id") and "直尺" in c["label"] and c["label"].endswith("（待核对）")
                    for c in result.get("scene_choices", []))):
            result.update(label="直尺（待核对）", needs_confirmation=False)
            turn["reply"] = "还没核准整段刻度。请标出两条清晰的刻度，再告诉我它们的间距，或换个参照。"
        if chips := _quick_replies(result, turn, answer):
            turn["choices"] = chips
    result["chat_turns"] = [*turns, turn] if message else turns
    if (guided and clicked is None and not check_edited_line and exclude is None and result.get("placement") == "different_surface"
            and not result.get("standard_choices") and not result.get("denomination_pending")
            and not result.get("plane", {}).get("original_mm")
            and len(result.get("scene_choices", [])) < 2
            and not (message and wants_lookup)
            and (not chosen or (not message and not result.get("plane", {}).get("equivalent_mm")))):
        try:
            other = _alternative(jpeg, pending, options, result, request_id)
        except orders.Rejected as exc:
            if exc.status != 503:
                raise
            other = None
        if other:
            for field in ("scene_choices", "_extra_options"):
                if result.get(field):
                    other[0][field] = result[field]
            return other
    return result, recovered


def approximate(order, pending, option, payload):
    if payload.get("same_plane") is not True:
        raise orders.Rejected(422, "请先核对亮线和摆放平面。")
    if not orders.whole_reference(option):
        raise orders.Rejected(422, "画面只拍到局部，请实量亮线、重拍或无尺度试算。")
    bounds = payload.get("bounds_mm")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise orders.Rejected(422, "请提供亮线长度的大概范围。")
    low, high = (orders.finite_number(value, "大概尺寸（毫米）", 3000) for value in bounds)
    if low >= high or high / low > 2:
        raise orders.Rejected(422, "请提供从小到大的尺寸范围，最大值不能超过最小值的两倍。")
    nominal = (low + high) / 2
    drafts = [orders.confirm_reference(order, {
        "reference_id": option["id"], "capture_token": pending["capture_token"],
        "same_plane": True, "length_mm": size,
    })["draft"] for size in (low, nominal, high)]
    weights = [draft["prediction_g"] for draft in drafts]
    if not all(math.isfinite(value) for value in weights):
        raise orders.Rejected(422, "当前照片无法按这段假设尺寸试算。")
    return {"length_mm": nominal, "bounds_mm": [low, high], "prediction_g": round(weights[1], 2),
            "sensitivity_g": [round(min(weights), 2), round(max(weights), 2)],
            "density_g_ml": drafts[1]["density"]["value_g_ml"]}
