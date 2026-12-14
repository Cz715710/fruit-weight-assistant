"""Local OCR hints for a receipt or scale. Reading a hint never verifies an order."""
import io
import re
import unicodedata
from decimal import Decimal


UNIT = r"(?:千克|公斤|克|kgs?|g)(?![a-z])"
NUMBER = r"(?:[0-9]{1,7}(?:\.[0-9]{1,5})?|\.[0-9]{1,5})"
VALUE = re.compile(r"(?P<num>" + NUMBER + r")\s*(?P<unit>" + UNIT + r")", re.I)
FIELD = re.compile(
    r"(?P<net>净重(?:量)?|淨重(?:量)?|\bnet(?:\s+(?:weight|wt))?\.?)"
    r"|(?P<gross>毛重(?:量)?|\bgross(?:\s+(?:weight|wt))?\.?)"
    r"|(?P<tare>皮重(?:量)?|\btare(?:\s+(?:weight|wt))?\.?)"
    r"|(?P<weight>重量|称重|秤重|读数|\bweight\b)", re.I)
LABEL_VALUE = re.compile(r"^\s*[:=]?\s*(" + NUMBER + r")\s*(" + UNIT + r")", re.I)
UNIT_FIRST = re.compile(r"^\s*[(\[]?\s*(" + UNIT + r")\s*[)\]]?\s*[:=]?\s*(" + NUMBER + r")(?![\d.,])", re.I)
PACK = re.compile(r"净含量|淨含量|包装规格|规格|包装|袋装|礼盒装|标称|净容量|每包|每袋|每盒|定量装|\bnet\s+contents?\b", re.I)
PACK_SUFFIX = re.compile(r"^\s*(?:装|[×x*]\s*\d|/\s*(?:袋|盒|包|箱|份|瓶|kg|g)|每)")
PRICE_ONLY = re.compile(r"^(?:单价|价格|金额|总价|合计金额|应付|实付|找零|price\b|total\s+price\b)", re.I)
PRICE_START = re.compile(r"(?:单价|金额|应付|小计|总价|合计金额|unit\s+price|amount)", re.I)
BARE_NUM = re.compile(r"^" + NUMBER + r"$")
MAX_G = Decimal("100000")
FRUIT_TERMS = {
    "apple": re.compile(r"苹果|紅蘋果|蘋果|红富士|紅富士|嘎拉|嘎啦|国光|\bapples?\b"),
    "orange": re.compile(r"甜橙|鲜橙|鮮橙|脐橙|臍橙|橙子|\boranges?\b"),
}


def normalized(line):
    value = unicodedata.normalize("NFKC", line).strip().lower()
    return value.replace("凈", "净").replace("淨", "净")


def grams(number, unit, allow_zero=False):
    value = Decimal(number) * (1 if unit in {"克", "g"} else 1000)
    return float(value) if (0 <= value <= MAX_G and (allow_zero or value > 0)) else None


def field_value(text, key):
    text = PRICE_START.split(text, maxsplit=1)[0]
    matched = LABEL_VALUE.match(text)
    if matched:
        amount, unit = matched.groups()
    else:
        matched = UNIT_FIRST.match(text)
        if not matched:
            return None
        unit, amount = matched.groups()
    tail = text[matched.end():].lstrip()
    # A second weight in this field, mismatched unit, package multiplier, or
    # price denominator cannot safely be assigned to this label.
    if PACK_SUFFIX.match(tail) or VALUE.search(tail) or tail.startswith(("/", "%", "元/", "元每")):
        return None
    return grams(amount, unit, allow_zero=key == "tare")


def candidate(kind, indices, raw, **values):
    indices = sorted(set(indices))
    return dict(kind=kind, source_text="\n".join(raw[i] for i in indices),
                line_index=indices[0] + 1, line_indices=[i+1 for i in indices],
                requires_confirmation=True, **values)


def joined_value(lines, pos, text, key):
    """Allow an OCR line break between a label and a self-contained reading."""
    if pos + 1 >= len(lines) or not re.fullmatch(r"\s*[:=]?\s*(?:[(\[]?\s*" + UNIT + r"\s*[)\]]?)?\s*[:=]?\s*", text, re.I):
        return None, []
    following = lines[pos+1]
    if VALUE.fullmatch(following) or BARE_NUM.fullmatch(following):
        value = field_value(text + " " + following, key)
        if value is not None:
            return value, [pos+1]
        if BARE_NUM.fullmatch(following) and pos+2 < len(lines) and re.fullmatch(UNIT, lines[pos+2], re.I):
            return field_value(text + " " + following + " " + lines[pos+2], key), [pos+1,pos+2]
    return None, []


def item_reading(line):
    # A receipt item, unlike a labelled NET field, might describe only one item.
    # Keep that scope explicit even when it is the sole item on the slip.
    if PRICE_ONLY.match(line):
        return None
    line = PRICE_START.split(line, maxsplit=1)[0]
    if re.search(r"[/每]\s*(?:" + NUMBER + r"\s*)?" + UNIT, line):
        return None
    match = VALUE.search(line)
    if not match or VALUE.search(line, match.end()) or PACK_SUFFIX.match(line[match.end():]):
        return None
    prefix = line[:match.start()]
    if not prefix.strip() or not re.search(r"[a-z\u3400-\u9fff]", prefix) or re.search(r"[¥￥$]|单价|金额|规格|含量", prefix):
        return None
    # A quantity attached to the product name is often its printed pack size.
    if not (prefix[-1].isspace() or prefix.endswith(":")):
        return None
    return grams(match.group("num"), match.group("unit"))


def parse_lines(lines, kind):
    """Return one-based OCR line locators. Never inspect an existing predicted weight."""
    if kind == "scale_screen":
        kind = "scale"
    if kind not in ("receipt", "scale"):
        raise ValueError("kind 必须是 receipt 或 scale")
    raw = list(lines)
    if not all(isinstance(line, str) for line in raw):
        raise ValueError("OCR 行必须为文字")
    texts = [normalized(line) for line in raw]
    hints, matched_fields, used = [], [], set()
    for pos, line in enumerate(texts):
        if pos in used or PACK.search(line) or PRICE_ONLY.match(line):
            continue
        names = list(FIELD.finditer(line))
        if names:
            for index, name in enumerate(names):
                key = name.lastgroup
                end = names[index+1].start() if index+1 < len(names) else len(line)
                text = line[name.end():end]
                value = field_value(text, key)
                refs = [pos]
                if value is None and len(names) == 1:
                    value, more = joined_value(texts, pos, text, key)
                    if value is not None:
                        refs.extend(more)
                        used.update(more)
                if value is not None:
                    matched_fields.append((key, value, refs))
            continue
        if kind == "scale":
            match = VALUE.fullmatch(line)
            ref = [pos]
            if not match and BARE_NUM.fullmatch(line) and pos+1<len(texts) and re.fullmatch(UNIT, texts[pos+1], re.I):
                match = VALUE.fullmatch(line + " " + texts[pos+1])
                ref.append(pos+1)
            if match:
                value = grams(match.group("num"), match.group("unit"))
                if value is not None:
                    hints.append(candidate("scale_reading", ref, raw, weight_g=value))
        else:
            value = item_reading(line)
            if value is not None:
                hints.append(candidate("receipt_item", [pos], raw, weight_g=value))

    fields = {key: [(value, refs) for role, value, refs in matched_fields if role == key]
              for key in ("net", "gross", "tare", "weight")}
    for key in ("net", "weight"):
        for value, refs in fields[key]:
            data = {"weight_g": value}
            if key == "net":
                data["net_g"] = value
            hints.append(candidate("explicit_net" if key == "net" else "labelled_weight", refs, raw, **data))
    conflict = len(fields["gross"]) > 1 or len(fields["tare"]) > 1
    if len(fields["gross"]) == len(fields["tare"]) == 1:
        gross, gi = fields["gross"][0]
        tare, ti = fields["tare"][0]
        # Never combine fields from unrelated rows/items that happen to share
        # one receipt. A single pair must be on the same or adjacent OCR rows.
        nearby = min(abs(i-j) for i in gi for j in ti) <= 1
        if nearby and gross > tare:
            net = float(Decimal(str(gross)) - Decimal(str(tare)))
            hints.append(candidate("gross_minus_tare", gi+ti, raw, gross_g=gross, tare_g=tare, net_g=net, weight_g=net))
            conflict = any(abs(value-net) > .01 for value, _ in fields["net"])
        else:
            conflict = True
    elif kind == "scale" and len(fields["gross"]) == 1 and not fields["tare"]:
        gross, refs = fields["gross"][0]
        hints.append(candidate("explicit_gross", refs, raw, weight_g=gross, gross_g=gross))
    hints.sort(key=lambda row: row["line_index"])
    for index, hint in enumerate(hints, 1):
        hint["id"] = "reading-" + str(index)
    # Consistent printed net and gross/tare may describe the same reading.
    # Identical weights on two merchandise lines still represent two items.
    same_order_reading = (len(hints)==2 and {r["kind"] for r in hints}=={"explicit_net","gross_minus_tare"}
                          and not conflict)
    status = "ambiguous" if conflict or (len(hints)>1 and not same_order_reading) else ("candidates" if hints else "no_candidates")
    return {"status":status, "kind":kind, "candidates":hints, "raw_lines":raw,
            "requires_confirmation":True}


def rank_receipt_candidates(candidates, species):
    if species not in FRUIT_TERMS:
        return candidates
    ranked = []
    for item in candidates:
        if item["kind"] == "receipt_item":
            text = normalized(item["source_text"])
            labels = {kind for kind, terms in FRUIT_TERMS.items() if terms.search(text)}
            match = "exact_category" if labels == {species} else "conflict" if labels else "unknown"
            item = dict(item, order_item_match=match)
        ranked.append(item)
    return sorted(ranked, key=lambda item: {"exact_category": 0, "conflict": 2}.get(item.get("order_item_match"), 1))


def inspect_jpeg(data, kind):
    """Run locally configured PP-OCRv5 on a bounded JPEG. No external services."""
    empty = parse_lines([], kind)
    try:
        from PIL import Image, ImageOps
        import numpy as np
    except ImportError:
        return dict(empty, status="unavailable", ocr_status="unavailable")
    try:
        with Image.open(io.BytesIO(data)) as photo:
            if photo.format != "JPEG" or photo.width * photo.height > 24000000:
                return dict(empty, status="invalid_image", ocr_status="not_run")
            rgb = ImageOps.exif_transpose(photo).convert("RGB")
            image = np.asarray(rgb)[:, :, ::-1].copy()
    except (OSError, TypeError, ValueError, Image.DecompressionBombError):
        return dict(empty, status="invalid_image", ocr_status="not_run")
    from reference_clues import read_text
    result = read_text(image)
    state = result.get("status", "unavailable")
    if state != "ok":
        return dict(empty, status=state, ocr_status=state)
    parsed = dict(parse_lines(result["lines"], kind), ocr_status="ok")
    if "detections" in result:
        parsed.update(ocr_engine=result["engine"], ocr_detections=result["detections"])
    return parsed
