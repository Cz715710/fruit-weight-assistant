"""Keep short answers bound to the question and the physical span that prompted them."""
import re
import unicodedata


def normalize_measurements(text):
    text = re.sub(r"[０-９ｃｍＣＭ．]", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    return re.sub(r"(?<=\d)[。点]\s*(?=\d{1,3}\s*(?:mm|cm|毫米|厘米|公分))", ".", text, flags=re.I)


DISTANCE = "camera_distance_mm"
GAP = "gap_mm"
SPAN = "original_mm"
_CAMERA = re.compile(r"镜头|拍摄距离|拍照距离|相机|拍照时|距(?:离)?(?:手机|参照|标线|桌面)")
_GAP = re.compile(r"高低差|高度差|高差|高出|低了|高了|垫高|厚度|相差|高多少|高几|低多少|高约|比.{0,36}[高低]")
_SPAN = re.compile(r"实测|实际长度|原长|标线|直径|外径|长边|短边|这条边|外宽|参照物的长度|机身长")
_NUMBER = re.compile(r"(?<![\d.])(\d{1,4}(?:\.\d{1,3})?)\s*(厘米|公分|毫米|cm|mm)", re.I)
_BARE = re.compile(r"(?:大约|大概|约|差不多|是|有)?\s*" + _NUMBER.pattern + r"\s*(?:左右)?(?:吧)?[。!！.]?", re.I)
_DIRECTIONS = {"水果这边高": "fruit_closer", "参照物这边高": "reference_closer"}
_ANGLE = {"从正上方拍的": True, "斜着拍的": False}
_FRUIT_SIDE = re.compile(r"(?:水果|果子|果实|苹果|草莓|橘子|桔子|柑橘|橙子?)"
                         r"(?:这边|那边|底部|底面|所在的?平面|放置的?平面|的?承托面|的?支撑面)?")


def _height_direction(prefix):
    """Compare a named fruit support to a freely named reference, in either word order."""
    comparison = re.fullmatch(r"([^比]{1,36})比([^比]{1,36}?)(?:更|要)?([高低])(?:出|了|大约|大概|约|一点)?",
                               re.sub(r"\s+", "", prefix))
    if not comparison or re.search(r"不|没|还是|或|可能|顶部|顶端|顶点", prefix):
        return None
    left, right, relation = comparison.groups()
    fruit_left = bool(_FRUIT_SIDE.search(left))
    fruit_right = bool(_FRUIT_SIDE.search(right))
    if fruit_left == fruit_right:
        return None
    return "fruit_closer" if fruit_left == (relation == "高") else "reference_closer"


def question_field(reply):
    question = re.split(r"[。！!；;]", (reply or "").strip("。！!"))[-1]
    if re.search(r"哪边更高|哪边高|哪个更靠近|哪边离镜头更近", question):
        return "direction"
    if re.search(r"正上方|俯拍|斜拍|斜着拍", question) and not re.search("多远|距离", question):
        return "overhead"
    if _CAMERA.search(question) and re.search(r"多远|距离|多少|几[厘毫]|多高", question):
        return DISTANCE
    if _GAP.search(question):
        return GAP
    if _SPAN.search(question) or re.search(r"多长|长度|尺寸|有多宽", question):
        return SPAN
    return None


def pending_field(previous):
    guide = previous.get("guidance", {})
    return guide.get("asking") or question_field(guide.get("reply"))


def short_answer(message):
    return bool(_BARE.fullmatch(message) or message in _DIRECTIONS or message in _ANGLE)


def measurement_field(prefix):
    """Classify a measurement by the words immediately introducing it."""
    if "比" in prefix and _height_direction(prefix):
        return GAP
    if _CAMERA.search(prefix):
        return DISTANCE
    if _GAP.search(prefix):
        return GAP
    if _SPAN.search(prefix) or re.search(r"(?:长度|长|宽)(?:为|是|有)?\s*$", prefix):
        return SPAN
    return None


def separate_measurements(message):
    """Recover omitted pauses in dictation only when each number has its own distinct role."""
    def separate(match):
        clause = match[0]
        numbers = list(_NUMBER.finditer(clause))
        if len(numbers) not in (2, 3) or re.search(r"不是|不对|假设|如果|可能|还是|或者|[?？~～\-]", clause):
            return clause
        fields, parts, start = set(), [], 0
        for number in numbers:
            role = measurement_field(clause[start:number.start()])
            if not role or role in fields:
                return clause
            fields.add(role)
            parts.append(clause[start:number.end()])
            start = number.end()
        return "，".join(parts) + clause[start:]
    return re.sub(r"[^，,；;。！!]+", separate, message)


def unanswered(previous, reply):
    """An explanation mentioning an old length is not a new request for it."""
    plane = previous.get("plane") or {}
    if reply.endswith(("?", "？")):
        field = question_field(reply)
        if field and field not in plane.get("inputs", {}) and not (field == SPAN and plane.get(SPAN)):
            return field
    return pending_field(previous)


def facts(message, previous, answer=None):
    """Keep explicit shooting measurements separate from physical reference lengths."""
    values = {}
    if message in _DIRECTIONS:
        values["direction"] = _DIRECTIONS[message]
    if message in _ANGLE:
        values["overhead"] = _ANGLE[message]
    field = pending_field(previous)
    for clause in re.split(r"[，,；;。！!]", separate_measurements(message)):
        matches = list(_NUMBER.finditer(clause))
        if re.search(r"不是|不对|取消|假设|如果|可能|还是|或者|吗|[?？~～]|(?<![a-zA-Z])-\s*\d|[0-9]\s*(?:至|到)", clause):
            continue
        if not matches and (direction := _height_direction(clause)):
            values["direction"] = direction
        if len(matches) != 1:
            continue
        number = matches[0]
        value = float(number[1]) * (10 if number[2].lower() in ("cm", "厘米", "公分") else 1)
        before = clause[:number.start()]
        target = measurement_field(before) or measurement_field(clause[number.end():])
        if not target and _BARE.fullmatch(message):
            target = field
        # The model can interpret free-form descriptions; only verbatim, unique spans supply numbers.
        if not target and answer and message.count(number[0]) == 1:
            roles = [role for role, key in ((DISTANCE, "camera_quote"), (GAP, "gap_quote"))
                     if answer.get(key) == number[0]]
            if len(roles) == 1:
                target = roles[0]
        if target == DISTANCE and 100 <= value <= 3000 or target == GAP and 0 < value <= 600:
            values[target] = value
            if target == GAP and (direction := _height_direction(before)):
                values["direction"] = direction
    return values


def current_exchange(previous):
    thread, current = previous.get("dialogue_id"), previous.get("reference_id")
    return [t for t in previous.get("chat_turns", []) if thread and t.get("dialogue_id") == thread
            and t.get("reference_id") == current][-10:]


def recover_interrupted(previous):
    """Recover an old, unanswered distance turn only within the same unedited conversation."""
    plane = previous.get("plane") or {}
    if (previous.get("placement") != "different_surface" or not plane or plane.get("original_mm")
            or plane.get("inputs") or previous.get("needs_confirmation")
            or plane.get("reference_id") != previous.get("reference_id")):
        return previous
    turns = current_exchange(previous)
    if len(turns) < 3 or turns[-1].get("id") != previous.get("guidance", {}).get("id"):
        return previous
    before, measured, distance = turns[-3:]
    if [question_field(t.get("reply")) for t in (before, measured, distance)] != [SPAN, DISTANCE, SPAN]:
        return previous
    span = _NUMBER.fullmatch(normalize_measurements(measured.get("message", "")))
    camera = facts(normalize_measurements(distance.get("message", "")), {"guidance": measured})
    if not span or DISTANCE not in camera:
        return previous
    mm = float(span[1]) * (10 if span[2].lower() in ("cm", "厘米", "公分") else 1)
    if not 0 < mm <= 3000:
        return previous
    return dict(previous, plane=dict(plane, original_mm=mm, origin="shopper", inputs=camera),
                guidance=dict(previous["guidance"], asking=GAP))


def followup(plane, question, previous, turn, asking=None, *, updating=False):
    """Preserve free-form replies, including interruptions; repair missing or circular questions."""
    fields = plane.get("inputs", {})
    needed = [key for key in (DISTANCE, GAP, "direction", "overhead") if key not in fields]
    proposed = asking or question_field(question)
    last = previous.get("guidance", {}).get("reply")
    if (question and question != last and (not proposed or proposed in needed)
            and not re.search("型号|品牌|标线长度|换一个|实际长度|多长|无法使用|不能直接|需换算", question)
            and (question.endswith(("?", "？")) or (not proposed and not updating))):
        if proposed:
            turn["asking"] = proposed
        return question
    if fields.get("overhead") is False or (DISTANCE in fields and GAP in fields and fields[GAP] > .2 * fields[DISTANCE]):
        return "这个角度或高低差会让换算偏差太大。换个与水果同高的参照，或从正上方重拍。"
    if not needed:
        return "已有的尺寸还不足以可靠换算。可以换个同高的参照，或把两样东西并排重拍。"
    key = turn["asking"] = needed[0]
    if key == "direction":
        turn["choices"] = [*_DIRECTIONS, "不确定"]
    elif key == "overhead":
        turn["choices"] = [*_ANGLE, "不确定"]
    return {
        DISTANCE: "拍照时，镜头离标出的参照物大约多远？",
        GAP: "水果放置的平面和标线大约相差多高？",
        "direction": "水果放置的平面和标线，哪边更高？",
        "overhead": "这张照片是从正上方拍的吗？",
    }[key]
