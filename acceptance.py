"""v1.3 B09/B10 离线验收：共形上下界、精确误报上界与跨市场冻结评分。

只使用 Python 标准库。输入由调用方提供，输出为可追溯 JSON；本工具不访问现场
数据库，也不把练习、合成或公开受控样本当作独立现场真值。
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "v1.3-b09-b10-acceptance-2"
METHOD_VERSION = "acceptance-v1.3-additive"
DEFAULT_ALPHA = 0.05
DEFAULT_CONFIDENCE = 0.95
DEFAULT_MIN_NORMAL = 59
DEFAULT_MAX_UPPER = 0.05
DEFAULT_SHORTAGE_TIER = 0.20
TARGET_SHORTAGE_RECALL = 0.80
PILOT_NORMAL = 8

INDEPENDENT_SOURCES = frozenset({
    "independent",
    "independent_field",
    "field_independent",
    "real_independent",
    "field",
})
PRACTICE_SOURCES = frozenset({"practice", "synthetic", "demo", "exercise"})
TRUTH_FIELDS = ("truth_g", "gross_g", "tare_g", "net_g", "net_weight_g")

LIMITATIONS = (
    "本工具只做离线逻辑验收；预测、校准组和真值均由调用方提供。",
    "没有预先登记的独立正常交易和独立去皮真值时，pass_logic 不能声明现场验收。",
    "共形覆盖依赖校准组可交换假设；本工具不能证明该假设成立。",
    "Clopper-Pearson 只适用于独立正常交易；同批相关订单不得直接套用精确二项公式。",
)


class AcceptanceError(ValueError):
    """输入或参数不满足验收工具契约。"""


def _as_number(value, label, positive=False):
    if isinstance(value, bool):
        raise AcceptanceError(label + " 不能是布尔值")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AcceptanceError(label + " 应为有效数字")
    if not math.isfinite(number):
        raise AcceptanceError(label + " 必须是有限数字")
    if positive and number <= 0:
        raise AcceptanceError(label + " 必须大于零")
    return number


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0", ""):
            return False
    raise AcceptanceError("布尔字段取值无效：" + repr(value))


def _text(value):
    return "" if value is None else str(value).strip()


def _normalise_source(value):
    return _text(value).lower().replace("-", "_").replace(" ", "_")


def _source_class(value):
    source = _normalise_source(value)
    if not source:
        return "missing"
    if source in INDEPENDENT_SOURCES:
        return "independent"
    if source in PRACTICE_SOURCES:
        return "practice"
    return "other"


def _uniq(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_time(value, label):
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceError(label + " 必须是 ISO-8601 时间")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise AcceptanceError(label + " 必须是 ISO-8601 时间")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(role, path):
    location = Path(path)
    return {
        "role": role,
        "path": str(location.resolve()),
        "bytes": location.stat().st_size,
        "sha256": sha256_file(location),
    }


def _read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        try:
            return json.load(stream)
        except json.JSONDecodeError as exc:
            raise AcceptanceError("JSON 解析失败：" + str(exc))


def _write_json(path, data):
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    temporary = location.with_name(location.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, location)


def _normalize_predictions(rows):
    if not isinstance(rows, list) or not rows:
        raise AcceptanceError("预测记录必须是非空数组")
    seen = set()
    result = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise AcceptanceError("第 " + str(index) + " 条预测记录不是对象")
        order_id = _text(row.get("order_id"))
        if not order_id:
            raise AcceptanceError("第 " + str(index) + " 条预测记录缺少 order_id")
        if order_id in seen:
            raise AcceptanceError("order_id 重复：" + order_id)
        seen.add(order_id)
        record = dict(row)
        record["order_id"] = order_id
        record["predicted_g"] = _as_number(row.get("predicted_g"), order_id + " 的 predicted_g", True)
        role = _text(row.get("role", "test")).lower() or "test"
        if role not in ("calibration", "test"):
            raise AcceptanceError(order_id + " 的 role 只能是 calibration 或 test")
        record["role"] = role
        record["market"] = _text(row.get("market"))
        record["batch_id"] = _text(row.get("batch_id"))
        record["calibration_group"] = _text(
            row.get("calibration_group", row.get("group_id", row.get("group"))))
        result.append(record)
    return result


def _normalize_truth(rows, default_source=None):
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise AcceptanceError("真值记录必须是数组")
    result = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise AcceptanceError("第 " + str(index) + " 条真值记录不是对象")
        order_id = _text(row.get("order_id"))
        if not order_id:
            raise AcceptanceError("第 " + str(index) + " 条真值记录缺少 order_id")
        record = dict(row)
        record["order_id"] = order_id
        record["truth_g"] = _as_number(row.get("truth_g"), order_id + " 的 truth_g", True)
        record["truth_source"] = _normalise_source(
            row.get("truth_source", default_source))
        result.append(record)
    return result


def _truth_fields_present(record):
    for field in TRUTH_FIELDS:
        if field in record and record[field] not in (None, ""):
            return True
    return False


def _predictions_digest(predictions):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "predictions": sorted(predictions, key=lambda row: row["order_id"]),
    }
    return sha256_text(canonical_json(payload))


def _attach_truth(predictions, truth_rows):
    truth_map = {}
    duplicates = []
    for row in truth_rows:
        order_id = row["order_id"]
        if order_id in truth_map:
            duplicates.append(order_id)
            continue
        truth_map[order_id] = row
    prediction_ids = {row["order_id"] for row in predictions}
    unknown = sorted(set(truth_map) - prediction_ids)
    joined = []
    for row in predictions:
        record = dict(row)
        truth = truth_map.get(row["order_id"])
        if truth is None:
            record["truth_g"] = None
            record["truth_source"] = ""
        else:
            record["truth_g"] = truth["truth_g"]
            record["truth_source"] = truth.get("truth_source", "")
            record["transaction_label"] = _text(truth.get("transaction_label")).lower()
        joined.append(record)
    return joined, unknown, sorted(set(duplicates))


def freeze_predictions(predictions, frozen_at=None):
    records = _normalize_predictions(predictions)
    leaked = [row["order_id"] for row in records if _truth_fields_present(row)]
    if leaked:
        raise AcceptanceError("预测记录在冻结前已含真值字段：" + ",".join(leaked))
    moment = _parse_time(frozen_at, "frozen_at") if frozen_at else datetime.now(timezone.utc)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen",
        "frozen_at": moment.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "predictions_sha256": _predictions_digest(records),
        "order_ids": sorted(row["order_id"] for row in records),
        "order_count": len(records),
        "truth_fields_present": False,
        "note": "真值必须在 frozen_at 之后释放；评分前须重新核对预测摘要。",
    }


def verify_freeze(manifest, predictions, truth_rows=None, truth_released_at=None):
    reasons = []
    if not isinstance(manifest, dict):
        return {
            "status": "refused",
            "reasons": ["freeze_manifest_missing"],
            "frozen_at": None,
            "truth_released_at": None,
            "predictions_sha256": None,
            "expected_sha256": None,
        }
    if manifest.get("status") != "frozen":
        reasons.append("freeze_not_frozen")
    try:
        records = _normalize_predictions(predictions)
    except AcceptanceError as exc:
        reasons.append("predictions_invalid:" + str(exc))
        records = []
    if any(_truth_fields_present(row) for row in records):
        reasons.append("prediction_contains_truth_fields")
    actual_digest = _predictions_digest(records) if records else None
    expected_digest = manifest.get("predictions_sha256")
    if actual_digest is not None and actual_digest != expected_digest:
        reasons.append("predictions_changed_after_freeze")
    prediction_ids = sorted(row["order_id"] for row in records)
    if prediction_ids != manifest.get("order_ids"):
        reasons.append("freeze_order_ids_mismatch")
    frozen_at = None
    try:
        frozen_at = _parse_time(manifest.get("frozen_at"), "freeze.frozen_at")
    except AcceptanceError:
        reasons.append("freeze_frozen_at_invalid")
    released_at = None
    if truth_released_at:
        try:
            released_at = _parse_time(truth_released_at, "truth_released_at")
        except AcceptanceError:
            reasons.append("truth_released_at_invalid")
    else:
        reasons.append("truth_released_at_missing")
    if frozen_at is not None and released_at is not None and released_at <= frozen_at:
        reasons.append("truth_released_not_after_freeze")
    if truth_rows is not None:
        try:
            normalized_truth = _normalize_truth(truth_rows)
        except AcceptanceError as exc:
            reasons.append("truth_invalid:" + str(exc))
            normalized_truth = []
        truth_ids = [row["order_id"] for row in normalized_truth]
        if len(set(truth_ids)) != len(truth_ids):
            reasons.append("duplicate_truth_order_id")
        if set(truth_ids) - set(prediction_ids):
            reasons.append("truth_for_unfrozen_order")
    return {
        "status": "verified" if not reasons else "refused",
        "reasons": _uniq(reasons),
        "frozen_at": None if frozen_at is None else frozen_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "truth_released_at": None if released_at is None else released_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "predictions_sha256": actual_digest,
        "expected_sha256": expected_digest,
    }


def _order_statistic(group_count, alpha):
    return int(math.ceil(round((group_count + 1) * (1.0 - alpha), 12)))


def minimum_conformal_groups(alpha=DEFAULT_ALPHA):
    alpha = _as_number(alpha, "alpha")
    if not 0 < alpha < 1:
        raise AcceptanceError("alpha 应在 0 和 1 之间")
    for count in range(1, 1000000):
        if _order_statistic(count, alpha) <= count:
            return count
    raise AcceptanceError("alpha 过小，无法在合理组数内形成有限顺位")


def _signed_log_ratio(record):
    if record.get("log_ratio") is not None:
        return _as_number(record.get("log_ratio"), "log_ratio")
    predicted = _as_number(record.get("predicted_g"), "predicted_g", True)
    truth = _as_number(record.get("truth_g"), "truth_g", True)
    return math.log(truth / predicted)


def conformal_bounds(calibration, predicted_g=None, alpha=DEFAULT_ALPHA,
                     sided="two-sided"):
    alpha = _as_number(alpha, "alpha")
    if not 0 < alpha < 1:
        raise AcceptanceError("alpha 应在 0 和 1 之间")
    if sided not in ("two-sided", "upper"):
        raise AcceptanceError("sided 只能是 two-sided 或 upper")
    groups = {}
    for index, record in enumerate(calibration or [], 1):
        if not isinstance(record, dict):
            raise AcceptanceError("第 " + str(index) + " 条校准记录不是对象")
        group_id = _text(record.get("group_id", record.get(
            "calibration_group", record.get("group"))))
        if not group_id:
            raise AcceptanceError("第 " + str(index) + " 条校准记录缺少组标识")
        signed = _signed_log_ratio(record)
        if not math.isfinite(signed):
            raise AcceptanceError("校准残差必须是有限数字")
        value = abs(signed) if sided == "two-sided" else signed
        groups.setdefault(group_id, []).append(value)
    group_maxima = {group: max(values) for group, values in groups.items()}
    count = len(group_maxima)
    rank = _order_statistic(count, alpha)
    minimum = minimum_conformal_groups(alpha)
    finite = rank <= count
    result = {
        "method": "split_conformal_group_max_residual",
        "version": METHOD_VERSION,
        "alpha": alpha,
        "coverage_target": 1.0 - alpha,
        "sided": sided,
        "residual_definition": (
            "max over group of |ln(truth_g / predicted_g)|"
            if sided == "two-sided"
            else "max over group of ln(truth_g / predicted_g)"
        ),
        "assumption": "calibration groups are exchangeable",
        "n_groups": count,
        "n_records": sum(len(values) for values in groups.values()),
        "group_record_counts": {group: len(values) for group, values in groups.items()},
        "group_max_residuals": sorted(group_maxima.values()),
        "required_order_statistic": rank,
        "minimum_groups": minimum,
        "finite": finite,
        "insufficient": not finite,
        "quantile": None,
        "log_ratio": None,
        "weight": None,
    }
    if not finite:
        result.update(
            decision="refuse",
            evidence="insufficient_calibration_groups",
            refusal_reasons=["insufficient_calibration_groups"],
            note=("alpha=" + str(alpha) + " 至少需要 " + str(minimum) +
                  " 个可交换校准组；当前 " + str(count) + " 组，证据不足。"),
        )
        return result
    quantile = result["group_max_residuals"][rank - 1]
    result["quantile"] = quantile
    if sided == "two-sided":
        result["log_ratio"] = {"lower": -quantile, "upper": quantile}
    else:
        result["log_ratio"] = {"lower": None, "upper": quantile}
    if predicted_g is not None:
        predicted = _as_number(predicted_g, "predicted_g", True)
        weight = {"upper_g": predicted * math.exp(quantile)}
        if sided == "two-sided":
            weight["lower_g"] = predicted * math.exp(-quantile)
        else:
            weight["lower_g"] = None
        result["weight"] = weight
    result.update(
        decision="bounded",
        evidence="finite_order_statistic",
        refusal_reasons=[],
        note=("使用第 " + str(rank) + " 个组最大残差分位；有限顺位不等于已证明现场覆盖。"),
    )
    return result


def conformal_upper_grams(calibration, baseline_upper_g=None, alpha=DEFAULT_ALPHA):
    alpha = _as_number(alpha, "alpha")
    minimum = minimum_conformal_groups(alpha)
    groups = {}
    for row in calibration:
        group = _text(row.get("group_id"))
        if not group:
            raise AcceptanceError("单侧校准缺少独立组编号")
        mass = _as_number(row.get("truth_g"), "truth_g", True)
        base = _as_number(row.get("baseline_upper_g"), "冻结上界", True)
        groups[group] = max(groups.get(group, 0.0), mass - base)
    rank = _order_statistic(len(groups), alpha)
    result = {"method": "group_max_nonnegative_residual_grams", "alpha": alpha,
              "n_groups": len(groups), "minimum_groups": minimum, "required_order_statistic": rank,
              "decision": "refuse", "finite": False, "refusal_reasons": ["insufficient_calibration_groups"]}
    if rank > len(groups):
        return result
    q = sorted(groups.values())[rank - 1]
    result.update(decision="bounded", finite=True, quantile_g=q, refusal_reasons=[])
    if baseline_upper_g is not None:
        result["weight"] = {"upper_g": _as_number(baseline_upper_g, "冻结上界", True) + q}
    return result


def reweigh_candidate(upper_g, merchant_declared_g):
    upper = _as_number(upper_g, "校准上界", True)
    claimed = _as_number(merchant_declared_g, "已确认商家净重", True)
    return upper < .95 * claimed


def _betacf(a, b, x):
    maximum = 200
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, maximum + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _regularized_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_factor = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                  a * math.log(x) + b * math.log1p(-x))
    factor = math.exp(log_factor)
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _betacf(a, b, x) / a
    return 1.0 - factor * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_upper(false_positives, total, confidence=DEFAULT_CONFIDENCE):
    if isinstance(false_positives, bool) or isinstance(total, bool):
        raise AcceptanceError("误报计数和样本量必须是整数")
    if not isinstance(false_positives, int) or not isinstance(total, int):
        raise AcceptanceError("误报计数和样本量必须是整数")
    if total <= 0:
        raise AcceptanceError("正常交易样本量必须大于零")
    if false_positives < 0 or false_positives > total:
        raise AcceptanceError("误报计数应在 0 和样本量之间")
    confidence = _as_number(confidence, "confidence")
    if not 0 < confidence < 1:
        raise AcceptanceError("confidence 应在 0 和 1 之间")
    if false_positives == total:
        return 1.0
    target = confidence
    low = 0.0
    high = 1.0
    a = false_positives + 1.0
    b = total - false_positives
    for _ in range(120):
        middle = (low + high) / 2.0
        if _regularized_beta(middle, a, b) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def evaluate_false_positive(false_positives, total, confidence=DEFAULT_CONFIDENCE,
                            min_total=DEFAULT_MIN_NORMAL,
                            max_upper=DEFAULT_MAX_UPPER, pilot=False):
    upper = clopper_pearson_upper(false_positives, total, confidence)
    min_total = int(min_total)
    max_upper = _as_number(max_upper, "max_upper")
    if not 0 < max_upper < 1:
        raise AcceptanceError("max_upper 应在 0 和 1 之间")
    sample_ok = total >= min_total
    upper_ok = upper <= max_upper
    pilot = bool(pilot)
    reasons = []
    if pilot:
        reasons.append("pilot_orders_are_flow_only")
    if not sample_ok:
        reasons.append("registered_normal_transactions_below_" + str(min_total))
    if not upper_ok:
        reasons.append("one_sided_" + str(int(round(confidence * 100))) +
                       "_percent_upper_above_" + str(int(round(max_upper * 100))) + "_percent")
    passed = sample_ok and upper_ok and not pilot
    if pilot:
        status = "pilot_only"
    elif not sample_ok:
        status = "insufficient_sample"
    elif not upper_ok:
        status = "fail_upper_bound"
    else:
        status = "pass"
    return {
        "method": "clopper_pearson_one_sided_upper",
        "version": METHOD_VERSION,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 6),
        "false_positives": false_positives,
        "normal_transactions": total,
        "counting_rule": "按实际误报计数，不采用假定误报率",
        "upper_bound": upper,
        "upper_percent": round(upper * 100.0, 6),
        "min_normal_transactions": min_total,
        "max_upper": max_upper,
        "max_upper_percent": round(max_upper * 100.0, 6),
        "sample_ok": sample_ok,
        "upper_ok": upper_ok,
        "passed": passed,
        "status": status,
        "decision": "pass" if passed else "refuse",
        "refusal_reasons": [] if passed else _uniq(reasons),
    }


def _alert(record):
    for key in ("shortage_alert", "alert", "shortage_detected"):
        if key in record:
            return _as_bool(record[key])
    return False


def _classify_row(record, tier):
    predicted = _as_number(record.get("predicted_g"), record["order_id"] + " 的 predicted_g", True)
    truth = _as_number(record.get("truth_g"), record["order_id"] + " 的 truth_g", True)
    declared = _as_number(record.get("merchant_declared_g"), "已确认商家净重", True)
    label = record.get("transaction_label")
    shortage = truth <= declared * (1.0 - tier)
    if shortage and label == "normal":
        raise AcceptanceError("正常交易标签与独立真值冲突")
    return {
        "order_id": record["order_id"],
        "predicted_g": predicted,
        "truth_g": truth,
        "merchant_declared_g": declared,
        "log_ratio": math.log(truth / predicted),
        "shortage": shortage,
        "normal": label == "normal",
        "batch_id": record.get("batch_id"),
        "alert": _alert(record),
    }


def shortage_detection_report(records, tier=DEFAULT_SHORTAGE_TIER, confidence=DEFAULT_CONFIDENCE):
    tier = _as_number(tier, "shortage_tier")
    if not 0 < tier < 1:
        raise AcceptanceError("shortage_tier 应在 0 和 1 之间")
    classified = []
    missing_truth = 0
    missing_claim = 0
    for record in records:
        if record.get("truth_g") is None:
            missing_truth += 1
            continue
        if record.get("merchant_declared_g") in (None, ""):
            missing_claim += 1
            continue
        classified.append(_classify_row(record, tier))
    true_shortages = [row for row in classified if row["shortage"]]
    detected = [row for row in true_shortages if row["alert"]]
    missed = [row for row in true_shortages if not row["alert"]]
    false_alerts = [row for row in classified if row["alert"] and row["normal"]]
    rate = (len(detected) / len(true_shortages)) if true_shortages else None
    interval = None
    if rate is not None:
        tail_confidence = (1.0 + confidence) / 2.0
        interval = [
            1.0 - clopper_pearson_upper(len(missed), len(true_shortages), tail_confidence),
            clopper_pearson_upper(len(detected), len(true_shortages), tail_confidence),
        ]
    if rate is None:
        status = "not_estimable_no_shortage_cases"
    elif len(classified) < DEFAULT_MIN_NORMAL:
        status = "reported_insufficient_sample"
    else:
        status = "reported"
    refusal_reported = rate is None or missing_truth > 0
    return {
        "tier": tier,
        "tier_percent": round(tier * 100.0, 6),
        "definition": "truth_g <= merchant_declared_g * (1 - tier)",
        "eligible": len(classified),
        "missing_truth": missing_truth,
        "missing_merchant_declared_weight": missing_claim,
        "true_shortages": len(true_shortages),
        "detected": len(detected),
        "missed": len(missed),
        "missed_order_ids": sorted(row["order_id"] for row in missed),
        "false_alerts_on_normal": len(false_alerts),
        "detection_rate": rate,
        "detection_rate_interval": interval,
        "detection_rate_confidence": confidence,
        "status": status,
        "refusal_reported": refusal_reported,
        "note": "20% 档只做离线回放；检测动作本身是否在现场可用需另行验收。",
    }


def _method(name, **parameters):
    payload = {"name": name, "version": METHOD_VERSION}
    payload.update(parameters)
    return payload


def _refusal(name, reasons, freeze=None, extra=None):
    payload = {
        "method": _method(name),
        "decision": "refuse",
        "refusal_reasons": _uniq(reasons),
        "warnings": [],
        "limitations": list(LIMITATIONS),
    }
    if freeze is not None:
        payload["freeze"] = freeze
    if extra:
        payload.update(extra)
    return payload


def _empty_false_positive(confidence, min_normal, max_upper, reason):
    return {
        "method": "clopper_pearson_one_sided_upper",
        "version": METHOD_VERSION,
        "confidence": confidence,
        "false_positives": None,
        "normal_transactions": 0,
        "upper_bound": None,
        "min_normal_transactions": min_normal,
        "max_upper": max_upper,
        "sample_ok": False,
        "upper_ok": False,
        "passed": False,
        "status": reason,
        "decision": "refuse",
        "refusal_reasons": [reason],
    }


def evaluate_b09(predictions, truth_rows, freeze, truth_released_at=None,
                 alpha=DEFAULT_ALPHA, confidence=DEFAULT_CONFIDENCE,
                 min_normal=DEFAULT_MIN_NORMAL, max_upper=DEFAULT_MAX_UPPER,
                 shortage_tier=DEFAULT_SHORTAGE_TIER, pilot=False):
    try:
        normalized_predictions = _normalize_predictions(predictions)
        normalized_truth = _normalize_truth(truth_rows)
    except AcceptanceError as exc:
        return _refusal("b09", [str(exc)])
    verification = verify_freeze(freeze, normalized_predictions, normalized_truth, truth_released_at)
    if verification["status"] != "verified":
        return _refusal(
            "b09",
            ["freeze:" + reason for reason in verification["reasons"]],
            verification,
            {"calibration": None, "test": None},
        )
    joined, unknown_truth, duplicate_truth = _attach_truth(normalized_predictions, normalized_truth)
    reasons = []
    if unknown_truth:
        reasons.append("truth_for_unfrozen_order")
    if duplicate_truth:
        reasons.append("duplicate_truth_order_id")
    if reasons:
        return _refusal("b09", reasons, verification)
    calibration = [row for row in joined if row["role"] == "calibration"]
    test = [row for row in joined if row["role"] == "test"]
    if not calibration:
        reasons.append("no_calibration_orders")
    if not test:
        reasons.append("no_test_orders")
    layer = {_text(row.get("calibration_layer")) for row in joined}
    if "" in layer:
        reasons.append("calibration_layer_missing")
    if len(layer - {""}) > 1:
        reasons.append("mixed_calibration_layers_run_separately")
        return _refusal("b09", reasons, verification, {"declared_layers": sorted(layer - {""})})
    calibration_independent = []
    calibration_non_independent = 0
    calibration_missing = 0
    for row in calibration:
        if row["truth_g"] is None:
            calibration_missing += 1
        elif _source_class(row["truth_source"]) == "independent":
            calibration_independent.append(row)
        else:
            calibration_non_independent += 1
    if calibration_missing:
        reasons.append("calibration_truth_missing")
    if calibration_non_independent:
        reasons.append("calibration_truth_not_independent")
    calibration_payload = [
        {
            "group_id": row["calibration_group"],
            "predicted_g": row["predicted_g"],
            "truth_g": row["truth_g"],
            "baseline_upper_g": row.get("baseline_upper_g"),
        }
        for row in calibration_independent
    ]
    try:
        two_sided = conformal_bounds(calibration_payload, alpha=alpha, sided="two-sided")
        one_sided = conformal_upper_grams(calibration_payload, alpha=alpha)
        if any(not row["calibration_group"] for row in calibration_independent):
            reasons.append("calibration_group_missing")
        if two_sided["decision"] != "bounded":
            reasons.append("conformal_two_sided:" + ",".join(two_sided["refusal_reasons"]))
        if one_sided["decision"] != "bounded":
            reasons.append("conformal_one_sided:" + ",".join(one_sided["refusal_reasons"]))
    except AcceptanceError:
        two_sided = None
        one_sided = None
        reasons.append("conformal_input_invalid")
    calibration_groups = {
        row["calibration_group"] for row in calibration_independent
        if row["calibration_group"]
    }
    test_group_overlap = sorted({
        row["calibration_group"] for row in test
        if row["calibration_group"] and row["calibration_group"] in calibration_groups
    })
    if test_group_overlap:
        reasons.append("calibration_test_group_overlap")
    test_independent = []
    test_practice = 0
    test_other = 0
    test_missing = 0
    for row in test:
        if row["truth_g"] is None:
            test_missing += 1
            continue
        source_class = _source_class(row["truth_source"])
        if source_class == "independent":
            test_independent.append(row)
        elif source_class == "practice":
            test_practice += 1
        else:
            test_other += 1
    if test_missing:
        reasons.append("test_truth_missing")
    if test_other:
        reasons.append("test_truth_source_not_independent")
    classified = []
    invalid_test_truth = False
    replayed = []
    for row in test_independent:
        try:
            if not one_sided or not one_sided["finite"]:
                continue
            if row.get("transaction_label") not in ("normal", "shortage", "other"):
                reasons.append("independent_transaction_label_missing")
            upper = _as_number(row.get("baseline_upper_g"), "冻结上界", True) + one_sided["quantile_g"]
            replay = dict(row, shortage_alert=reweigh_candidate(upper, row.get("merchant_declared_g")),
                          calibrated_upper_g=upper)
            classified.append(_classify_row(replay, shortage_tier))
            replayed.append(replay)
        except AcceptanceError:
            invalid_test_truth = True
    if invalid_test_truth:
        reasons.append("test_truth_invalid")
    normal = [row for row in classified if row["normal"]]
    false_positives = sum(1 for row in normal if row["alert"])
    normal_batches = {row["batch_id"] for row in normal if row["batch_id"]}
    if normal and len(normal_batches) != len(normal):
        false_positive = _empty_false_positive(confidence, min_normal, max_upper, "normal_batches_not_independent")
        reasons.append("normal_batches_not_independent")
    elif normal:
        false_positive = evaluate_false_positive(
            false_positives, len(normal), confidence=confidence,
            min_total=min_normal, max_upper=max_upper, pilot=pilot)
        if false_positive["decision"] != "pass":
            reasons.extend("false_positive:" + reason
                           for reason in false_positive["refusal_reasons"])
    else:
        false_positive = _empty_false_positive(
            confidence, min_normal, max_upper, "no_normal_transactions")
        reasons.append("no_normal_transactions")
    shortage = shortage_detection_report(replayed, shortage_tier, confidence)
    soft_reasons = []
    if shortage["detection_rate"] is None:
        soft_reasons.append("shortage_detection_not_estimable")
    elif shortage["detection_rate"] < TARGET_SHORTAGE_RECALL:
        reasons.append("shortage_detection_below_80_percent")
    reasons = _uniq(reasons)
    if reasons:
        decision = "refuse"
    elif soft_reasons:
        decision = "partial_refuse"
    else:
        decision = "pass_logic"
    warnings = []
    if test_practice:
        warnings.append("练习样本已排除：" + str(test_practice))
    if false_positive["status"] == "pass":
        warnings.append("误报上界仅按独立正常交易计算，不代表现场放行。")
    return {
        "method": _method(
            "b09",
            alpha=alpha,
            confidence=confidence,
            min_normal=min_normal,
            max_upper=max_upper,
            shortage_tier=shortage_tier,
            pilot=bool(pilot),
        ),
        "freeze": verification,
        "isolation": {
            "overlapping_order_ids": [],
            "test_groups_matching_calibration": test_group_overlap,
        },
        "calibration": {
            "declared_layers": sorted(layer - {""}),
            "independent_orders": len(calibration_independent),
            "non_independent_excluded": calibration_non_independent,
            "missing_truth": calibration_missing,
            "group_count": 0 if two_sided is None else two_sided["n_groups"],
            "minimum_groups": None if two_sided is None else two_sided["minimum_groups"],
            "two_sided": two_sided,
            "one_sided_upper": one_sided,
        },
        "test": {
            "independent_orders": len(test_independent),
            "practice_excluded": test_practice,
            "non_independent_excluded": test_other,
            "missing_truth": test_missing,
            "normal_transactions": len(normal),
            "false_positives": false_positives,
            "true_shortages": sum(1 for row in classified if row["shortage"]),
            "detected_shortages": sum(1 for row in classified if row["shortage"] and row["alert"]),
            "false_positive": false_positive,
            "shortage": shortage,
            "shortage_recall_target": TARGET_SHORTAGE_RECALL,
        },
        "decision": decision,
        "refusal_reasons": reasons if decision == "refuse" else soft_reasons,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
    }


def _market_summary(market, rows, classified, normal, false_positive,
                    practice, other, missing, batch_counts, batch_missing,
                    market_reasons, confidence, min_normal, max_upper):
    clustered = batch_missing > 0 or any(count > 1 for count in batch_counts.values())
    exact_formula = "refused" if clustered else "allowed"
    false_positive_result = None if clustered else false_positive
    if clustered and batch_missing:
        market_reasons.append("batch_id_missing")
    if any(count > 1 for count in batch_counts.values()):
        market_reasons.append("same_batch_orders_not_independent")
    if not classified and practice:
        market_reasons.append("practice_not_evidence")
    if not classified and not practice:
        market_reasons.append("no_independent_orders")
    if normal and false_positive is not None and false_positive["decision"] != "pass":
        market_reasons.extend("false_positive:" + reason
                              for reason in false_positive["refusal_reasons"])
    if not normal:
        market_reasons.append("no_normal_transactions")
    shortages = [row for row in classified if row["shortage"]]
    recall = sum(row["alert"] for row in shortages) / len(shortages) if shortages else None
    if recall is None:
        market_reasons.append("shortage_detection_not_estimable")
    elif recall < TARGET_SHORTAGE_RECALL:
        market_reasons.append("shortage_detection_below_80_percent")
    market_reasons = _uniq(market_reasons)
    decision = "pass_logic" if not market_reasons and false_positive_result else "refuse"
    return {
        "market": market,
        "independent_truth_orders": len(classified),
        "practice_excluded": practice,
        "non_independent_excluded": other,
        "missing_truth": missing,
        "normal_transactions": len(normal),
        "false_positives": sum(1 for row in normal if row["alert"]),
        "true_shortages": len(shortages),
        "shortage_recall": recall,
        "batch_cluster_count": len(batch_counts),
        "max_batch_cluster_size": max(batch_counts.values()) if batch_counts else 0,
        "batch_clusters": dict(sorted(batch_counts.items())),
        "batch_missing": batch_missing,
        "same_batch_clusters": clustered,
        "exact_false_positive_formula": exact_formula,
        "false_positive": false_positive_result,
        "decision": decision,
        "refusal_reasons": market_reasons,
    }


def evaluate_b10(predictions, truth_rows, freeze, truth_released_at=None,
                 confidence=DEFAULT_CONFIDENCE, min_normal=DEFAULT_MIN_NORMAL,
                 max_upper=DEFAULT_MAX_UPPER, shortage_tier=DEFAULT_SHORTAGE_TIER,
                 alpha=DEFAULT_ALPHA):
    try:
        normalized_predictions = _normalize_predictions(predictions)
        normalized_truth = _normalize_truth(truth_rows)
    except AcceptanceError as exc:
        return _refusal("b10", [str(exc)], extra={"per_market": []})
    verification = verify_freeze(freeze, normalized_predictions, normalized_truth, truth_released_at)
    if verification["status"] != "verified":
        return _refusal(
            "b10",
            ["freeze:" + reason for reason in verification["reasons"]],
            verification,
            {"per_market": [], "cross_market": None},
        )
    joined, unknown_truth, duplicate_truth = _attach_truth(normalized_predictions, normalized_truth)
    global_reasons = []
    if unknown_truth:
        global_reasons.append("truth_for_unfrozen_order")
    if duplicate_truth:
        global_reasons.append("duplicate_truth_order_id")
    by_market = {}
    for row in (item for item in joined if item["role"] == "test"):
        market = row["market"] or "unspecified"
        by_market.setdefault(market, []).append(row)
    per_market = []
    missing_truth_total = 0
    other_source_total = 0
    practice_total = 0
    for market in sorted(by_market):
        rows = by_market[market]
        independent = []
        practice = 0
        other = 0
        missing = 0
        for row in rows:
            if row["truth_g"] is None:
                missing += 1
                continue
            source_class = _source_class(row["truth_source"])
            if source_class == "independent":
                independent.append(row)
            elif source_class == "practice":
                practice += 1
            else:
                other += 1
        missing_truth_total += missing
        other_source_total += other
        practice_total += practice
        market_reasons = []
        if market == "unspecified":
            market_reasons.append("market_missing")
        if missing:
            market_reasons.append("truth_missing")
        if other:
            market_reasons.append("truth_source_not_independent")
        classified = []
        invalid_truth = False
        for row in independent:
            try:
                if row.get("transaction_label") not in ("normal", "shortage", "other"):
                    market_reasons.append("independent_transaction_label_missing")
                alert = reweigh_candidate(row.get("calibrated_upper_g"), row.get("merchant_declared_g"))
                classified.append(_classify_row(dict(row, shortage_alert=alert), shortage_tier))
            except AcceptanceError:
                invalid_truth = True
        if invalid_truth:
            market_reasons.append("truth_or_frozen_upper_invalid")
        normal = [row for row in classified if row["normal"]]
        false_positives = sum(1 for row in normal if row["alert"])
        batch_counts = Counter(row["batch_id"] for row in independent if row["batch_id"])
        batch_missing = sum(1 for row in independent if not row["batch_id"])
        clustered = batch_missing > 0 or any(count > 1 for count in batch_counts.values())
        if clustered:
            false_positive = None
        elif normal:
            false_positive = evaluate_false_positive(
                false_positives, len(normal), confidence=confidence,
                min_total=min_normal, max_upper=max_upper)
        else:
            false_positive = _empty_false_positive(
                confidence, min_normal, max_upper, "no_normal_transactions")
        per_market.append(_market_summary(
            market, rows, classified, normal, false_positive, practice, other,
            missing, batch_counts, batch_missing, market_reasons,
            confidence, min_normal, max_upper))
    if missing_truth_total:
        global_reasons.append("truth_missing")
    if other_source_total:
        global_reasons.append("truth_source_not_independent")
    if not per_market:
        global_reasons.append("no_orders")
    all_pass = bool(per_market) and all(
        row["decision"] == "pass_logic" for row in per_market)
    decision = "pass_logic" if all_pass and not global_reasons else "refuse"
    reasons = list(global_reasons)
    for row in per_market:
        reasons.extend(row["market"] + ":" + reason for reason in row["refusal_reasons"])
    return {
        "method": _method(
            "b10",
            confidence=confidence,
            min_normal=min_normal,
            max_upper=max_upper,
            shortage_tier=shortage_tier,
            alpha=alpha,
        ),
        "freeze": verification,
        "cross_market": {
            "markets": sorted(by_market),
            "reported_separately": True,
            "pooled": False,
            "note": "各市场分别报告，不把不同市场合并成一次独立抽样。",
        },
        "practice_excluded": practice_total,
        "per_market": per_market,
        "decision": decision,
        "refusal_reasons": _uniq(reasons) if decision == "refuse" else [],
        "warnings": (
            ["练习样本已排除，不参与误报和覆盖评分。"] if practice_total else []
        ),
        "limitations": list(LIMITATIONS),
    }


def build_report(kind, inputs, parameters, results, decision, refusal_reasons,
                 limitations, evidence=None):
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "generated_at": _now_iso(),
        "method_version": METHOD_VERSION,
        "inputs": inputs,
        "parameters": parameters,
        "evidence": evidence or {
            "kind": "offline_logic",
            "field_acceptance": False,
            "note": "逻辑测试与合成输入不承诺真实现场达标。",
        },
        "decision": decision,
        "refusal_reasons": _uniq(refusal_reasons),
        "results": results,
        "limitations": list(limitations),
    }
    report["report_sha256"] = sha256_text(canonical_json(report))
    return report


def _load_predictions(path):
    data = _read_json(path)
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        raise AcceptanceError("预测文件必须是对象或数组")
    rows = data.get("predictions", data.get("orders"))
    if rows is None:
        raise AcceptanceError("预测文件缺少 predictions 或 orders")
    return rows, data


def _load_truth(path):
    data = _read_json(path)
    if isinstance(data, list):
        rows = data
        meta = {}
    elif isinstance(data, dict):
        rows = data.get("truth")
        meta = data
    else:
        raise AcceptanceError("真值文件必须是对象或数组")
    if rows is None:
        raise AcceptanceError("真值文件缺少 truth")
    normalized = _normalize_truth(rows, default_source=meta.get("truth_source"))
    return normalized, meta.get("truth_released_at"), meta


def _score_inputs(args):
    return [
        file_info("predictions", args.orders),
        file_info("truth", args.truth),
        file_info("freeze", args.freeze),
    ]


def _score_parameters(args, pilot=False):
    parameters = {
        "confidence": args.confidence,
        "min_normal": args.min_normal,
        "max_upper": args.max_upper,
        "shortage_tier": args.shortage_tier,
    }
    if hasattr(args, "alpha"):
        parameters["alpha"] = args.alpha
    if pilot:
        parameters["pilot"] = True
    return parameters


def _write_and_print(path, report):
    _write_json(path, report)
    print(str(Path(path).resolve()))


def command_freeze(args):
    rows, _meta = _load_predictions(args.orders)
    manifest = freeze_predictions(rows, frozen_at=args.frozen_at)
    manifest["inputs"] = [file_info("predictions", args.orders)]
    manifest["limitations"] = list(LIMITATIONS)
    manifest["report_sha256"] = sha256_text(canonical_json(manifest))
    _write_and_print(args.out, manifest)
    return 0


def command_b09(args):
    rows, _meta = _load_predictions(args.orders)
    truth_rows, released, _truth_meta = _load_truth(args.truth)
    if args.truth_released_at:
        released = args.truth_released_at
    manifest = _read_json(args.freeze)
    result = evaluate_b09(
        rows, truth_rows, manifest, truth_released_at=released,
        alpha=args.alpha, confidence=args.confidence,
        min_normal=args.min_normal, max_upper=args.max_upper,
        shortage_tier=args.shortage_tier, pilot=args.pilot)
    report = build_report(
        "b09", _score_inputs(args), _score_parameters(args, pilot=args.pilot),
        result, result["decision"], result["refusal_reasons"],
        result["limitations"])
    _write_and_print(args.out, report)
    return 0


def command_b10(args):
    rows, _meta = _load_predictions(args.orders)
    truth_rows, released, _truth_meta = _load_truth(args.truth)
    if args.truth_released_at:
        released = args.truth_released_at
    manifest = _read_json(args.freeze)
    result = evaluate_b10(
        rows, truth_rows, manifest, truth_released_at=released,
        confidence=args.confidence, min_normal=args.min_normal,
        max_upper=args.max_upper, shortage_tier=args.shortage_tier,
        alpha=args.alpha)
    report = build_report(
        "b10", _score_inputs(args), _score_parameters(args),
        result, result["decision"], result["refusal_reasons"],
        result["limitations"])
    _write_and_print(args.out, report)
    return 0


def command_report(args):
    rows, _meta = _load_predictions(args.orders)
    truth_rows, released, _truth_meta = _load_truth(args.truth)
    if args.truth_released_at:
        released = args.truth_released_at
    manifest = _read_json(args.freeze)
    b09 = evaluate_b09(
        rows, truth_rows, manifest, truth_released_at=released,
        alpha=args.alpha, confidence=args.confidence,
        min_normal=args.min_normal, max_upper=args.max_upper,
        shortage_tier=args.shortage_tier, pilot=args.pilot)
    b10 = evaluate_b10(
        rows, truth_rows, manifest, truth_released_at=released,
        confidence=args.confidence, min_normal=args.min_normal,
        max_upper=args.max_upper, shortage_tier=args.shortage_tier,
        alpha=args.alpha)
    reasons = list(b09["refusal_reasons"]) + list(b10["refusal_reasons"])
    decision = "pass_logic" if b09["decision"] == "pass_logic" and b10["decision"] == "pass_logic" else "refuse"
    report = build_report(
        "b09+b10", _score_inputs(args), _score_parameters(args, pilot=args.pilot),
        {"b09": b09, "b10": b10}, decision, reasons, list(LIMITATIONS))
    _write_and_print(args.out, report)
    return 0


def _add_common_score_arguments(parser, with_pilot):
    parser.add_argument("--orders", required=True, help="预测 JSON")
    parser.add_argument("--truth", required=True, help="冻结后释放的真值 JSON")
    parser.add_argument("--freeze", required=True, help="freeze 子命令生成的冻结清单")
    parser.add_argument("--out", required=True, help="输出可追溯 JSON")
    parser.add_argument("--truth-released-at", default=None,
                        help="覆盖真值文件中的 truth_released_at")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--min-normal", type=int, default=DEFAULT_MIN_NORMAL)
    parser.add_argument("--max-upper", type=float, default=DEFAULT_MAX_UPPER)
    parser.add_argument("--shortage-tier", type=float, default=DEFAULT_SHORTAGE_TIER)
    if with_pilot:
        parser.add_argument("--pilot", action="store_true",
                            help="8 笔先导订单只用于流程，不参与放行")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="v1.3 B09/B10 离线验收：共形上下界、精确误报上界和冻结评分")
    parser.add_argument("--version", action="version", version=SCHEMA_VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_parser = subparsers.add_parser("freeze", help="冻结预测并生成摘要清单")
    freeze_parser.add_argument("--orders", required=True, help="不含真值的预测 JSON")
    freeze_parser.add_argument("--out", required=True, help="冻结清单 JSON")
    freeze_parser.add_argument("--frozen-at", default=None, help="ISO-8601 冻结时间")

    b09_parser = subparsers.add_parser("b09", help="B09 共形、误报上界与短缺档报告")
    _add_common_score_arguments(b09_parser, with_pilot=True)

    b10_parser = subparsers.add_parser("b10", help="B10 跨市场、批次聚类与冻结评分")
    _add_common_score_arguments(b10_parser, with_pilot=False)

    report_parser = subparsers.add_parser("report", help="同一输入同时生成 B09 与 B10 报告")
    _add_common_score_arguments(report_parser, with_pilot=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            return command_freeze(args)
        if args.command == "b09":
            return command_b09(args)
        if args.command == "b10":
            return command_b10(args)
        return command_report(args)
    except (AcceptanceError, OSError) as exc:
        print("验收工具错误：" + str(exc), file=sys.stderr)
        output = getattr(args, "out", None)
        if output:
            error = build_report(
                getattr(args, "command", "acceptance"), [], {}, {"error": str(exc)},
                "error", [str(exc)], list(LIMITATIONS))
            try:
                _write_json(output, error)
            except OSError:
                pass
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
