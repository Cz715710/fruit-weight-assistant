"""Small, auditable estimators for one supported fruit and one calibrated camera protocol."""
import json
import math
from pathlib import Path
from statistics import mean, median


def load_config(path=None):
    if path:
        with Path(path).open(encoding="utf-8-sig") as stream:
            config = json.load(stream)
        if config.get("schema") != 1:
            raise ValueError("不支持的模型格式")
        for field in ("version", "calibrated", "top_factor", "side_factor", "typical_g", "thickness_ratio",
                      "axis_threshold", "gain_threshold", "centers", "scales", "weights",
                      "mean_gain", "species", "source", "train_ids", "train_batches"):
            if field not in config:
                raise ValueError("模型缺少字段 " + field)
        if len(config["centers"]) != 2 or len(config["scales"]) != 2 or len(config["weights"]) != 2:
            raise ValueError("模型特征维度有误")
        if not all(math.isfinite(v) and v > 0 for v in
                   [config["top_factor"], config["side_factor"], config["typical_g"], config["thickness_ratio"]] + config["scales"]):
            raise ValueError("模型尺度或换算系数无效")
        return config
    return {"schema": 1, "version": "illustrative-v1", "calibrated": False,
            "species": "apple", "source": "illustrative", "train_ids": [], "train_batches": [],
            "typical_g": 170.0, "top_factor": 0.85, "side_factor": 0.85, "thickness_ratio": 1.0,
            "centers": [0.1, 0.4], "scales": [0.1, 0.4],
            "weights": [3.0, 1.5], "mean_gain": 2.0,
            "axis_threshold": 0.12, "gain_threshold": 2.0}


def checked(dimensions):
    width, height = map(float, dimensions)
    if not all(math.isfinite(x) and 0 < x <= 100 for x in (width, height)):
        raise ValueError("果实尺寸应为有效厘米数（0 到 100 之间）")
    return width, height


def volume(top, side=None, thickness_ratio=1.0):
    width, height = checked(top)
    depth = thickness_ratio * math.sqrt(width * height) if side is None else checked(side)[1]
    return math.pi / 6 * width * height * depth


def estimate(top_dimensions, side_dimensions_or_None, config):
    factor = config["top_factor"] if side_dimensions_or_None is None else config["side_factor"]
    return volume(top_dimensions, side_dimensions_or_None, config["thickness_ratio"]) * factor


def features(top, thickness_ratio):
    a, b = checked(top)
    predicted_depth = thickness_ratio * math.sqrt(a * b)
    return [1 - min(a, b) / max(a, b), abs(predicted_depth - min(a, b))]


def priority(top, config, policy):
    values = features(top, config["thickness_ratio"])
    if policy == "rule":
        return values[0]
    if policy != "candidate":
        raise ValueError("policy 必须为 rule 或 candidate")
    return config["mean_gain"] + sum(w * (x - c) / s for w, x, c, s in
                                     zip(config["weights"], values, config["centers"], config["scales"]))


def decide(top_dimensions, config, policy="candidate"):
    rank = priority(top_dimensions, config, policy)
    return rank > config["axis_threshold" if policy == "rule" else "gain_threshold"]


def thickness(rows):
    return median(r["side"][1] / math.sqrt(r["top"][0] * r["top"][1])
                  for r in rows if r["top"] and r["side"])


def conversion(rows, use_side, thickness_ratio):
    ratios = [r["truth_g"] / volume(r["top"], r["side"] if use_side else None, thickness_ratio)
              for r in rows if r["top"] and (not use_side or r["side"])]
    if not ratios:
        raise ValueError("缺少可拟合几何换算系数的开发数据")
    return median(ratios)


def fit(rows, request_fraction):
    paired = [r for r in rows if r["top"] and r["side"]]
    if len(paired) < 6:
        raise ValueError("拟合至少需 6 个拥有顶图、侧图和净重的独立开发果实；仅为运行下限")
    config = load_config()
    ratio = thickness(rows)
    config.update(thickness_ratio=ratio, top_factor=conversion(rows, False, ratio), side_factor=conversion(rows, True, ratio),
                  typical_g=median(r["truth_g"] for r in rows))
    # Leave each target fruit out when producing its action-gain training label.
    gains, raw = [], []
    for item in paired:
        others = [r for r in rows if r["object_id"] != item["object_id"]]
        held_ratio = thickness(others)
        top_prediction = conversion(others, False, held_ratio) * volume(item["top"], thickness_ratio=held_ratio)
        side_prediction = conversion(others, True, held_ratio) * volume(item["top"], item["side"])
        gains.append(abs(top_prediction - item["truth_g"]) - abs(side_prediction - item["truth_g"]))
        raw.append(features(item["top"], held_ratio))
    centers = [mean(column) for column in zip(*raw)]
    scales = [math.sqrt(mean((v - c) ** 2 for v in column)) or 1.0
              for column, c in zip(zip(*raw), centers)]
    x = [[(v - c) / s for v, c, s in zip(pair, centers, scales)] for pair in raw]
    gain_center = mean(gains)
    # Two-feature ridge regression with fixed shrinkage, intercept excluded.
    ridge = len(paired) * 0.25
    a = sum(u * u for u, v in x) + ridge
    b = sum(u * v for u, v in x)
    d = sum(v * v for u, v in x) + ridge
    e = sum(u * (y - gain_center) for (u, v), y in zip(x, gains))
    f = sum(v * (y - gain_center) for (u, v), y in zip(x, gains))
    det = a * d - b * b
    config.update(centers=centers, scales=scales, mean_gain=gain_center,
                  weights=[(d * e - b * f) / det, (a * f - b * e) / det])
    for policy, field in (("rule", "axis_threshold"), ("candidate", "gain_threshold")):
        scores = sorted((priority(r["top"], config, policy) for r in rows if r["top"]), reverse=True)
        k = max(1, min(len(scores) - 1, round(request_fraction * len(scores))))
        cutoff = (scores[k - 1] + scores[k]) / 2
        config[field] = max(0.0, cutoff) if policy == "candidate" else cutoff
    return config
