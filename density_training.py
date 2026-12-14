"""Offline paired-fruit density ablation. Options and CSV format: python density_training.py --help."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import wave
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


VISUAL = ("red_fraction", "aspect_ratio", "wrinkle_grade")
STORAGE = ("storage_days", "storage_temp_c", "storage_rh_pct")
ACOUSTIC = ("peak_hz", "spectral_centroid_hz", "energy_below_1500_fraction")
HEADERS = ("fruit_id batch_id species cultivar source_kind source_id image_ref observed_at "
           "mass_at volume_at mass_g volume_ml mass_method volume_method").split() + list(VISUAL + STORAGE) + [
    "photo_volume_ml", "wav_path", "audio_at", "device_id", "tap_protocol"]
LIMITS = {"red_fraction": (0, 1), "aspect_ratio": (0.001, 1), "wrinkle_grade": (0, 3),
          "storage_days": (0, 3650), "storage_temp_c": (-50, 100), "storage_rh_pct": (0, 100)}
CATALOG = Path(__file__).with_name("densities.json")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("时间戳须包含 UTC 偏移")
    return parsed


def _number(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(name + " 非有限数")
    return result


def _reference(catalog, row):
    entries = [e for e in catalog["entries"] if e["species"] == row["species"]]
    generic = next((e for e in entries if not e.get("cultivar") and e.get("default")), None)
    matched = next((e for e in entries if e.get("cultivar")
                    and e["cultivar"].casefold() == row["cultivar"].casefold()), None)
    if not (generic or matched):
        raise ValueError("找不到同品类通用或该品种密度条目")
    # Some species have only one cultivar-specific published value. Keep its identity visible.
    return generic or matched, matched or generic


def wav_features(payload):
    with wave.open(io.BytesIO(payload), "rb") as wav:
        channels, width, rate, frames = wav.getparams()[:4]
        if wav.getcomptype() != "NONE" or channels not in (1, 2) or width not in (2, 3, 4):
            raise ValueError("需单/双声道 16、24 或 32 位整数 PCM WAV")
        if not 8000 <= rate <= 192000 or not 0.2 <= frames / rate <= 10:
            raise ValueError("录音需 0.2–10 秒、8–192 kHz")
        data = wav.readframes(frames)
    if len(data) != frames * channels * width:
        raise ValueError("录音截断")
    if width == 3:
        raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        signal = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        signal = (signal ^ 0x800000) - 0x800000
    else:
        signal = np.frombuffer(data, dtype="<i{}".format(width))
    normalized = signal.astype(float).reshape(-1, channels) / (2 ** (8 * width - 1))
    if np.mean(np.abs(normalized) >= 0.995) > 0.005:
        raise ValueError("削波过多")
    mono = np.mean(normalized, axis=1)
    mono -= np.median(mono)
    # Protocol: leave 80 ms quiet, tap once, record the free decay for at least 60 ms.
    noise_end = round(rate * 0.08)
    peak = noise_end + int(np.argmax(np.abs(mono[noise_end:])))
    length = round(rate * 0.06)
    if peak + length > len(mono) or abs(mono[peak]) < 0.015:
        raise ValueError("缺少清晰的敲击及后续衰减段")
    tail = mono[peak:peak + length]
    rms = math.sqrt(float(np.mean(tail ** 2)))
    noise = max(1e-6, math.sqrt(float(np.mean(mono[:noise_end] ** 2))))
    snr = 20 * math.log10(max(rms, 1e-12) / noise)
    if snr < 12:
        raise ValueError("敲击与背景声之比低于 12 dB")
    spectrum = np.abs(np.fft.rfft(tail * np.hanning(length))) ** 2
    freqs = np.fft.rfftfreq(length, 1 / rate)
    band = (freqs >= 80) & (freqs <= 3800)
    freqs, power = freqs[band], spectrum[band]
    total = float(np.sum(power))
    if total <= 1e-12:
        raise ValueError("带内能量不足")
    return dict(zip(ACOUSTIC, (float(freqs[np.argmax(power)]), float(np.dot(freqs, power) / total),
                               float(np.sum(power[freqs < 1500]) / total)))), {
        "snr_db": snr, "rate_hz": rate, "seconds": frames / rate,
        "sha256": hashlib.sha256(payload).hexdigest()}


def _wav_features(path):
    return wav_features(path.read_bytes())


def _load_table(path, catalog, window):
    if not math.isfinite(window) or window < 0:
        raise ValueError("有效配对时间窗须非负")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(HEADERS[:HEADERS.index("red_fraction")])
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV 缺列 " + ", ".join(sorted(required - set(reader.fieldnames or []))))
        raw = list(reader)
    rows, batches, records, images, audio_hashes = [], {}, set(), {}, set()
    for index, original in enumerate(raw, 2):
        row = {key: (original.get(key) or "").strip() for key in HEADERS}
        try:
            for key in required - {"cultivar"}:
                if not row[key]:
                    raise ValueError("缺少 " + key)
            if row["source_kind"] not in ("measured", "public", "synthetic"):
                raise ValueError("source_kind 应为 measured、public 或 synthetic")
            fid, batch = row["fruit_id"], row["batch_id"]
            if batches.setdefault(fid, batch) != batch:
                raise ValueError("同一果实编号跨批次，请核实真实采购批次")
            observed = _time(row["observed_at"])
            times = [observed, _time(row["mass_at"]), _time(row["volume_at"])]
            if (max(times) - min(times)).total_seconds() > window * 60:
                raise ValueError("图像、秤重和测容时间超出配对窗口")
            if (fid, observed) in records or row["image_ref"] in images:
                raise ValueError("重复图像，或同一果实同一时点重复入表")
            records.add((fid, observed))
            images[row["image_ref"]] = fid
            if row["mass_method"] not in ("scale", "calibrated_scale") or row["volume_method"] not in (
                    "displacement", "calibrated_3d_scan", "volumeter"):
                raise ValueError("需独立台秤质量和排水法、校准扫描或测容仪体积")
            for key in ("volume_ml", "mass_g"):
                row[key] = _number(row[key], key)
                if row[key] <= 0:
                    raise ValueError(key + " 须大于零")
            row["density"] = row["mass_g"] / row["volume_ml"]
            row["species_ref"], row["cultivar_ref"] = _reference(catalog, row)
            for entry in (row["species_ref"], row["cultivar_ref"]):
                source = row["source_id"].casefold().rstrip("/ ")
                citation = entry["citation"].casefold()
                dois = re.findall(r"10\.\d{4,9}/[^\s，。]+", source)
                if (source in (entry["id"].casefold(), citation)
                        or source.startswith(("http://", "https://")) and source in citation
                        or any(doi in citation for doi in dois)):
                    raise ValueError("真值来源与参考密度条目重合")
            for key, (lower, upper) in LIMITS.items():
                row[key] = _number(row[key], key) if row[key] else None
                if row[key] is not None and not lower <= row[key] <= upper:
                    raise ValueError(key + " 超出范围")
            if row["wrinkle_grade"] is not None and not row["wrinkle_grade"].is_integer():
                raise ValueError("皱缩需记为 0–3 整数分级")
            row["photo_volume_ml"] = _number(row["photo_volume_ml"], "photo_volume_ml") if row["photo_volume_ml"] else None
            if row["photo_volume_ml"] is not None and row["photo_volume_ml"] <= 0:
                raise ValueError("用于对照的图像体积应大于零")
            row["audio_qc"] = {"status": "missing"}
            if row["wav_path"]:
                try:
                    if not row["device_id"] or not row["tap_protocol"] or not row["audio_at"]:
                        raise ValueError("缺少录音设备、敲击协议或录音时间")
                    all_times = times + [_time(row["audio_at"])]
                    if (max(all_times) - min(all_times)).total_seconds() > window * 60:
                        raise ValueError("录音与测量时点不匹配")
                    wave_path = (path.parent / row["wav_path"]).resolve()
                    wave_path.relative_to(path.parent.resolve())
                    audio_features, qc = _wav_features(wave_path)
                except (ValueError, OSError, wave.Error, EOFError) as error:
                    row["audio_qc"] = {"status": "rejected", "reason": str(error)}
                else:
                    if qc["sha256"] in audio_hashes:
                        raise ValueError("多条记录复用了同一段声音")
                    audio_hashes.add(qc["sha256"])
                    row.update(audio_features)
                    row["audio_qc"] = dict(qc, status="accepted")
            rows.append(row)
        except (KeyError, ValueError, TypeError, OverflowError) as error:
            raise ValueError("CSV 第 {} 行：{}".format(index, error)) from error
    if not rows:
        raise ValueError("没有配对样本")
    kinds = {r["source_kind"] for r in rows}
    if "synthetic" in kinds and len(kinds) > 1:
        raise ValueError("合成与实测/公开来源应分表运行")
    return rows


def _ridge(train, features):
    # Equal total contribution per fruit, including fruit that appear at several storage times.
    counts = defaultdict(int)
    for r in train:
        counts[r["fruit_id"]] += 1
    weights = np.array([1 / counts[r["fruit_id"]] for r in train])
    x = np.array([[r[f] for f in features] for r in train], dtype=float)
    y = np.array([r["density"] - r["cultivar_ref"]["value_g_ml"] for r in train])
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1
    intercept = float(np.average(y, weights=weights))
    z = (x - center) / scale
    coef = np.linalg.solve((z.T * weights) @ z + np.eye(len(features)), (z.T * weights) @ (y - intercept))
    return {"kind": "ridge_cultivar_residual", "features": list(features), "center": center.tolist(),
            "scale": scale.tolist(), "intercept": intercept, "coef": coef.tolist(), "ridge_lambda": 1.0}


def _evaluate(train, test, methods):
    training_ids = sorted({r["fruit_id"] for r in train})
    test_ids = sorted({r["fruit_id"] for r in test})
    result = {"training_fruits": training_ids, "holdout_fruits": test_ids,
              "n_training_observations": len(train), "n_holdout_observations": len(test)}
    if len(training_ids) < 2 or not test:
        return dict(result, status="insufficient_data")
    result.update(status="offline_evaluated", methods={})
    for name, features in methods.items():
        model = _ridge(train, features) if features else None
        predictions = []
        by_fruit = defaultdict(list)
        for row in test:
            ref = row["species_ref"] if name == "species_table" else row["cultivar_ref"]
            density = ref["value_g_ml"]
            fallback = False
            if model:
                density += model["intercept"] + sum(w * (row[f] - m) / s for f, w, m, s in
                          zip(features, model["coef"], model["center"], model["scale"]))
                if density <= 0 or not math.isfinite(density):
                    density = ref["value_g_ml"]
                    fallback = True
            errors = {"density_mae_g_ml": abs(density - row["density"]),
                      "mass_mae_at_measured_volume_g": abs(density * row["volume_ml"] - row["mass_g"])}
            if row["photo_volume_ml"] is not None:
                errors["mass_mae_at_fixed_photo_volume_g"] = abs(density * row["photo_volume_ml"] - row["mass_g"])
            by_fruit[row["fruit_id"]].append(errors)
            predictions.append({"fruit_id": row["fruit_id"], "batch_id": row["batch_id"],
                                "observed_at": row["observed_at"], "reference_id": ref["id"], "image_ref": row["image_ref"],
                                "source_id": row["source_id"], "volume_method": row["volume_method"], "volume_ml": row["volume_ml"],
                                "mass_g": row["mass_g"], "density_truth_g_ml": row["density"], "density_pred_g_ml": density,
                                "reverted_to_table": fallback})
        metrics, denominators = {}, {}
        for metric in ("density_mae_g_ml", "mass_mae_at_measured_volume_g", "mass_mae_at_fixed_photo_volume_g"):
            per_fruit = [[v[metric] for v in items if metric in v] for items in by_fruit.values()]
            available = [sum(vals) / len(vals) for vals in per_fruit if vals]
            metrics[metric] = sum(available) / len(available) if available else None
            denominators[metric] = len(available)
        per_batch = {}
        for r in test:
            per_batch.setdefault(r["batch_id"], set()).add(r["fruit_id"])
        batch_metrics = {b: {"n_fruit": len(ids), "density_mae_g_ml": sum(
            sum(obs["density_mae_g_ml"] for obs in by_fruit[f]) / len(by_fruit[f]) for f in ids) / len(ids)}
            for b, ids in per_batch.items()}
        result["methods"][name] = {"parameters": model, "metrics": metrics, "denominators_fruits": denominators,
                                    "heldout_batch_metrics": batch_metrics,
                                    "predictions": predictions}
    reductions = {}
    for target, baseline in (("cultivar_table", "species_table"), ("visual", "visual_without_wrinkle"),
                             ("visual_storage", "visual_storage_without_wrinkle"),
                             ("visual_storage", "visual"), ("visual_audio", "visual")):
        if target in methods and baseline in methods:
            ref = result["methods"][baseline]["metrics"]
            fitted = result["methods"][target]["metrics"]
            reductions[target + "_vs_" + baseline] = {k: v - fitted[k] for k, v in ref.items() if v is not None}
    result["mae_reduction_positive_is_better"] = reductions
    return result


def run(csv_path, holdout_batches, catalog_path=CATALOG, pair_window_minutes=30):
    csv_path, catalog_path = Path(csv_path), Path(catalog_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    rows = _load_table(csv_path, catalog, pair_window_minutes)
    batches = {r["batch_id"] for r in rows}
    held = set(holdout_batches)
    if not held or not held < batches:
        raise ValueError("须预先指定存在的测试批次，并至少保留一个独立训练批次")
    train = [r for r in rows if r["batch_id"] not in held]
    test = [r for r in rows if r["batch_id"] in held]
    audio_rows = [r for r in rows if r["audio_qc"]["status"] == "accepted"]
    protocols = sorted({r["tap_protocol"] for r in audio_rows})
    result = {"schema": 1, "csv_sha256": _digest(csv_path), "catalog_sha256": _digest(catalog_path),
              "catalog_version": catalog.get("catalog_version"), "source_kinds": sorted({r["source_kind"] for r in rows}),
              "synthetic_only": all(r["source_kind"] == "synthetic" for r in rows), "market_validated": False,
              "pair_window_minutes": pair_window_minutes, "held_out_batches": sorted(held),
              "training_batches": sorted(batches - held), "training_fruits": sorted({r["fruit_id"] for r in train}),
              "holdout_fruits": sorted({r["fruit_id"] for r in test}), "audio_qc": [
                  dict(r["audio_qc"], fruit_id=r["fruit_id"], observed_at=r["observed_at"],
                       device_id=r["device_id"], tap_protocol=r["tap_protocol"]) for r in rows],
              "interpretation": "净重除独立外形体积得到密度真值。按果实等权计算 MAE。实测体积下的质量误差仅隔离密度贡献。"
                                "批次留出评估只适用于本表，模型不会自动进入市场估重。"}
    baselines = {"species_table": (), "cultivar_table": ()}
    result["all_paired"] = _evaluate(train, test, baselines)

    def compare(required, methods, allowed_rows=rows):
        valid = [r for r in allowed_rows if all(r.get(f) is not None for f in required)]
        return _evaluate([r for r in valid if r["batch_id"] not in held],
                         [r for r in valid if r["batch_id"] in held], methods)

    visual_methods = dict(baselines, visual_without_wrinkle=VISUAL[:-1], visual=VISUAL)
    result["b06_visual"] = compare(VISUAL, visual_methods)
    full = VISUAL + STORAGE
    result["b06_storage"] = compare(full, dict(visual_methods, visual_storage=full,
                                                visual_storage_without_wrinkle=VISUAL[:-1] + STORAGE))
    result["b07_by_tap_protocol"] = {}
    for protocol in protocols:
        permitted = [r for r in audio_rows if r["tap_protocol"] == protocol]
        subgroup = compare(VISUAL + ACOUSTIC, dict(baselines, visual=VISUAL, acoustic=ACOUSTIC,
                                                  visual_audio=VISUAL + ACOUSTIC), permitted)
        used = [r for r in permitted if all(r.get(f) is not None for f in VISUAL)]
        subgroup["training_devices"] = sorted({r["device_id"] for r in used if r["batch_id"] not in held})
        subgroup["holdout_devices"] = sorted({r["device_id"] for r in used if r["batch_id"] in held})
        subgroup["shared_devices"] = sorted(set(subgroup["training_devices"]) & set(subgroup["holdout_devices"]))
        result["b07_by_tap_protocol"][protocol] = subgroup
    result["b06_status"] = result["b06_storage"]["status"]
    result["b07_status"] = ("offline_evaluated" if any(p["status"] == "offline_evaluated"
                            for p in result["b07_by_tap_protocol"].values()) else "insufficient_paired_audio")
    if result["synthetic_only"]:
        for key in ("b06_status", "b07_status"):
            if result[key] == "offline_evaluated":
                result[key] = "synthetic_validation_only"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="source_kind: measured/public/synthetic；时间用含时区的 ISO 8601。"
        "净重单位克、整果外形体积 mL。image_ref 为同一时点的可追溯原图编号。视觉输入为红色面积比、短长轴比和 0–3 皱缩等级。"
        "可选储藏天数、温度 °C、相对湿度 %。录音采用 CSV 同目录下的相对 WAV 路径，前 80ms 静音，再敲击并保留至少 60ms 衰减。")
    parser.add_argument("--template", type=Path, help="新建空白 CSV 采集模板")
    parser.add_argument("--input", type=Path, help="配对观测 CSV")
    parser.add_argument("--holdout-batch", action="append", default=[], help="预先冻结的测试批次，可多次传入")
    parser.add_argument("--out", type=Path, help="新建 JSON 结果文件")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--pair-window-minutes", type=float, default=30)
    args = parser.parse_args()
    try:
        if args.template:
            with args.template.open("x", encoding="utf-8-sig", newline="") as handle:
                csv.writer(handle).writerow(HEADERS)
            return
        if not args.input or not args.out:
            parser.error("请指定 --input、--holdout-batch 和 --out")
        report = run(args.input, args.holdout_batch, args.catalog, args.pair_window_minutes)
        content = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(content + "\n")
    except (ValueError, OSError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
