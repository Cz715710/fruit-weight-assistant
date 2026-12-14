"""Train, freeze blind predictions, then score the locked experiment. Python 3.8+."""
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean, median

from model import checked, decide, estimate, fit, load_config, priority

OBS = ("object_id", "batch", "species", "source", "top_width_cm", "top_height_cm",
       "side_width_cm", "side_height_cm", "top_seconds", "side_seconds")
DEV = OBS + ("truth_g",)
TRUTH = ("object_id", "truth_g")
PRED = ("method", "object_id", "batch", "status", "requested_side", "predicted_g", "seconds")
METHODS = ("typical", "top", "fixed_dual", "budget_rule", "budget_candidate",
           "online_rule", "online_candidate")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_table(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or []) != len(fields) or set(reader.fieldnames or []) != set(fields):
            raise ValueError("CSV 表头须严格匹配：" + ",".join(fields))
        rows = []
        for number, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError("CSV 字段数有误，行 " + str(number))
            rows.append({k: v.strip() for k, v in row.items()})
    if not rows:
        raise ValueError("CSV 内没有实物行")
    return rows


def unique_ids(rows):
    ids = [r["object_id"] for r in rows]
    if "" in ids or len(set(ids)) != len(rows):
        raise ValueError("object_id 不能为空或重复，一果一行")
    return set(ids)


def number(value, label, positive=False):
    try:
        n = float(value)
    except ValueError:
        raise ValueError(label + " 应为有效数字")
    if not math.isfinite(n) or (positive and n <= 0):
        raise ValueError(label + " 超出范围")
    return n


def observations(path, training=False):
    rows = read_table(path, DEV if training else OBS)
    unique_ids(rows)
    if any(not r["batch"] or not r["species"] for r in rows):
        raise ValueError("batch 和 species 均为必填项")
    if len({r["species"] for r in rows}) != 1:
        raise ValueError("本次实验只支持同一品种标识")
    if {r["source"] for r in rows} not in ({"real"}, {"synthetic"}):
        raise ValueError("source 应全为 real 或全为 synthetic")
    for r in rows:
        for view in ("top", "side"):
            w, h = r[view + "_width_cm"], r[view + "_height_cm"]
            if bool(w) != bool(h):
                raise ValueError(r["object_id"] + " 的长宽应同时填写或同时留空")
            r[view] = checked((w, h)) if w else None
            raw = r[view + "_seconds"]
            seconds = number(raw, "用时") if raw else None
            if seconds is not None and not 0 <= seconds <= 86400:
                raise ValueError("用时应在 0 至 86400 秒内")
            r[view + "_seconds"] = seconds
        if training:
            r["truth_g"] = number(r["truth_g"], "truth_g", True)
    return rows


def write_table(path, columns, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def train(args):
    if not 0 < args.request_fraction < 1:
        raise ValueError("--request-fraction 应在 0 和 1 之间")
    rows = observations(args.dev, training=True)
    config = fit(rows, args.request_fraction)
    source = rows[0]["source"]
    fingerprint = digest(args.dev)
    ident = hashlib.sha256((fingerprint + "|" + repr(args.request_fraction)).encode()).hexdigest()[:12]
    config.update(version=source + "-v1-" + ident, calibrated=source == "real", source=source,
                  species=rows[0]["species"], train_ids=sorted(r["object_id"] for r in rows),
                  train_batches=sorted({r["batch"] for r in rows}), dev_sha256=fingerprint,
                  request_fraction=args.request_fraction,
                  train_pairs=sum(bool(r["top"] and r["side"]) for r in rows))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, config)
    print("模型已冻结", config["version"], "配对开发实物", config["train_pairs"])


def tie_key(identity):
    return hashlib.sha256(("frozen-ranking-v1:" + identity).encode("utf-8")).hexdigest()


def select_budget(rows, config, policy, budget):
    # Both offline policies see the same first views. Side-view availability never enters ordering.
    eligible = [r for r in rows if r["top"]]
    eligible.sort(key=lambda r: (-priority(r["top"], config, policy), tie_key(r["object_id"])))
    return {r["object_id"] for r in eligible[:budget]}


def forecast(r, method, selected, config):
    requested = False
    if method == "typical":
        value, status, seconds = config["typical_g"], "ok", 0.0
    elif not r["top"]:
        value, status, seconds = None, "failed_top", r["top_seconds"]
    else:
        if method.startswith("budget_"):
            requested = r["object_id"] in selected[method]
        elif method.startswith("online_"):
            requested = decide(r["top"], config, method[7:])
        else:
            requested = method == "fixed_dual"
        seconds = r["top_seconds"]
        if requested:
            seconds = seconds + r["side_seconds"] if None not in (seconds, r["side_seconds"]) else None
        if requested and not r["side"]:
            value, status = None, "failed_side"
        else:
            value = estimate(r["top"], r["side"] if requested else None, config)
            status = "ok"
    return dict(method=method, object_id=r["object_id"], batch=r["batch"], status=status,
                requested_side=int(requested), predicted_g=value, seconds=seconds)


def manifest_path(csv_path):
    return Path(str(csv_path) + ".manifest.json")


def predict(args):
    if args.budget < 0 or not 0 < args.tolerance < 1:
        raise ValueError("预算须为非负整数，评测相对误差门槛须在 0 和 1 之间")
    config = load_config(args.model)
    rows = observations(args.observations)
    if not config["train_ids"] or config["source"] != rows[0]["source"] or config["species"] != rows[0]["species"]:
        raise ValueError("开发和测试须同一来源类型与品种，且使用 train 冻结的模型")
    ids = unique_ids(rows)
    if ids.intersection(config["train_ids"]):
        raise ValueError("开发与测试实物 ID 交叉，拒绝预测")
    out = Path(args.out)
    lock = manifest_path(out)
    if out.exists() or lock.exists():
        raise FileExistsError("目标预测或冻结清单已存在，请为本次实验选用新文件名")
    out.parent.mkdir(parents=True, exist_ok=True)
    selected = {"budget_" + pol: select_budget(rows, config, pol, args.budget)
                for pol in ("candidate", "rule")}
    predictions = [forecast(r, method, selected, config) for r in rows for method in METHODS]
    write_table(out, PRED, predictions)
    try:
        write_json(lock, dict(schema=1, model_version=config["version"], model_sha256=digest(args.model),
                              source=config["source"], species=config["species"], budget=args.budget,
                              tolerance=args.tolerance, predictions_sha256=digest(out),
                              observations_sha256=digest(args.observations), ids=sorted(ids),
                              shared_development_batches=sorted({r["batch"] for r in rows}
                                                                .intersection(config["train_batches"]))))
    except Exception:
        out.unlink()
        raise
    print("冻结预测（尚未揭盲）", out, "清单", lock)


def quantile(values, p):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def avg(values):
    return mean(values) if values else None


def publish_score(out, rows, summaries, contrasts, metadata):
    # Write complete files first. Publication creates files without overwriting;
    # a retry after interruption reuses matching files and finishes the missing ones.
    names = ["per_object.csv", "summary.csv", "paired.csv", "score_manifest.json"]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".score-", dir=str(out)) as temp:
        stage = Path(temp)
        for name, records in zip(names, (rows, summaries, contrasts)):
            write_table(stage / name, list(records[0]), records)
        write_json(stage / names[-1], metadata)
        for name in names:
            if (out / name).exists() and digest(out / name) != digest(stage / name):
                raise FileExistsError("发现不同的既有结果：" + name + "。请使用新目录")
        for name in names:
            try:
                if os.name == "nt":
                    (stage / name).rename(out / name)
                else:
                    os.link(stage / name, out / name)
            except FileExistsError:
                if digest(out / name) != digest(stage / name):
                    raise FileExistsError("结果目录存在同时提交的不同结果，请使用新目录")


def score(args):
    path = Path(args.predictions)
    with manifest_path(path).open(encoding="utf-8") as stream:
        lock = json.load(stream)
    if lock["predictions_sha256"] != digest(path):
        raise ValueError("预测文件摘要与冻结清单不符")
    truth_rows = read_table(args.truth, TRUTH)
    if unique_ids(truth_rows) != set(lock["ids"]):
        raise ValueError("真值名单与冻结测试任务不一致")
    truth = {r["object_id"]: number(r["truth_g"], "truth_g", True) for r in truth_rows}
    rows = read_table(path, PRED)
    lookup = {}
    for r in rows:
        actual = truth[r["object_id"]]
        pred = float(r["predicted_g"]) if r["predicted_g"] else None
        error = None if pred is None else abs(pred - actual)
        rel = None if error is None else error / actual
        r.update(truth_g=actual, abs_error_g=error, rel_error=rel,
                 signed_error_g=None if pred is None else pred - actual,
                 completed=int(rel is not None and rel <= lock["tolerance"]))
        lookup[r["method"], r["object_id"]] = r
    eligible = {i for i in lock["ids"] if lookup["top", i]["status"] == "ok"}
    eligible_n = len(eligible)
    k = min(eligible_n, lock["budget"])
    selected = {method: {i for i in eligible if lookup[method, i]["requested_side"] == "1"}
                for method in ("budget_rule", "budget_candidate")}
    changed = len(selected["budget_rule"] - selected["budget_candidate"])
    if eligible_n == 0:
        distinction = "无合法首拍，无法比较动作选择。"
    elif k == 0:
        distinction = "请求预算为零，本批无法比较动作选择。"
    elif eligible_n <= lock["budget"]:
        distinction = "合法首拍数未超过请求预算，两策略均选全部合法首拍，本批无法区分排序能力。"
    elif changed == 0:
        distinction = "两策略选中同一组果实，本批无法区分排序能力。"
    else:
        distinction = f"两策略各有 {changed} 个请求选在不同实物上；这些实物才提供选择差异的证据。"
    summaries = []
    for method in METHODS:
        group = [lookup[method, identity] for identity in lock["ids"]]
        errors = [r["abs_error_g"] for r in group if r["abs_error_g"] is not None]
        times = [float(r["seconds"]) for r in group if r["seconds"]]
        statuses = Counter(r["status"] for r in group)
        completed = sum(r["completed"] for r in group)
        eligible_completed = sum(lookup[method, i]["completed"] for i in eligible)
        summaries.append(dict(method=method, all_n=len(group), outputs_n=len(errors),
                              failed_top_n=statuses["failed_top"], failed_side_n=statuses["failed_side"],
                              completed_n=completed, completed_fraction=completed / len(group),
                              eligible_n=eligible_n, eligible_completed_n=eligible_completed,
                              eligible_completed_fraction=eligible_completed / eligible_n if eligible_n else None,
                              equal_budget_k=k, equal_budget_selection_note=distinction,
                              requested_side_n=sum(int(r["requested_side"]) for r in group),
                              mae_g=avg(errors), p90_abs_error_g=quantile(errors, 0.90),
                              mean_signed_error_g=avg([r["signed_error_g"] for r in group if r["status"] == "ok"]),
                              timed_n=len(times), p50_seconds=median(times) if times else None,
                              p95_seconds=quantile(times, 0.95)))
    contrasts = []
    for candidate, baseline in (("budget_candidate", "budget_rule"), ("online_candidate", "online_rule"),
                                ("online_candidate", "fixed_dual"), ("online_candidate", "top"),
                                ("online_candidate", "typical")):
        pairs = [(lookup[candidate, i], lookup[baseline, i]) for i in lock["ids"]]
        common = [(l["abs_error_g"], r["abs_error_g"]) for l, r in pairs
                  if l["abs_error_g"] is not None and r["abs_error_g"] is not None]
        eligible_left = sum(lookup[candidate, i]["completed"] for i in eligible)
        eligible_right = sum(lookup[baseline, i]["completed"] for i in eligible)
        contrasts.append(dict(candidate=candidate, baseline=baseline, all_n=len(pairs), both_output_n=len(common),
                              eligible_n=eligible_n, eligible_candidate_completed_n=eligible_left,
                              eligible_baseline_completed_n=eligible_right,
                              eligible_candidate_fraction=eligible_left / eligible_n if eligible_n else None,
                              eligible_baseline_fraction=eligible_right / eligible_n if eligible_n else None,
                              equal_budget_k=k if candidate == "budget_candidate" else None,
                              equal_budget_selection_note=distinction if candidate == "budget_candidate" else "",
                              candidate_only_completed=sum(l["completed"] > r["completed"] for l, r in pairs),
                              baseline_only_completed=sum(l["completed"] < r["completed"] for l, r in pairs),
                              both_completed=sum(l["completed"] and r["completed"] for l, r in pairs),
                              neither_completed=sum(not (l["completed"] or r["completed"]) for l, r in pairs),
                              common_candidate_mae_g=avg([l for l, r in common]),
                              common_baseline_mae_g=avg([r for l, r in common]),
                              common_delta_mae_g=avg([l - r for l, r in common])))
    out = Path(args.out_dir)
    publish_score(out, rows, summaries, contrasts,
                  dict(lock, truth_sha256=digest(args.truth), eligible_n=eligible_n, equal_budget_k=k,
                       different_requests_per_policy=changed, equal_budget_selection_note=distinction))
    print("来源", lock["source"], "模型", lock["model_version"], "容许相对误差", lock["tolerance"])
    print(f"合法首拍 {eligible_n}/{len(lock['ids'])}，同额请求 K={k}。{distinction}")
    for summary in summaries:
        eligible_report = f"{summary['eligible_completed_n']}/{eligible_n}" if eligible_n else "无可评实物"
        print(summary["method"], "全任务达标 {completed_n}/{all_n}，补拍 {requested_side_n}".format(**summary),
              "合法首拍内达标", eligible_report)
    print("逐果结果、方法总表、配对差异及清单已写入", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    tr = commands.add_parser("train", help="从有真值的开发实物冻结模型")
    tr.add_argument("--dev", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--request-fraction", type=float, default=0.4)
    pr = commands.add_parser("predict", help="用不含真值的预留实物观测冻结预测")
    pr.add_argument("--observations", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--budget", type=int, default=8)
    pr.add_argument("--tolerance", type=float, default=0.2)
    sc = commands.add_parser("score", help="核对冻结摘要后揭盲评分")
    sc.add_argument("--predictions", required=True)
    sc.add_argument("--truth", required=True)
    sc.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    try:
        {"train": train, "predict": predict, "score": score}[args.cmd](args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, "错误：" + str(exc) + "\n")


if __name__ == "__main__":
    main()
