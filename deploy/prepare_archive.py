"""Copy only approved aggregate metrics into an OBS staging folder. No network access."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


METHODS = {"typical", "top", "fixed_dual", "budget_rule", "budget_candidate",
           "online_rule", "online_candidate"}
FIELDS = {
    "summary.csv": ("method", "all_n", "outputs_n", "failed_top_n", "failed_side_n",
                    "completed_n", "completed_fraction", "eligible_n", "eligible_completed_n",
                    "eligible_completed_fraction", "equal_budget_k", "requested_side_n",
                    "mae_g", "p90_abs_error_g", "mean_signed_error_g", "timed_n",
                    "p50_seconds", "p95_seconds"),
    "paired.csv": ("candidate", "baseline", "all_n", "both_output_n", "candidate_only_completed",
                   "baseline_only_completed", "both_completed", "neither_completed",
                   "common_candidate_mae_g", "common_baseline_mae_g", "common_delta_mae_g"),
}


def prepare(path, out):
    if path.name not in FIELDS:
        raise ValueError("仅接受评分输出目录中的 summary.csv 或 paired.csv")
    manifest = json.loads((path.parent / "score_manifest.json").read_text(encoding="utf-8"))
    source = manifest.get("source")
    if source not in {"real", "synthetic"}:
        raise ValueError("评分清单缺少来源标记")
    fields = FIELDS[path.name]
    records = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(fields) <= set(reader.fieldnames):
            raise ValueError("汇总文件缺少标准字段")
        for row in reader:
            safe = {"source": source}
            for key in fields:
                raw = row[key]
                if key in {"candidate", "baseline", "method"}:
                    if raw not in METHODS:
                        raise ValueError("未知方法名称")
                    safe[key] = raw
                elif raw == "":
                    safe[key] = ""
                else:
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError("汇总指标出现非有限数")
                    safe[key] = int(value) if value.is_integer() else value
            records.append(safe)
    if not records:
        raise ValueError("文件没有汇总记录")
    target = out / source / path.name
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source",) + fields)
        writer.writeheader()
        writer.writerows(records)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target}\nsource={source}  rows={len(records)}  SHA256={checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="本地暂存目录")
    opts = parser.parse_args()
    try:
        prepare(opts.input, opts.out)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"未生成可归档文件：{error}\n")


if __name__ == "__main__":
    main()
