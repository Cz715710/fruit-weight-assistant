"""Export real OR practice task evidence from an explicitly selected local service."""
import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener


def main():
    parser = argparse.ArgumentParser(description="导出逐单现场记录；练习和实拍须分别导出")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", required=True, choices=["practice", "real"])
    parser.add_argument("--out", required=True, type=Path, help="未使用的新 CSV 路径")
    args = parser.parse_args()
    base = "http://127.0.0.1:{}".format(args.port)
    opener = build_opener(ProxyHandler({}))
    def fetch(path):
        with opener.open(base + path, timeout=10) as response:
            return json.load(response)
    listing = fetch("/api/tasks")
    tasks = listing if isinstance(listing, list) else listing["tasks"]
    records = []
    for item in tasks:
        if item["mode"] != args.mode:
            continue
        task = fetch("/api/tasks/" + quote(item["id"], safe=""))
        actual, predicted = task.get("truth_g"), task.get("prediction_g")
        records.append(dict(task_id=task["id"], object_id=task["object_id"], mode=task["mode"],
                            model_version=task["model_version"], calibrated=task.get("calibrated"),
                            policy=task["policy"], status=task["status"],
                            followups_requested=task.get("followups_requested"), followups_used=task.get("followups_used"), observations=len(task["observations"]),
                            locked_at=task.get("locked_at"),verified_at=task.get("verified_at"),
                            prediction_g=predicted, truth_g=actual, abs_error_g=task.get("error_g"),
                            signed_error_g=round(predicted - actual, 4) if actual is not None and predicted is not None else None))
    fields = ["task_id","object_id","mode","model_version","calibrated","policy","status","followups_requested","followups_used","locked_at","verified_at",
              "observations","prediction_g","truth_g","abs_error_g","signed_error_g"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            # User-supplied identifiers are display text when imported into a spreadsheet.
            label = str(record["object_id"])
            if label.lstrip().startswith(("=", "+", "-", "@")):
                record["object_id"] = "'" + label
            writer.writerow(record)
    print("已导出", len(records), "条", args.mode, "记录至", args.out)

if __name__ == "__main__":
    main()
