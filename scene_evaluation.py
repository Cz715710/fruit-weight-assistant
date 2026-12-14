"""B04/B05 offline whole-order evaluation, one CSV row per order.

Required columns: order_id,batch_id,fruit_ids,species,scene,hidden_truth,visibility_gate,data_origin.
fruit_ids: all physical fruits (semicolon-separated audit IDs; never model inputs). scene:
loose,transparent_bag,stacked,bagged_stacked. species: apple,orange. hidden_truth: none,partial,
fully_hidden_present,unknown. visibility_gate: pass,retake,weigh (observable before weighing).
data_origin: synthetic,controlled_public,independent_field. Keep origins in separate runs.
Labels: independent_scale in truth_source, a scale reading identifier in truth_id, plus gross_g
and measured tare_g, or net_g and net_method=tared_scale|unbagged. Missing labels are counted.
Optional shared split=train|test; otherwise batches connected by any shared fruit are split as units.
Optional image features: visible_area_cm2,span_x_cm,span_y_cm,visible_count; scale_valid=true.
Optional separate predictions CSV: order_id,model_id,status,prediction_g. status=predicted|abstain.
The file must be frozen before revealing test weights. Its hash is recorded; training provenance
and when the external model actually froze cannot be verified from CSV files alone.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


SCENES = ("loose", "transparent_bag", "stacked", "bagged_stacked")
SPECIES = ("apple", "orange")
HIDDEN = ("none", "partial", "fully_hidden_present", "unknown")
FEATURES = ("visible_area_cm2", "span_x_cm", "span_y_cm", "visible_count")


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV 表头为空或重复")
        result = []
        for row in reader:
            if None in row:
                raise ValueError("CSV 列数超出表头")
            result.append({k: (v or "").strip() for k,v in row.items()})
        return result


def _file_hash(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda:stream.read(65536),b""):
            digest.update(chunk)
        return digest.hexdigest()


def _number(value, field, zero=False):
    if isinstance(value, bool):
        raise ValueError("无效数值 " + field)
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("无效数值 " + field) from None
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("无效数值 " + field)
    return value


def _truth(row):
    present = {k for k in ("gross_g","tare_g","net_g") if row.get(k) not in (None,"")}
    if not present:
        return None
    if row.get("truth_source") != "independent_scale" or not row.get("truth_id"):
        raise ValueError("净重标签缺少独立称量来源或记录 ID")
    if present & {"gross_g","tare_g"}:
        if not {"gross_g","tare_g"} <= present:
            raise ValueError("毛重和实测皮重须成对提供")
        net = _number(row["gross_g"],"gross_g") - _number(row["tare_g"],"tare_g",zero=True)
        if net <= 0:
            raise ValueError("独立去皮净重必须大于零")
        if "net_g" in present and abs(net - _number(row["net_g"], "net_g")) > 0.01:
            raise ValueError("标注净重与毛重减皮重矛盾")
        return net
    if row.get("net_method") not in ("unbagged", "tared_scale"):
        raise ValueError("单独的净重数值需要注明已去皮或裸果称量")
    return _number(row["net_g"],"net_g")


def _features(row):
    if str(row.get("scale_valid","")).lower() not in ("true","1"):
        return None
    if any(row.get(k) in ("",None) for k in FEATURES):
        return None
    numeric = [_number(row[k],k,zero=k=="visible_count") for k in FEATURES]
    if not numeric[-1].is_integer():
        raise ValueError("可见件数须为非负整数")
    return numeric + [float(row["scene"]==s) for s in SCENES] + [float(row["species"]=="orange")]


def _prepare(rows):
    if not rows:
        raise ValueError("订单表为空")
    orders = {}
    for row in rows:
        oid = row.get("order_id")
        if (not oid or oid in orders or not row.get("batch_id") or not row.get("fruit_ids")
                or row.get("scene") not in SCENES or row.get("species") not in SPECIES
                or row.get("hidden_truth") not in HIDDEN or row.get("visibility_gate") not in ("pass","retake","weigh")
                or row.get("data_origin") not in ("synthetic","controlled_public","independent_field")):
            raise ValueError("订单标识重复、组标识缺失或类别字段无效 " + str(oid))
        fruits = [f.strip() for f in row["fruit_ids"].split(";")]
        if not all(fruits) or len(set(fruits)) != len(fruits):
            raise ValueError("完整实物审计清单中含空或重复 ID")
        orders[oid] = dict(row, fruits=fruits, truth=_truth(row), features=_features(row))
    if len({r["data_origin"] for r in orders.values()}) != 1:
        raise ValueError("请分别评估合成、公开受控和独立现场数据")
    return orders


def _partition(orders, seed, test_fraction):
    # Connect all records sharing a batch, fruit, or the same independent scale-reading ID.
    parent={k:k for k in orders}
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    owners={}
    for oid,row in orders.items():
        tokens=[("batch",row["batch_id"])] + [("fruit",f) for f in row["fruits"]]
        if row["truth"] is not None:
            tokens.append(("reading",row["truth_id"]))
        for token in tokens:
            other=owners.setdefault(token,oid)
            parent[root(oid)]=root(other)
    components={}
    for oid in sorted(orders):
        components.setdefault(root(oid),[]).append(oid)
    groups = sorted(components.values())
    if len(groups)<2:
        raise ValueError("至少需要两个不共享批次、实物或称量记录的独立组")
    provided = any(r.get("split") for r in orders.values())
    if provided:
        if any(r.get("split") not in ("train","test") for r in orders.values()):
            raise ValueError("手工划分须覆盖全部订单")
        if any(len({orders[i]["split"] for i in g})>1 for g in groups):
            raise ValueError("训练和测试共享实物、批次或称量记录")
        sets={i:orders[i]["split"] for i in orders}
    else:
        if not 0 < test_fraction < 1:
            raise ValueError("test_fraction 须位于 (0,1)")
        def rank(g):
            return hashlib.sha256(json.dumps([str(seed),g],ensure_ascii=False).encode()).digest()
        ordered=sorted(groups,key=rank)
        n=min(len(groups)-1,max(1,round(len(groups)*test_fraction)))
        sets={i:("test" if index<n else "train") for index,g in enumerate(ordered) for i in g}
    if set(sets.values()) != {"train","test"}:
        raise ValueError("训练组和测试组均须非空")
    group_ids={oid:group[0] for group in groups for oid in group}
    return sets,group_ids


def _fit_ridge(train, alpha):
    # Standardize with labeled training rows only. Intercept is not penalized.
    if not train:
        return None
    alpha=_number(alpha,"ridge_alpha")
    xs=[r["features"] for r in train]
    ys=[r["truth"] for r in train]
    means=[statistics.fmean(col) for col in zip(*xs)]
    scales=[statistics.pstdev(col) or 1 for col in zip(*xs)]
    ymean=statistics.fmean(ys)
    z=[[(a-m)/s for a,m,s in zip(x,means,scales)] for x in xs]
    cols=list(zip(*z))
    system=[]
    for j,col in enumerate(cols):
        line=[sum(a*b for a,b in zip(col,k)) for k in cols]
        line[j]+=alpha
        system.append(line+[sum(a*(y-ymean) for a,y in zip(col,ys))])
    # Positive ridge penalty gives a full-rank normal matrix even with constant or sparse columns.
    for j in range(len(cols)):
        p=max(range(j,len(cols)),key=lambda i:abs(system[i][j]))
        system[j],system[p]=system[p],system[j]
        pivot=system[j][j]
        if not math.isfinite(pivot) or abs(pivot)<1e-12:
            raise ValueError("岭回归方程无法稳定求解；检查特征尺度和惩罚项")
        system[j]=[a/pivot for a in system[j]]
        for k in range(len(cols)):
            if k != j:
                factor=system[k][j]
                system[k]=[a-factor*b for a,b in zip(system[k],system[j])]
    return {"features":[*FEATURES,*SCENES,"is_orange"],"means":means,"scales":scales,
            "intercept_g":ymean,"coefficients":[line[-1] for line in system],"alpha":alpha,
            "n_training_orders":len(train)}


def _ridge(model, features):
    if model is None or features is None:
        return None
    result=model["intercept_g"]+sum(b*(a-m)/s for a,m,s,b in zip(
        features,model["means"],model["scales"],model["coefficients"]))
    return result if math.isfinite(result) and result>0 else None


def _frozen(rows, orders):
    if rows is None:
        return None,None
    identifiers={r.get("model_id") for r in rows}
    if len(identifiers)!=1 or not next(iter(identifiers),None):
        raise ValueError("冻结预测表须包含唯一模型版本")
    lookup={}
    for r in rows:
        i=r.get("order_id")
        status=r.get("status")
        if i not in orders or i in lookup or status not in ("predicted","abstain"):
            raise ValueError("冻结预测表含未知或重复订单或无效状态")
        if status=="abstain" and r.get("prediction_g") not in (None,""):
            raise ValueError("冻结模型拒判时不可填预测重量")
        lookup[i]=_number(r["prediction_g"],"prediction_g") if status=="predicted" else None
    return identifiers.pop(),lookup


def _summary(rows, groups):
    errors=[r["prediction_g"]-r["truth_g"] for r in rows
            if r["prediction_g"] is not None and r["truth_g"] is not None]
    n=len(rows)
    predicted=sum(r["prediction_g"] is not None for r in rows)
    absolute=sorted(abs(x) for x in errors)
    return {"n_orders":n,"n_independent_groups":len({groups[r["order_id"]] for r in rows}),
            "n_predicted":predicted,"n_abstained":n-predicted,"n_with_truth":sum(r["truth_g"] is not None for r in rows),
            "n_scored":len(errors),"output_rate":predicted/n if n else None,
            "mae_g":statistics.fmean(absolute) if absolute else None,
            "mean_signed_error_g":statistics.fmean(errors) if errors else None,
            "p90_absolute_error_g":absolute[math.ceil(.9*len(absolute))-1] if absolute else None,
            "abstention_reasons":dict(Counter(r["reason"] for r in rows if r["prediction_g"] is None))}


def evaluate(rows, frozen=None, *, seed="b04-b05-v1", test_fraction=.25, alpha=1):
    orders=_prepare(rows)
    split,groups=_partition(orders,seed,test_fraction)
    model_id,external=_frozen(frozen,orders)
    train=[r for i,r in orders.items() if split[i]=="train" and r["truth"] is not None
           and r["visibility_gate"]=="pass"]
    median=statistics.median([r["truth"] for r in train]) if train else None
    model=_fit_ridge([r for r in train if r["features"] is not None],alpha)
    methods={"train_median":[], "image_features_ridge":[]}
    if external is not None:
        methods["frozen"]=[]
    for i,r in sorted(orders.items()):
        if split[i]!="test":
            continue
        values={"train_median":median,"image_features_ridge":_ridge(model,r["features"])}
        if external is not None:
            values["frozen"]=external.get(i)
        for method,prediction in values.items():
            reason=None
            if r["visibility_gate"]!="pass":
                prediction=None
                reason=r["visibility_gate"]
            elif prediction is None:
                if method=="frozen":
                    reason="frozen_abstain" if i in external else "missing_frozen_prediction"
                elif method=="image_features_ridge" and r["features"] is None:
                    reason="missing_verified_scale_or_features"
                else:
                    reason="no_fitted_prediction"
            methods[method].append({"order_id":i,"scene":r["scene"],"species":r["species"],
                                    "hidden_truth":r["hidden_truth"],"size":"single" if len(r["fruits"])==1 else "multi",
                                    "prediction_g":prediction,"truth_g":r["truth"],"reason":reason})
    reports={}
    for method,items in methods.items():
        reports[method]={"all":_summary(items,groups),
            "by_scene_species":{s:{sp:_summary([r for r in items if r["scene"]==s and r["species"]==sp],groups)
                                   for sp in SPECIES} for s in SCENES},
            "by_hidden_truth":{h:_summary([r for r in items if r["hidden_truth"]==h],groups) for h in HIDDEN},
            "by_species_order_size":{sp:{size:_summary([r for r in items if r["species"]==sp and r["size"]==size],groups)
                                         for size in ("single","multi")} for sp in SPECIES},
            "orders":items}
    common=set.intersection(*[{r["order_id"] for r in items if r["prediction_g"] is not None and r["truth_g"] is not None}
                              for items in methods.values()])
    payload=json.dumps(sorted(split.items()),separators=(",",":"),ensure_ascii=False).encode()
    return {"data_origin":next(iter(orders.values()))["data_origin"],"split":dict(sorted(split.items())),
            "partition_sha256":hashlib.sha256(payload).hexdigest(),"n_independent_groups":len(set(groups.values())),
            "n_train_groups":len({groups[i] for i in split if split[i]=="train"}),
            "n_test_groups":len({groups[i] for i in split if split[i]=="test"}),"ridge_model":model,
            "frozen_model_id":model_id,"methods":reports,"common_labeled_outputs":{
                k:_summary([r for r in v if r["order_id"] in common],groups) for k,v in methods.items()},
            "scope":"offline_order_benchmark","is_field_acceptance":False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("orders",type=Path)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--seed",default="b04-b05-v1")
    parser.add_argument("--test-fraction",type=float,default=.25)
    parser.add_argument("--alpha",type=float,default=1)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args(argv)
    try:
        result=evaluate(csv_rows(args.orders),csv_rows(args.predictions) if args.predictions else None,
                        seed=args.seed,test_fraction=args.test_fraction,alpha=args.alpha)
        result["orders_sha256"]=_file_hash(args.orders)
        if args.predictions:
            result["predictions_sha256"]=_file_hash(args.predictions)
        text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
        if args.out:
            args.out.write_text(text,encoding="utf-8")
        else:
            print(text)
    except (ValueError,KeyError,OSError,csv.Error) as exc:
        parser.exit(2,str(exc)+"\n")


if __name__=="__main__":
    main()
