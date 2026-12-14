"""Resolve fruit IDs against the detector's immutable preview, in original image order."""


def resolve(instances, requested, density_options):
    if not isinstance(requested, list) or not requested:
        raise ValueError("请至少选一颗水果。")
    if not isinstance(instances, list) or len(requested) > len(instances):
        raise ValueError("请从当前照片中选择水果。")
    if not all(isinstance(key, str) and 0 < len(key) <= 64 and key.strip() for key in requested):
        raise ValueError("水果编号无效，请重新选择。")
    ids = set(requested)
    if len(ids) != len(requested):
        raise ValueError("同一颗水果只能选择一次。")
    selected = [item for item in instances if item.get("instance_id") in ids]
    if len(selected) != len(ids) or {item["instance_id"] for item in selected} != ids:
        raise ValueError("照片中找不到对应的水果，或编号有重复。请重新选择。")
    species = selected[0].get("label")
    if any(item.get("label") != species for item in selected):
        raise ValueError("一次只能估一种水果，请选择同一品类。")
    if not species or not density_options.get(species):
        raise ValueError("暂不支持这个品类的估重，请选择其他水果。")
    if any(item.get("truncated") is True for item in selected):
        raise ValueError("有水果未拍全，请选择完整入镜的水果。")
    if any(item.get("quality_ok") is False or not item.get("mask")
           or item.get("confidence") is None for item in selected):
        raise ValueError("请选择轮廓清晰的水果。")
    return species, selected
