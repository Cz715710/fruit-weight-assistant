"""Whole strawberry mass from two unordered axes (mm), with no density conversion.

Log-linear least squares on UC Davis maximum width and height, sorted per fruit.
The fitted target includes the calyx. Estimating these dimensions from projected
contours adds error that is not represented in the caliper validation.
"""
import math


METHOD = "strawberry_power"
VERSION = "strawberry-sorted-axes-ucd-v2"
SOURCE = "https://doi.org/10.25338/B8V308"
COEFFICIENT = 0.003108811097846099
MINOR_POWER = 1.5158513291703568
MAJOR_POWER = 0.93243558004019
MINOR_RANGE_MM = (22.0, 51.0)
MAJOR_RANGE_MM = (24.0, 62.0)
MAX_AXIS_RATIO = 49 / 29


def model_entry():
    """Return fresh order metadata. No physical density has been measured here."""
    return {
        "id": VERSION,
        "species": "strawberry",
        "label": "草莓双轴估重",
        "source_type": "size-mass-regression",
        "value_g_ml": None,
        "calibrated": False,
        "citation": "UC Davis 草莓数据库，2018，" + SOURCE,
        "provenance": {
            "url": SOURCE,
            "training_n": 1571,
            "cultivars": 15,
            "target": "带萼整果重量（克）",
            "features": "果体宽高按长短排序（毫米），不含突出果柄",
            "minor_range_mm": list(MINOR_RANGE_MM),
            "major_range_mm": list(MAJOR_RANGE_MM),
            "max_axis_ratio": MAX_AXIS_RATIO,
            "small_size_rule": "低于训练尺寸下界时，按相似形状的体积比例缩小重量。",
            "limitation": "训练使用实测尺寸。果实朝向、遮挡和参照误差会影响照片估重。",
        },
    }


def predict(major_mm, minor_mm):
    """Return an order shape record. Short and long dimensions are interchangeable."""
    # Broad sanity bounds for a single segmented berry, distinct from the
    # empirical support below. Retain smaller berries but flag extrapolations.
    if any(type(x) not in (int, float) or not 5 <= x <= 120 or not math.isfinite(x)
           for x in (major_mm, minor_mm)):
        raise ValueError("草莓单果尺寸异常，请核对参照长度、单位和果实轮廓。")
    minor, major = sorted((minor_mm, major_mm))
    if major > 3 * minor:
        raise ValueError("草莓轮廓过长，请核对果柄和相邻果实是否被计入。")
    inside = (MINOR_RANGE_MM[0] <= minor <= MINOR_RANGE_MM[1]
              and MAJOR_RANGE_MM[0] <= major <= MAJOR_RANGE_MM[1]
              and major / minor <= MAX_AXIS_RATIO)
    grams = COEFFICIENT * minor ** MINOR_POWER * major ** MAJOR_POWER
    # The fitted exponent sum is below three. For smaller fruit, anchor to
    # the lower size boundary at the same aspect ratio and use cubic scaling
    # below that point. This is continuous at the boundary and leaves every
    # in-range prediction unchanged.
    scale = min(1.0, minor / MINOR_RANGE_MM[0], major / MAJOR_RANGE_MM[0])
    grams *= scale ** (3 - MINOR_POWER - MAJOR_POWER)
    return {
        "state": "estimated",
        "model_version": VERSION,
        "weight_g": round(grams, 2),
        "outside_training_range": not inside,
        "small_size_extrapolation": scale < 1.0,
        "calibrated": False,
        "volume_ml": None,
        "shape_factor": None,
    }
