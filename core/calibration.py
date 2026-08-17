from __future__ import annotations

import math

from models.calibration_model import TimeCalibration


TIME_UNIT_TO_SECONDS = {
    "ps": 1e-12,
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
}
MIN_CALIBRATION_SPAN_PIXELS = 10.0


class CalibrationError(ValueError):
    pass


def time_to_seconds(value: float, unit: str) -> float:
    if not math.isfinite(value):
        raise CalibrationError("时间值必须是有限数字。")
    try:
        factor = TIME_UNIT_TO_SECONDS[unit]
    except KeyError as exc:
        raise CalibrationError(f"不支持的时间单位：{unit}") from exc
    return value * factor


def _validate_mapping(x1: float, time1: float, x2: float, time2: float) -> None:
    values = (x1, time1, x2, time2)
    if not all(math.isfinite(value) for value in values):
        raise CalibrationError("校准点必须是有限数字。")
    if abs(x2 - x1) < MIN_CALIBRATION_SPAN_PIXELS:
        raise CalibrationError(f"两个校准点至少需要相距 {MIN_CALIBRATION_SPAN_PIXELS:g} px。")
    if time2 == time1:
        raise CalibrationError("两个校准点的时间不能相同。")
    if (time2 - time1) / (x2 - x1) <= 0:
        raise CalibrationError("时间必须从左向右递增，请检查点击顺序和输入值。")


def calibrate_adjacent_div(
    x1_pixel: float,
    x2_pixel: float,
    time_per_div_value: float,
    time_unit: str,
    roi_left_pixel: float,
) -> TimeCalibration:
    """用两条相邻主网格线求比例，并令 Waveform ROI 左边界为 t=0。"""
    time_per_div_seconds = time_to_seconds(time_per_div_value, time_unit)
    if time_per_div_seconds <= 0:
        raise CalibrationError("Time/div 必须大于 0。")

    left, right = sorted((float(x1_pixel), float(x2_pixel)))
    pixel_span = right - left
    if pixel_span < MIN_CALIBRATION_SPAN_PIXELS:
        raise CalibrationError(f"两条网格线至少需要相距 {MIN_CALIBRATION_SPAN_PIXELS:g} px。")

    seconds_per_pixel = time_per_div_seconds / pixel_span
    time_left = (left - roi_left_pixel) * seconds_per_pixel
    return TimeCalibration(
        source="adjacent_div",
        x1_pixel=left,
        time1_seconds=time_left,
        x2_pixel=right,
        time2_seconds=time_left + time_per_div_seconds,
    )


def calibrate_two_time_points(
    x1_pixel: float,
    time1_value: float,
    x2_pixel: float,
    time2_value: float,
    time_unit: str,
) -> TimeCalibration:
    """用两个已知时间点同时校准时间比例和时间原点。"""
    time1_seconds = time_to_seconds(time1_value, time_unit)
    time2_seconds = time_to_seconds(time2_value, time_unit)
    _validate_mapping(x1_pixel, time1_seconds, x2_pixel, time2_seconds)
    return TimeCalibration(
        source="two_point",
        x1_pixel=float(x1_pixel),
        time1_seconds=time1_seconds,
        x2_pixel=float(x2_pixel),
        time2_seconds=time2_seconds,
    )


def scale_difference_percent(first: TimeCalibration, second: TimeCalibration) -> float:
    """返回两次时间比例的相对差异，供自动/手动校准一致性告警使用。"""
    reference = abs(first.seconds_per_pixel)
    if reference == 0:
        raise CalibrationError("参考校准的时间比例不能为 0。")
    return abs(second.seconds_per_pixel - first.seconds_per_pixel) / reference * 100.0
