from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MarkerSet:
    start: float
    end: float
    threshold_fraction: float
    start_signal: str = "Current"
    end_signal: str = "Current"
    start_threshold: float | None = None
    end_threshold: float | None = None
    start_rule: str = ""
    end_rule: str = ""
    event: str = ""
    profile: str = "IEC 60747-8"


@dataclass(frozen=True, slots=True)
class SwitchingMetrics:
    energy_joule: float
    dv_dt_v_per_s: float
    di_dt_a_per_s: float
    voltage_overshoot_percent: float | None
    current_overshoot_percent: float | None
    quality_score: float
    duration_seconds: float = 0.0
    dv_dt_avg_v_per_s: float = 0.0
    di_dt_avg_a_per_s: float = 0.0
    voltage_overshoot_value: float | None = None
    current_overshoot_value: float | None = None
    voltage_reference: float | None = None
    current_reference: float | None = None
    voltage_peak: float | None = None
    current_peak: float | None = None
    delay_seconds: float | None = None
    transition_seconds: float | None = None
    total_switching_seconds: float | None = None
    timing_rule: str = ""
    di_dt_rule: str = "10-90% robust"
    custom_di_dt_a_per_s: float = 0.0
    custom_dv_dt_v_per_s: float = 0.0
    custom_current_window: tuple[float, float] = (0.67, 1.0)
    custom_voltage_window: tuple[float, float] = (0.50, 0.80)
    slew_window_source: str = "自定义"
    energy_rule: str = ""
    profile: str = ""


@dataclass(frozen=True, slots=True)
class ReverseRecoveryMetrics:
    energy_joule: float
    recovery_seconds: float
    peak_current_ampere: float
    charge_coulomb: float
    di_dt_a_per_s: float
    quality_score: float


IEC_PROFILE = "IEC 60747-8"


_UNIT_FACTOR = {
    "V": 1.0,
    "mV": 1e-3,
    "kV": 1e3,
    "A": 1.0,
    "mA": 1e-3,
    "kA": 1e3,
}


def _smooth(values: np.ndarray) -> np.ndarray:
    clean = _despike_short_runs(values.astype(float, copy=False))
    if clean.size < 7:
        return clean.astype(float, copy=True)
    coefficients = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    return np.convolve(np.pad(clean, 2, mode="edge"), coefficients, mode="valid")


def _despike_short_runs(values: np.ndarray) -> np.ndarray:
    """Replace isolated value spikes before derivative-based slew estimates."""

    if values.size < 7:
        return values.astype(float, copy=True)
    radius = 4
    padded = np.pad(values.astype(float), radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, radius * 2 + 1)
    median = np.median(windows, axis=1)
    mad = np.median(np.abs(windows - median[:, None]), axis=1)
    span = float(np.nanpercentile(values, 95) - np.nanpercentile(values, 5))
    limit = np.maximum(6.0 * 1.4826 * mad, max(span * 0.01, 1e-12))
    flagged = np.abs(values - median) > limit
    result = values.astype(float, copy=True)
    indices = np.flatnonzero(flagged)
    if indices.size:
        boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
        for run in np.split(indices, boundaries):
            if run.size <= 2:
                result[run] = median[run]
    return result


def _robust_peak(values: np.ndarray, direction: float) -> float:
    """Reject isolated pixel/sample noise while preserving a real waveform apex."""

    if values.size < 11:
        return float(np.max(values) if direction >= 0 else np.min(values))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, 5, mode="edge"), 11)
    filtered = np.median(windows, axis=1)
    return float(np.max(filtered) if direction >= 0 else np.min(filtered))


def _stable_levels(values: np.ndarray) -> tuple[float, float]:
    count = values.size
    width = max(3, round(count * 0.10))
    pre_start = min(count - width, max(0, round(count * 0.10)))
    post_start = min(count - width, max(0, round(count * 0.80)))
    pre = float(np.nanmedian(values[pre_start : pre_start + width]))
    post = float(np.nanmedian(values[post_start : post_start + width]))
    return pre, post


def _local_levels(values: np.ndarray, center_index: int) -> tuple[float, float]:
    count = values.size
    if count < 12:
        return _stable_levels(values)
    width = max(6, min(round(count * 0.06), 120))
    gap = max(3, min(round(count * 0.015), 30))
    center_index = min(max(int(center_index), 1), count - 2)
    pre_end = max(width, center_index - gap)
    pre_start = max(0, pre_end - width)
    post_start = min(count - width, center_index + gap)
    post_end = min(count, post_start + width)
    pre = values[pre_start:pre_end]
    post = values[post_start:post_end]
    if np.count_nonzero(np.isfinite(pre)) < 3 or np.count_nonzero(np.isfinite(post)) < 3:
        return _stable_levels(values)
    return float(np.nanmedian(pre)), float(np.nanmedian(post))


def _analysis_levels(values: np.ndarray, center_index: int) -> tuple[float, float]:
    stable = _stable_levels(values)
    local = _local_levels(values, center_index)
    stable_span = abs(stable[1] - stable[0])
    local_span = abs(local[1] - local[0])
    # ponytail: local levels fix same-color cursor/math traces; fall back when
    # the local window lands on ringing and no longer spans the switching edge.
    return stable if stable_span > 0 and local_span < stable_span * 0.25 else local


def _edge_center_index(x: np.ndarray, current: np.ndarray, voltage: np.ndarray | None = None) -> int:
    reference = voltage if voltage is not None else current
    derivative = np.abs(np.gradient(reference, x))
    return int(np.nanargmax(derivative))


def _edge_center_index_for_region(
    x: np.ndarray,
    current: np.ndarray,
    voltage: np.ndarray | None,
    region: str,
) -> int:
    if not region.upper().startswith(("F", "S")):
        return _edge_center_index(x, current, voltage)
    if voltage is not None:
        low, high = np.nanpercentile(voltage, [5, 95])
        level = low + 0.30 * (high - low)
        crossings = np.flatnonzero((voltage[:-1] < level) & (voltage[1:] >= level))
        if crossings.size:
            sample_interval = float(np.nanmedian(np.diff(x))) if x.size > 1 else 0.0
            gap = max(10, round(0.5e-6 / max(sample_interval, 1e-30)))
            clusters = np.split(crossings, np.flatnonzero(np.diff(crossings) > gap) + 1)
            centers = [int(cluster[0]) for cluster in clusters if cluster.size]
            wanted = 1 if region.upper().startswith("S") and len(centers) > 1 else 0
            return centers[min(wanted, len(centers) - 1)]
    reference = voltage if voltage is not None else current
    derivative = np.abs(np.gradient(reference, x))
    strongest = float(np.nanmax(derivative))
    candidates = np.flatnonzero(derivative >= strongest * 0.25)
    if not candidates.size:
        return int(np.nanargmax(derivative))
    sample_interval = float(np.nanmedian(np.diff(x))) if x.size > 1 else 0.0
    gap = max(10, round(0.5e-6 / max(sample_interval, 1e-30)))
    clusters = np.split(candidates, np.flatnonzero(np.diff(candidates) > gap) + 1)
    centers = [int(cluster[np.argmax(derivative[cluster])]) for cluster in clusters if cluster.size]
    if not centers:
        return int(np.nanargmax(derivative))
    wanted = 1 if region.upper().startswith("S") and len(centers) > 1 else 0
    return centers[min(wanted, len(centers) - 1)]


def _crossing_time(
    x: np.ndarray,
    values: np.ndarray,
    threshold: float,
    direction: str,
    *,
    center_index: int,
    prefer: str,
) -> float:
    if direction == "rising":
        candidates = np.flatnonzero((values[:-1] < threshold) & (values[1:] >= threshold))
    else:
        candidates = np.flatnonzero((values[:-1] > threshold) & (values[1:] <= threshold))
    if not candidates.size:
        raise ValueError(f"没有找到 {direction} threshold crossing。")
    if prefer == "before":
        before = candidates[candidates <= center_index]
        index = int(before[-1] if before.size else candidates[0])
    else:
        after = candidates[candidates >= center_index]
        index = int(after[0] if after.size else candidates[-1])
    y1, y2 = float(values[index]), float(values[index + 1])
    if y2 == y1:
        return float(x[index])
    fraction = (threshold - y1) / (y2 - y1)
    return float(x[index] + fraction * (x[index + 1] - x[index]))


def _nearest_level_time(
    x: np.ndarray,
    values: np.ndarray,
    threshold: float,
    *,
    center_index: int,
    prefer: str,
) -> float:
    half_width = max(8, min(values.size // 10, 200))
    if prefer == "before":
        start, stop = max(0, center_index - half_width), center_index + 1
    else:
        start, stop = center_index, min(values.size, center_index + half_width + 1)
    candidates = np.arange(start, stop)
    candidates = candidates[np.isfinite(values[candidates])]
    if not candidates.size:
        raise ValueError("没有找到可用的 slew endpoint。")
    distance = np.abs(values[candidates] - threshold)
    best = candidates[distance <= float(np.min(distance)) + 1e-12]
    index = int(best[-1] if prefer == "before" else best[0])
    return float(x[index])


def _crossing_time_or_endpoint(
    x: np.ndarray,
    values: np.ndarray,
    threshold: float,
    direction: str,
    *,
    center_index: int,
    prefer: str,
    allow_endpoint: bool,
) -> float:
    try:
        return _crossing_time(
            x,
            values,
            threshold,
            direction,
            center_index=center_index,
            prefer=prefer,
        )
    except ValueError:
        if not allow_endpoint:
            raise
        return _nearest_level_time(x, values, threshold, center_index=center_index, prefer=prefer)


def detect_switching_markers(
    x: np.ndarray,
    current: np.ndarray,
    event: str,
    threshold_fraction: float = 0.1,
    *,
    voltage: np.ndarray | None = None,
    gate: np.ndarray | None = None,
    start_threshold_override: float | None = None,
    end_threshold_override: float | None = None,
) -> MarkerSet:
    """Detect IEC 60747-8 energy boundaries using stable 10% levels.

    Turn-on:  start at Id 10%, end at Vds 10%.
    Turn-off: start at Vds 10%, end at Id 10%.
    """
    if (
        x.size < 8
        or current.size != x.size
        or (voltage is not None and voltage.size != x.size)
        or (gate is not None and gate.size != x.size)
    ):
        raise ValueError("曲线点数不足，无法自动检测 Marker。")
    finite = np.isfinite(x) & np.isfinite(current)
    if voltage is not None:
        finite &= np.isfinite(voltage)
    if gate is not None:
        finite &= np.isfinite(gate)
    x = np.asarray(x[finite], dtype=float)
    current = _smooth(np.asarray(current[finite], dtype=float))
    voltage_values = None if voltage is None else _smooth(np.asarray(voltage[finite], dtype=float))
    if x.size < 8:
        raise ValueError("有效曲线点数不足。")

    threshold_fraction = min(max(float(threshold_fraction), 0.01), 0.49)
    if event.lower() in {"reverse recovery", "reverse-recovery", "rr"}:
        derivative = np.gradient(current, x)
        center = int(np.argmax(np.abs(derivative)))
        reverse_negative = derivative[center] < 0
        peak_index = center + int(
            np.argmin(current[center:]) if reverse_negative else np.argmax(current[center:])
        )
        peak = float(current[peak_index])
        start_threshold = 0.0 if start_threshold_override is None else start_threshold_override
        end_threshold = 0.25 * peak if end_threshold_override is None else end_threshold_override
        start = _crossing_time(
            x,
            current,
            start_threshold,
            "falling" if reverse_negative else "rising",
            center_index=peak_index,
            prefer="before",
        )
        end = _crossing_time(
            x,
            current,
            end_threshold,
            "rising" if reverse_negative else "falling",
            center_index=peak_index,
            prefer="after",
        )
        if end <= start:
            raise ValueError("反向恢复 End 不晚于零电流 crossing，请检查电流极性或手动 Marker。")
        return MarkerSet(
            start,
            end,
            0.25,
            "Current",
            "Current",
            float(start_threshold),
            float(end_threshold),
            "I=0 A",
            "Irr 25% (after peak)",
            event,
            "JESD24-10 / Keysight",
        )

    turn_on = event.lower() in {"turn-on", "turn on", "on"}
    center = _edge_center_index(x, current, voltage_values)
    current_pre, current_post = _analysis_levels(current, center)
    current_direction = "rising" if current_post >= current_pre else "falling"

    # CSV callers without a voltage channel retain the useful current 10-90% fallback.
    if voltage_values is None:
        low, high = sorted((current_pre, current_post))
        start_threshold = low + threshold_fraction * (high - low)
        end_threshold = high - threshold_fraction * (high - low)
        start = _crossing_time(x, current, start_threshold, current_direction, center_index=center, prefer="before")
        end = _crossing_time(x, current, end_threshold, current_direction, center_index=center, prefer="after")
        return MarkerSet(
            min(start, end),
            max(start, end),
            threshold_fraction,
            start_threshold=start_threshold,
            end_threshold=end_threshold,
            start_rule=f"I {threshold_fraction:.0%}",
            end_rule=f"I {1.0 - threshold_fraction:.0%}",
            event=event,
            profile=IEC_PROFILE,
        )

    voltage_pre, voltage_post = _analysis_levels(voltage_values, center)
    current_10 = current_pre + threshold_fraction * (current_post - current_pre)
    voltage_10 = voltage_post + threshold_fraction * (voltage_pre - voltage_post)
    if turn_on:
        start_threshold = current_10 if start_threshold_override is None else start_threshold_override
        end_threshold = voltage_10 if end_threshold_override is None else end_threshold_override
        start = _crossing_time(
            x, current, start_threshold, current_direction, center_index=center, prefer="before"
        )
        voltage_direction = "falling" if voltage_post < voltage_pre else "rising"
        end = _crossing_time(
            x, voltage_values, end_threshold, voltage_direction, center_index=center, prefer="after"
        )
        start_signal, end_signal = "Current", "Voltage"
        start_rule, end_rule = f"Id {threshold_fraction:.0%}", f"Vds {threshold_fraction:.0%}"
    else:
        voltage_turnoff_10 = voltage_pre + threshold_fraction * (voltage_post - voltage_pre)
        current_turnoff_10 = current_post + threshold_fraction * (current_pre - current_post)
        start_threshold = voltage_turnoff_10 if start_threshold_override is None else start_threshold_override
        end_threshold = current_turnoff_10 if end_threshold_override is None else end_threshold_override
        voltage_direction = "rising" if voltage_post > voltage_pre else "falling"
        start = _crossing_time(
            x, voltage_values, start_threshold, voltage_direction, center_index=center, prefer="before"
        )
        end = _crossing_time(
            x, current, end_threshold, current_direction, center_index=center, prefer="after"
        )
        start_signal, end_signal = "Voltage", "Current"
        start_rule, end_rule = f"Vds {threshold_fraction:.0%}", f"Id {threshold_fraction:.0%}"

    if end <= start:
        raise ValueError("自动检测得到的 End 不晚于 Start，请检查通道映射或手动 Marker。")
    return MarkerSet(
        start,
        end,
        threshold_fraction,
        start_signal,
        end_signal,
        float(start_threshold),
        float(end_threshold),
        start_rule,
        end_rule,
        event,
        IEC_PROFILE,
    )


def detect_turnoff_wbg_markers(
    x: np.ndarray,
    current: np.ndarray,
    voltage: np.ndarray,
    gate: np.ndarray,
    *,
    gate_threshold: float,
    current_end_threshold: float,
    gate_percent: float = 0.90,
    current_end_percent: float = 0.02,
    region: str = "",
) -> MarkerSet:
    if x.size < 8 or current.size != x.size or voltage.size != x.size or gate.size != x.size:
        raise ValueError("曲线点数不足，无法自动检测 Tek WBG Marker。")
    finite = np.isfinite(x) & np.isfinite(current) & np.isfinite(voltage) & np.isfinite(gate)
    x = np.asarray(x[finite], dtype=float)
    current = _smooth(np.asarray(current[finite], dtype=float))
    voltage = _smooth(np.asarray(voltage[finite], dtype=float))
    gate = _smooth(np.asarray(gate[finite], dtype=float))
    if x.size < 8:
        raise ValueError("有效曲线点数不足。")
    center = _edge_center_index_for_region(x, current, voltage, region)
    current_pre, current_post = _analysis_levels(current, center)
    current_direction = "rising" if current_post >= current_pre else "falling"
    gate_pre, gate_post = _analysis_levels(gate, center)
    gate_direction = "rising" if gate_post >= gate_pre else "falling"
    start = _crossing_time(
        x,
        gate,
        float(gate_threshold),
        gate_direction,
        center_index=center,
        prefer="before",
    )
    end = _crossing_time(
        x,
        current,
        float(current_end_threshold),
        current_direction,
        center_index=center,
        prefer="after",
    )
    if end <= start:
        raise ValueError("Tek WBG Eoff End 不晚于 Start，请检查 Gate/Current 通道或手动 Marker。")
    return MarkerSet(
        start,
        end,
        current_end_percent,
        "Gate",
        "Current",
        float(gate_threshold),
        float(current_end_threshold),
        f"Vgs {gate_percent:.0%}",
        f"Id {current_end_percent:.0%}",
        "Turn-off",
        "截图曲线 + Tek WBG SET",
    )


def detect_wbg_reference_markers(
    x: np.ndarray,
    current: np.ndarray,
    voltage: np.ndarray,
    gate: np.ndarray,
    event: str,
) -> MarkerSet:
    """Apply the fixed Tek percentage rules when no SET file is available."""

    finite = np.isfinite(x) & np.isfinite(current) & np.isfinite(voltage) & np.isfinite(gate)
    x = np.asarray(x[finite], dtype=float)
    current = _smooth(np.asarray(current[finite], dtype=float))
    voltage = _smooth(np.asarray(voltage[finite], dtype=float))
    gate = _smooth(np.asarray(gate[finite], dtype=float))
    if x.size < 8:
        raise ValueError("有效曲线点数不足，无法计算 ZIP 规则参考值。")
    center = _edge_center_index(x, current, voltage)
    i_pre, i_post = _analysis_levels(current, center)
    v_pre, v_post = _analysis_levels(voltage, center)
    g_pre, g_post = _analysis_levels(gate, center)
    turn_on = event.lower() in {"turn-on", "turn on", "on"}
    if turn_on:
        start_threshold = g_pre + 0.10 * (g_post - g_pre)
        end_threshold = v_post + 0.02 * (v_pre - v_post)
        start = _crossing_time(x, gate, start_threshold, "rising", center_index=center, prefer="before")
        end = _crossing_time(x, voltage, end_threshold, "falling", center_index=center, prefer="after")
        start_rule, end_rule = "Vgs 10%", "Vds 2%"
        end_signal = "Voltage"
    else:
        start_threshold = g_post + 0.90 * (g_pre - g_post)
        end_threshold = i_post + 0.02 * (i_pre - i_post)
        start = _crossing_time(x, gate, start_threshold, "falling", center_index=center, prefer="before")
        end = _crossing_time(x, current, end_threshold, "falling", center_index=center, prefer="after")
        start_rule, end_rule = "Vgs 90%", "Id 2%"
        end_signal = "Current"
    if end <= start:
        raise ValueError("ZIP 规则参考值的 End 不晚于 Start，请检查 Gate/Voltage/Current 通道。")
    return MarkerSet(
        start,
        end,
        0.02,
        "Gate",
        end_signal,
        float(start_threshold),
        float(end_threshold),
        start_rule,
        end_rule,
        event,
        "ZIP 规则参考（截图/CSV，无 SET）",
    )


def _slew_metrics(
    x: np.ndarray,
    values: np.ndarray,
    initial: float,
    final: float,
    low_fraction: float = 0.10,
    high_fraction: float = 0.90,
    *,
    center_index: int | None = None,
) -> tuple[float, float]:
    low_fraction, high_fraction = sorted((float(low_fraction), float(high_fraction)))
    low_fraction, high_fraction = max(0.0, low_fraction), min(1.0, high_fraction)
    if high_fraction - low_fraction < 0.01:
        raise ValueError("Slew 百分比窗口至少需要相差 1%。")
    stable_low, stable_high = sorted((initial, final))
    span = max(stable_high - stable_low, 1e-30)
    low_level = stable_low + low_fraction * span
    high_level = stable_low + high_fraction * span
    direction = "rising" if final >= initial else "falling"
    derivative = np.abs(np.gradient(values, x))
    center = int(np.argmax(derivative)) if center_index is None else int(center_index)
    center = min(max(center, 1), x.size - 2)
    try:
        if direction == "rising":
            first_level, second_level = low_level, high_level
            first_fraction, second_fraction = low_fraction, high_fraction
        else:
            first_level, second_level = high_level, low_level
            first_fraction, second_fraction = high_fraction, low_fraction
        first = _crossing_time_or_endpoint(
            x,
            values,
            first_level,
            direction,
            center_index=center,
            prefer="before",
            allow_endpoint=first_fraction <= 0.001 or first_fraction >= 0.999,
        )
        second = _crossing_time_or_endpoint(
            x,
            values,
            second_level,
            direction,
            center_index=center,
            prefer="after",
            allow_endpoint=second_fraction <= 0.001 or second_fraction >= 0.999,
        )
        start, end = sorted((first, second))
        if end <= start:
            raise ValueError("Slew endpoint 重合。")
        window = (x >= start) & (x <= end)
        average = abs(high_level - low_level) / max(end - start, 1e-30)
    except ValueError:
        window = (values >= low_level) & (values <= high_level)
        average = 0.0
    indices = np.flatnonzero(window)
    if not indices.size:
        return 0.0, 0.0
    window_derivative = derivative[indices]
    window_derivative = window_derivative[np.isfinite(window_derivative)]
    if not window_derivative.size:
        return 0.0, 0.0
    maximum = float(
        np.max(window_derivative)
        if window_derivative.size < 8
        else np.nanpercentile(window_derivative, 96)
    )
    maximum = max(maximum, average)
    return maximum, float(average)


def calculate_switching_metrics(
    x_seconds: np.ndarray,
    voltage: np.ndarray,
    voltage_unit: str,
    current: np.ndarray,
    current_unit: str,
    markers: MarkerSet,
    *,
    event: str = "Turn-on",
    gate: np.ndarray | None = None,
    gate_unit: str = "V",
    current_slew_window: tuple[float, float] = (0.67, 1.0),
    voltage_slew_window: tuple[float, float] = (0.50, 0.80),
    slew_window_source: str = "自定义",
    voltage_confidence: float = 1.0,
    current_confidence: float = 1.0,
    turnon_timing_signal: str = "VDS",
    turnon_timing_rule: str = "",
    turnoff_gate_threshold: float | None = None,
    turnoff_current_high_threshold: float | None = None,
    turnoff_current_low_threshold: float | None = None,
    turnoff_transition_signal: str = "ID",
    turnoff_transition_start_threshold: float | None = None,
    turnoff_transition_end_threshold: float | None = None,
    turnoff_timing_rule: str = "",
    timing_source: str = "IEC/Keysight",
) -> SwitchingMetrics:
    voltage_si = np.asarray(voltage, dtype=float) * _UNIT_FACTOR.get(voltage_unit, 1.0)
    current_si = np.asarray(current, dtype=float) * _UNIT_FACTOR.get(current_unit, 1.0)
    gate_si = None if gate is None else np.asarray(gate, dtype=float) * _UNIT_FACTOR.get(gate_unit, 1.0)
    finite = np.isfinite(x_seconds) & np.isfinite(voltage_si) & np.isfinite(current_si)
    if gate_si is not None:
        finite &= np.isfinite(gate_si)
    x_all = np.asarray(x_seconds[finite], dtype=float)
    v_all = _smooth(voltage_si[finite])
    i_all = _smooth(current_si[finite])
    g_all = None if gate_si is None else _smooth(gate_si[finite])
    window = (x_all >= markers.start) & (x_all <= markers.end)
    if np.count_nonzero(window) < 3:
        raise ValueError("Marker 区间内有效点不足。")
    x = x_all[window]
    v = v_all[window]
    i = i_all[window]
    energy = float(abs(np.trapezoid(v * i, x)))

    center_index = int(np.searchsorted(x_all, (markers.start + markers.end) / 2.0))
    center_index = min(max(center_index, 1), x_all.size - 2)
    v_pre, v_post = _analysis_levels(v_all, center_index)
    i_pre, i_post = _analysis_levels(i_all, center_index)
    dv_dt, dv_dt_avg = _slew_metrics(x_all, v_all, v_pre, v_post, center_index=center_index)
    di_dt, di_dt_avg = _slew_metrics(x_all, i_all, i_pre, i_post, center_index=center_index)
    custom_di_dt = _slew_metrics(
        x_all, i_all, i_pre, i_post, *current_slew_window, center_index=center_index
    )[1]
    custom_dv_dt = _slew_metrics(
        x_all, v_all, v_pre, v_post, *voltage_slew_window, center_index=center_index
    )[1]

    delay: float | None = None
    transition: float | None = None
    total_switching: float | None = None
    timing_rule = ""
    if g_all is not None:
        g_pre, g_post = _stable_levels(g_all)
        center = int(np.searchsorted(x_all, (markers.start + markers.end) / 2.0))
        center = min(max(center, 1), x_all.size - 2)
        try:
            turn_on = event.lower() in {"turn-on", "turn on", "on"}
            gate_direction = "rising" if g_post >= g_pre else "falling"
            if turn_on:
                gate_level = g_pre + 0.10 * (g_post - g_pre)
                gate_time = _crossing_time(
                    x_all, g_all, gate_level, gate_direction, center_index=center, prefer="before"
                )
                use_current = turnon_timing_signal.upper() == "ID"
                timing_values = i_all if use_current else v_all
                timing_pre = i_pre if use_current else v_pre
                timing_post = i_post if use_current else v_post
                timing_direction = "rising" if timing_post >= timing_pre else "falling"
                first_level = timing_pre + 0.10 * (timing_post - timing_pre)
                second_level = timing_pre + 0.90 * (timing_post - timing_pre)
                delay_end = transition_start = _crossing_time(
                    x_all,
                    timing_values,
                    first_level,
                    timing_direction,
                    center_index=int(np.searchsorted(x_all, gate_time)),
                    prefer="after",
                )
                transition_end = _crossing_time(
                    x_all,
                    timing_values,
                    second_level,
                    timing_direction,
                    center_index=int(np.searchsorted(x_all, transition_start)),
                    prefer="after",
                )
                timing_rule = turnon_timing_rule or "IEC: td(on) Vgs10→Vds90；tr Vds90→Vds10"
            else:
                gate_level = (
                    float(turnoff_gate_threshold)
                    if turnoff_gate_threshold is not None
                    else g_post + 0.90 * (g_pre - g_post)
                )
                gate_time = _crossing_time(
                    x_all, g_all, gate_level, gate_direction, center_index=center, prefer="before"
                )
                current_direction = "rising" if i_post >= i_pre else "falling"
                current_90 = (
                    float(turnoff_current_high_threshold)
                    if turnoff_current_high_threshold is not None
                    else i_post + 0.90 * (i_pre - i_post)
                )
                current_10 = (
                    float(turnoff_current_low_threshold)
                    if turnoff_current_low_threshold is not None
                    else i_post + 0.10 * (i_pre - i_post)
                )
                delay_end = _crossing_time(
                    x_all, i_all, current_90, current_direction, center_index=center, prefer="after"
                )
                transition_values = v_all if turnoff_transition_signal.upper() == "VDS" else i_all
                transition_pre = v_pre if turnoff_transition_signal.upper() == "VDS" else i_pre
                transition_post = v_post if turnoff_transition_signal.upper() == "VDS" else i_post
                transition_direction = "rising" if transition_post >= transition_pre else "falling"
                transition_start_level = (
                    float(turnoff_transition_start_threshold)
                    if turnoff_transition_start_threshold is not None
                    else current_90
                )
                transition_end_level = (
                    float(turnoff_transition_end_threshold)
                    if turnoff_transition_end_threshold is not None
                    else current_10
                )
                transition_start = _crossing_time(
                    x_all,
                    transition_values,
                    transition_start_level,
                    transition_direction,
                    center_index=int(np.searchsorted(x_all, gate_time)),
                    prefer="after",
                )
                transition_end = _crossing_time(
                    x_all,
                    transition_values,
                    transition_end_level,
                    transition_direction,
                    center_index=int(np.searchsorted(x_all, transition_start)),
                    prefer="after",
                )
                timing_rule = turnoff_timing_rule or (
                    f"{timing_source}: td(off) Vgs90→Id90；tf Id90→Id10"
                )
            raw_delay = delay_end - gate_time
            raw_transition = transition_end - transition_start
            raw_total = transition_end - gate_time
            if raw_delay < 0 or raw_transition <= 0 or raw_total <= 0:
                raise ValueError("Gate timing is outside the switching interval.")
            delay = raw_delay
            transition = raw_transition
            total_switching = raw_total
        except ValueError:
            pass

    turn_on = event.lower() in {"turn-on", "turn on", "on"}
    total_span = float(x_all[-1] - x_all[0])
    overshoot_end = markers.end + total_span * 0.20
    overshoot_window = (x_all >= markers.start) & (x_all <= overshoot_end)
    voltage_percent: float | None = None
    current_percent: float | None = None
    voltage_value: float | None = None
    current_value: float | None = None
    voltage_peak: float | None = None
    current_peak: float | None = None
    voltage_reference: float | None = None
    current_reference: float | None = None
    if turn_on:
        current_reference = float(i_post)
        direction = 1.0 if current_reference >= i_pre else -1.0
        current_peak = _robust_peak(i_all[overshoot_window], direction)
        current_value = max(0.0, direction * (current_peak - current_reference))
        if abs(current_reference) > 1e-12:
            current_percent = current_value / abs(current_reference) * 100.0
    else:
        voltage_reference = float(v_post)
        direction = 1.0 if voltage_reference >= v_pre else -1.0
        voltage_peak = _robust_peak(v_all[overshoot_window], direction)
        voltage_value = max(0.0, direction * (voltage_peak - voltage_reference))
        if abs(voltage_reference) > 1e-12:
            voltage_percent = voltage_value / abs(voltage_reference) * 100.0

    interval_quality = min(1.0, np.count_nonzero(window) / max(10, len(x_all) * 0.02))
    pre_width = max(3, round(len(v_all) * 0.1))
    baseline_noise = (
        np.std(v_all[:pre_width]) / max(abs(v_pre - v_post), 1e-30)
        + np.std(i_all[:pre_width]) / max(abs(i_pre - i_post), 1e-30)
    ) / 2
    baseline_quality = float(np.exp(-5.0 * baseline_noise))
    quality = min(
        max((voltage_confidence + current_confidence) / 2 * interval_quality * baseline_quality, 0.0),
        1.0,
    )
    return SwitchingMetrics(
        energy,
        dv_dt,
        di_dt,
        voltage_percent,
        current_percent,
        quality,
        duration_seconds=float(markers.end - markers.start),
        dv_dt_avg_v_per_s=dv_dt_avg,
        di_dt_avg_a_per_s=di_dt_avg,
        voltage_overshoot_value=voltage_value,
        current_overshoot_value=current_value,
        voltage_reference=voltage_reference,
        current_reference=current_reference,
        voltage_peak=voltage_peak,
        current_peak=current_peak,
        delay_seconds=delay,
        transition_seconds=transition,
        total_switching_seconds=total_switching,
        timing_rule=timing_rule,
        di_dt_rule="10-90% robust",
        custom_di_dt_a_per_s=custom_di_dt,
        custom_dv_dt_v_per_s=custom_dv_dt,
        custom_current_window=tuple(sorted(current_slew_window)),
        custom_voltage_window=tuple(sorted(voltage_slew_window)),
        slew_window_source=slew_window_source,
        energy_rule=f"{markers.start_rule}→{markers.end_rule}",
        profile=markers.profile,
    )


def calculate_reverse_recovery_metrics(
    x_seconds: np.ndarray,
    voltage: np.ndarray,
    voltage_unit: str,
    current: np.ndarray,
    current_unit: str,
    markers: MarkerSet,
    *,
    voltage_confidence: float = 1.0,
    current_confidence: float = 1.0,
) -> ReverseRecoveryMetrics:
    """Keysight practical JESD24-10 extraction: I=0 to 25% Irr after peak."""

    voltage_si = np.asarray(voltage, dtype=float) * _UNIT_FACTOR.get(voltage_unit, 1.0)
    current_si = np.asarray(current, dtype=float) * _UNIT_FACTOR.get(current_unit, 1.0)
    finite = np.isfinite(x_seconds) & np.isfinite(voltage_si) & np.isfinite(current_si)
    x = np.asarray(x_seconds[finite], dtype=float)
    voltage_values = _smooth(voltage_si[finite])
    current_values = _smooth(current_si[finite])
    window = (x >= markers.start) & (x <= markers.end)
    if np.count_nonzero(window) < 3:
        raise ValueError("反向恢复 Marker 区间内有效点不足。")

    x_window = x[window]
    voltage_window = voltage_values[window]
    current_window = current_values[window]
    peak_index = int(np.argmax(np.abs(current_window)))
    peak_current = float(abs(current_window[peak_index]))
    charge = float(abs(np.trapezoid(current_window, x_window)))
    energy = float(abs(np.trapezoid(voltage_window * current_window, x_window)))
    derivative = np.gradient(current_window, x_window)
    di_dt = float(np.max(np.abs(derivative[: peak_index + 1])))
    interval_quality = min(1.0, np.count_nonzero(window) / max(8, len(x) * 0.01))
    quality = min(max((voltage_confidence + current_confidence) / 2 * interval_quality, 0.0), 1.0)
    return ReverseRecoveryMetrics(
        energy,
        float(markers.end - markers.start),
        peak_current,
        charge,
        di_dt,
        quality,
    )
