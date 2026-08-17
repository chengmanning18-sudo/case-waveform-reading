from __future__ import annotations

import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.scope_setup import (
    WbgDdtSetting,
    WbgMeasurementSetting,
    load_record_length,
    load_wbg_ddt_settings,
    load_wbg_measurements,
)
from core.switching_analysis import detect_turnoff_wbg_markers


@dataclass(frozen=True, slots=True)
class WfmDdtResult:
    value_per_s: float
    channel: str
    window: tuple[float, float]
    absolute: tuple[float, float]
    edge: str


@dataclass(frozen=True, slots=True)
class WfmSwitchingResult:
    event: str
    energy_joule: float
    voltage_peak: float | None
    current_peak: float | None
    delay_seconds: float
    transition_seconds: float
    total_switching_seconds: float
    energy_rule: str
    timing_rule: str
    start_seconds: float
    end_seconds: float


WfmTurnoffResult = WfmSwitchingResult


@dataclass(frozen=True, slots=True)
class _ThresholdPair:
    slope_per_s: float
    start: float
    end: float


def _wfm_channel(zip_path: Path, channel: str) -> tuple[np.ndarray, np.ndarray]:
    name = f"{channel.lower()}.wfm"
    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read(name)

    version = struct.unpack_from("8s", data, 2)[0]
    curve_offset = struct.unpack_from("<i", data, 16)[0]
    volts_per_count = struct.unpack_from("<d", data, 168)[0]
    vertical_offset = struct.unpack_from("<d", data, 176)[0]
    sample_interval = struct.unpack_from("<d", data, 536 if version == b":WFM#002" else 488)[0]
    bytes_per_sample = struct.unpack_from("b", data, 15)[0]
    code = struct.unpack_from("<i", data, 240)[0]
    if bytes_per_sample != 2 or code != 0 or sample_interval <= 0:
        raise ValueError("Unsupported WFM sample format.")

    available = (len(data) - curve_offset) // bytes_per_sample
    record_length = load_record_length(zip_path) or available
    count = min(max(int(record_length), 0), available)
    raw = np.frombuffer(data, dtype="<i2", count=count, offset=curve_offset).astype(float)
    x = np.arange(count, dtype=float) * sample_interval
    return x, raw * volts_per_count + vertical_offset


def _interpolated_time(x: np.ndarray, values: np.ndarray, index: int, level: float) -> float:
    y1, y2 = float(values[index]), float(values[index + 1])
    if y2 == y1:
        return float(x[index])
    fraction = (level - y1) / (y2 - y1)
    return float(x[index] + fraction * (x[index + 1] - x[index]))


def _threshold_pairs(
    x: np.ndarray,
    values: np.ndarray,
    low: float,
    high: float,
    direction: str,
) -> list[_ThresholdPair]:
    if direction == "falling":
        first_crossings = np.flatnonzero((values[:-1] > high) & (values[1:] <= high))
        second_crossings = np.flatnonzero((values[:-1] > low) & (values[1:] <= low))
        first_level, second_level = high, low
    else:
        first_crossings = np.flatnonzero((values[:-1] < low) & (values[1:] >= low))
        second_crossings = np.flatnonzero((values[:-1] < high) & (values[1:] >= high))
        first_level, second_level = low, high

    pairs: list[_ThresholdPair] = []
    for first in first_crossings:
        after = second_crossings[second_crossings >= first]
        if not after.size:
            continue
        second = int(after[0])
        start = _interpolated_time(x, values, int(first), first_level)
        end = _interpolated_time(x, values, second, second_level)
        duration = abs(end - start)
        if 0 < duration <= 5e-6:
            pairs.append(_ThresholdPair(abs(high - low) / duration, min(start, end), max(start, end)))
    return sorted(pairs, key=lambda item: item.start)


def _select_pair(pairs: list[_ThresholdPair], region: str) -> _ThresholdPair | None:
    if not pairs:
        return None
    strongest = max(pair.slope_per_s for pair in pairs)
    useful = [pair for pair in pairs if pair.slope_per_s >= strongest * 0.25] or pairs
    clusters: list[list[_ThresholdPair]] = []
    for pair in useful:
        if not clusters or pair.start - clusters[-1][-1].start > 0.5e-6:
            clusters.append([pair])
        else:
            clusters[-1].append(pair)
    wanted = 1 if region.upper().startswith("S") and len(clusters) > 1 else 0
    return clusters[min(wanted, len(clusters) - 1)][0]


def calculate_wfm_ddt(zip_path: str | Path, signal: str) -> WfmDdtResult | None:
    settings = load_wbg_ddt_settings(zip_path)
    setting: WbgDdtSetting | None = settings.get(signal.lower())
    if setting is None or setting.absolute is None or not setting.source:
        return None
    x, values = _wfm_channel(Path(zip_path), setting.source)
    low, high = setting.absolute
    edge = setting.edge.upper()
    directions = ["falling"] if edge == "FALL" else ["rising"] if edge == "RISE" else ["rising", "falling"]
    candidates = [
        (direction, pair)
        for direction in directions
        for pair in [_select_pair(_threshold_pairs(x, values, low, high, direction), setting.region)]
        if pair is not None
    ]
    if not candidates:
        return None
    direction, pair = max(candidates, key=lambda item: item[1].slope_per_s)
    return WfmDdtResult(
        pair.slope_per_s,
        setting.source,
        setting.window,
        setting.absolute,
        direction,
    )


_EVENT_DIRECTIONS = {
    "Turn-on": {"VGS": "rising", "ID": "rising", "VDS": "falling"},
    "Turn-off": {"VGS": "falling", "ID": "falling", "VDS": "rising"},
}
_SIGNAL_LABELS = {"VGS": "Vgs", "ID": "Id", "VDS": "Vds"}
_SIGNAL_UNITS = {"VGS": "V", "ID": "A", "VDS": "V"}


def _crossing_times(
    x: np.ndarray,
    values: np.ndarray,
    level: float,
    direction: str,
) -> np.ndarray:
    if direction == "falling":
        indices = np.flatnonzero((values[:-1] > level) & (values[1:] <= level))
    else:
        indices = np.flatnonzero((values[:-1] < level) & (values[1:] >= level))
    return np.asarray([_interpolated_time(x, values, int(index), level) for index in indices])


def _measurement_times(
    setting: WbgMeasurementSetting,
    x: np.ndarray,
    signals: dict[str, np.ndarray],
    anchor: float,
    directions: dict[str, str],
    *,
    nearest_start: bool = False,
) -> tuple[float, float]:
    start_direction = directions[setting.start_signal]
    end_direction = directions[setting.end_signal]
    starts = _crossing_times(x, signals[setting.start_signal], setting.start_absolute, start_direction)
    if nearest_start:
        start = float(starts[np.argmin(np.abs(starts - anchor))])
    else:
        start = float(starts[starts >= anchor][0])
    ends = _crossing_times(x, signals[setting.end_signal], setting.end_absolute, end_direction)
    return start, float(ends[ends >= start][0])


def _threshold_rule(setting: WbgMeasurementSetting) -> str:
    def endpoint(signal: str, value: float) -> str:
        return f"{_SIGNAL_LABELS[signal]} {value:g} {_SIGNAL_UNITS[signal]}"

    return f"{endpoint(setting.start_signal, setting.start_absolute)}→{endpoint(setting.end_signal, setting.end_absolute)}"


def calculate_wfm_turnoff(zip_path: str | Path) -> WfmTurnoffResult | None:
    """Calculate Tek WBG turn-off values from the raw WFM and its SET thresholds."""

    path = Path(zip_path)
    measurements = load_wbg_measurements(path)
    eoff = measurements.get("WBGEOFF")
    tdoff = measurements.get("WBGTDOFF")
    tf = measurements.get("WBGTF")
    if eoff is None or tdoff is None or tf is None or eoff.start_signal != "VGS":
        return None
    if any(
        signal not in _EVENT_DIRECTIONS["Turn-off"]
        for setting in (eoff, tdoff, tf)
        for signal in (setting.start_signal, setting.end_signal)
    ):
        return None
    try:
        x, voltage = _wfm_channel(path, eoff.sources[0])
        _, current = _wfm_channel(path, eoff.sources[1])
        _, gate = _wfm_channel(path, eoff.sources[2])
        signals = {"VDS": voltage, "ID": current, "VGS": gate}
        approximate = detect_turnoff_wbg_markers(
            x,
            current,
            voltage,
            gate,
            gate_threshold=eoff.start_absolute,
            current_end_threshold=eoff.end_absolute,
            gate_percent=eoff.start_percent,
            current_end_percent=eoff.end_percent,
            region=eoff.region,
        )
        energy_start, energy_end = _measurement_times(
            eoff,
            x,
            signals,
            approximate.start,
            _EVENT_DIRECTIONS["Turn-off"],
            nearest_start=True,
        )
        delay_start, delay_end = _measurement_times(
            tdoff,
            x,
            signals,
            energy_start,
            _EVENT_DIRECTIONS["Turn-off"],
            nearest_start=True,
        )
        transition_start, transition_end = _measurement_times(
            tf, x, signals, energy_start, _EVENT_DIRECTIONS["Turn-off"]
        )
    except (IndexError, KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None

    inside = (x > energy_start) & (x < energy_end)
    integration_x = np.concatenate(([energy_start], x[inside], [energy_end]))
    integration_v = np.interp(integration_x, x, voltage)
    integration_i = np.interp(integration_x, x, current)
    peak_window = (x >= energy_start) & (x <= energy_end)
    if integration_x.size < 3 or not np.any(peak_window):
        return None
    return WfmSwitchingResult(
        event="Turn-off",
        energy_joule=float(abs(np.trapezoid(integration_v * integration_i, integration_x))),
        voltage_peak=float(np.max(voltage[peak_window])),
        current_peak=None,
        delay_seconds=delay_end - delay_start,
        transition_seconds=transition_end - transition_start,
        total_switching_seconds=transition_end - delay_start,
        energy_rule=f"Vgs {eoff.start_percent:.0%}→Id {eoff.end_percent:.0%}",
        timing_rule=f"Tek WBG SET: td(off) {_threshold_rule(tdoff)}；tf {_threshold_rule(tf)}",
        start_seconds=energy_start,
        end_seconds=energy_end,
    )


def _region_time(times: np.ndarray, region: str) -> float:
    clusters = np.split(times, np.flatnonzero(np.diff(times) > 0.5e-6) + 1)
    wanted = 1 if region.upper().startswith("S") and len(clusters) > 1 else 0
    return float(clusters[min(wanted, len(clusters) - 1)][0])


def calculate_wfm_turnon(zip_path: str | Path) -> WfmSwitchingResult | None:
    """Calculate Tek WBG turn-on values from the raw WFM and its SET thresholds."""

    path = Path(zip_path)
    measurements = load_wbg_measurements(path)
    eon = measurements.get("WBGEON")
    tdon = measurements.get("WBGTDON")
    tr = measurements.get("WBGTR")
    directions = _EVENT_DIRECTIONS["Turn-on"]
    if eon is None or tdon is None or tr is None or eon.start_signal != "VGS":
        return None
    if any(
        signal not in directions
        for setting in (eon, tdon, tr)
        for signal in (setting.start_signal, setting.end_signal)
    ):
        return None
    try:
        x, voltage = _wfm_channel(path, eon.sources[0])
        _, current = _wfm_channel(path, eon.sources[1])
        _, gate = _wfm_channel(path, eon.sources[2])
        signals = {"VDS": voltage, "ID": current, "VGS": gate}
        ends = _crossing_times(
            x, signals[eon.end_signal], eon.end_absolute, directions[eon.end_signal]
        )
        energy_end = _region_time(ends, eon.region)
        starts = _crossing_times(
            x, signals[eon.start_signal], eon.start_absolute, directions[eon.start_signal]
        )
        before_end = starts[starts <= energy_end]
        start_clusters = np.split(
            before_end, np.flatnonzero(np.diff(before_end) > 50e-9) + 1
        )
        energy_start = float(start_clusters[-1][0])
        delay_start, delay_end = _measurement_times(
            tdon, x, signals, energy_start, directions, nearest_start=True
        )
        transition_start, transition_end = _measurement_times(
            tr, x, signals, energy_start, directions
        )
    except (IndexError, KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None

    inside = (x > energy_start) & (x < energy_end)
    integration_x = np.concatenate(([energy_start], x[inside], [energy_end]))
    integration_v = np.interp(integration_x, x, voltage)
    integration_i = np.interp(integration_x, x, current)
    peak_window = (x >= energy_start) & (x <= energy_end)
    if integration_x.size < 3 or not np.any(peak_window):
        return None
    return WfmSwitchingResult(
        event="Turn-on",
        energy_joule=float(abs(np.trapezoid(integration_v * integration_i, integration_x))),
        voltage_peak=None,
        current_peak=float(np.max(current[peak_window])),
        delay_seconds=delay_end - delay_start,
        transition_seconds=transition_end - transition_start,
        total_switching_seconds=transition_end - delay_start,
        energy_rule=f"Vgs {eon.start_percent:.0%}→Vds {eon.end_percent:.0%}",
        timing_rule=f"Tek WBG SET: td(on) {_threshold_rule(tdon)}；tr {_threshold_rule(tr)}",
        start_seconds=energy_start,
        end_seconds=energy_end,
    )


def _local_stable_levels(x: np.ndarray, values: np.ndarray, center: float) -> tuple[float, float]:
    duration = float(x[-1] - x[0])
    width = min(0.3e-6, max(duration * 0.03, float(x[1] - x[0]) * 20))
    gap = min(0.1e-6, width / 2)
    pre = values[(x >= center - gap - width) & (x <= center - gap)]
    post = values[(x >= center + gap) & (x <= center + gap + width)]
    if pre.size < 3 or post.size < 3:
        edge = max(3, round(values.size * 0.1))
        return float(np.median(values[:edge])), float(np.median(values[-edge:]))
    return float(np.median(pre)), float(np.median(post))


def _first_crossing_after(
    x: np.ndarray,
    values: np.ndarray,
    level: float,
    direction: str,
    after: float,
) -> float:
    times = _crossing_times(x, values, level, direction)
    return float(times[times >= after][0])


def calculate_wfm_iec(zip_path: str | Path, event: str) -> WfmSwitchingResult | None:
    """Apply the app's IEC percentage boundaries to the same raw WFM data."""

    if event not in _EVENT_DIRECTIONS:
        return None
    set_result = (
        calculate_wfm_turnon(zip_path) if event == "Turn-on" else calculate_wfm_turnoff(zip_path)
    )
    if set_result is None:
        return None
    measurement = load_wbg_measurements(zip_path).get(
        "WBGEON" if event == "Turn-on" else "WBGEOFF"
    )
    if measurement is None:
        return None
    try:
        path = Path(zip_path)
        x, voltage = _wfm_channel(path, measurement.sources[0])
        _, current = _wfm_channel(path, measurement.sources[1])
        _, gate = _wfm_channel(path, measurement.sources[2])
        center = (set_result.start_seconds + set_result.end_seconds) / 2
        v_pre, v_post = _local_stable_levels(x, voltage, center)
        i_pre, i_post = _local_stable_levels(x, current, center)
        g_pre, g_post = _local_stable_levels(x, gate, center)
        search_start = center - 1e-6
        directions = _EVENT_DIRECTIONS[event]
        if event == "Turn-on":
            i10 = i_pre + 0.10 * (i_post - i_pre)
            v10 = v_post + 0.10 * (v_pre - v_post)
            v90 = v_post + 0.90 * (v_pre - v_post)
            g10 = g_pre + 0.10 * (g_post - g_pre)
            energy_start = _first_crossing_after(x, current, i10, directions["ID"], search_start)
            energy_end = _first_crossing_after(x, voltage, v10, directions["VDS"], energy_start)
            delay_start = _first_crossing_after(x, gate, g10, directions["VGS"], search_start)
            delay_end = _first_crossing_after(x, voltage, v90, directions["VDS"], delay_start)
            transition_end = _first_crossing_after(x, voltage, v10, directions["VDS"], delay_end)
            peak_values = current
            voltage_peak, current_peak = None, 0.0
            energy_rule = "IEC: Id 10%→Vds 10%"
            timing_rule = "IEC: td(on) Vgs10→Vds90；tr Vds90→Vds10"
        else:
            v10 = v_pre + 0.10 * (v_post - v_pre)
            i10 = i_post + 0.10 * (i_pre - i_post)
            i90 = i_post + 0.90 * (i_pre - i_post)
            g90 = g_post + 0.90 * (g_pre - g_post)
            energy_start = _first_crossing_after(x, voltage, v10, directions["VDS"], search_start)
            energy_end = _first_crossing_after(x, current, i10, directions["ID"], energy_start)
            delay_start = _first_crossing_after(x, gate, g90, directions["VGS"], search_start)
            delay_end = _first_crossing_after(x, current, i90, directions["ID"], delay_start)
            transition_end = _first_crossing_after(x, current, i10, directions["ID"], delay_end)
            peak_values = voltage
            voltage_peak, current_peak = 0.0, None
            energy_rule = "IEC: Vds 10%→Id 10%"
            timing_rule = "IEC: td(off) Vgs90→Id90；tf Id90→Id10"
    except (IndexError, KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None

    inside = (x > energy_start) & (x < energy_end)
    integration_x = np.concatenate(([energy_start], x[inside], [energy_end]))
    peak_window = (x >= energy_start) & (x <= energy_end)
    if integration_x.size < 3 or not np.any(peak_window):
        return None
    energy = abs(
        np.trapezoid(
            np.interp(integration_x, x, voltage) * np.interp(integration_x, x, current),
            integration_x,
        )
    )
    peak = float(np.max(peak_values[peak_window]))
    if event == "Turn-on":
        current_peak = peak
    else:
        voltage_peak = peak
    return WfmSwitchingResult(
        event=event,
        energy_joule=float(energy),
        voltage_peak=voltage_peak,
        current_peak=current_peak,
        delay_seconds=delay_end - delay_start,
        transition_seconds=transition_end - delay_end,
        total_switching_seconds=transition_end - delay_start,
        energy_rule=energy_rule,
        timing_rule=timing_rule,
        start_seconds=energy_start,
        end_seconds=energy_end,
    )


def calculate_wfm_set(zip_path: str | Path, event: str) -> WfmSwitchingResult | None:
    if event == "Turn-on":
        return calculate_wfm_turnon(zip_path)
    if event == "Turn-off":
        return calculate_wfm_turnoff(zip_path)
    return None
