from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from models.channel_setting import ConfirmedChannelSetting


@dataclass(slots=True)
class ExtractedCurve:
    channel: str
    color_hex: str
    unit: str
    x_pixels: np.ndarray
    y_pixels: np.ndarray
    values: np.ndarray
    original_missing: np.ndarray
    confidence: float
    zero_y_pixel: float
    pixels_per_div: float
    scale_per_div: float
    coverage_score: float = 0.0
    observed_coverage: float = 0.0
    interpolation_score: float = 0.0
    color_score: float = 0.0
    continuity_score: float = 0.0
    artifact_score: float = 0.0
    rejected_columns: int = 0
    color_adapted: bool = False
    calibration_score: float = 0.0
    zero_score: float = 0.0

    @property
    def missing_count(self) -> int:
        return int(np.count_nonzero(self.original_missing))

    @property
    def missing_percent(self) -> float:
        return self.missing_count / max(1, self.x_pixels.size) * 100.0

    def copy(self) -> "ExtractedCurve":
        return replace(
            self,
            x_pixels=self.x_pixels.copy(),
            y_pixels=self.y_pixels.copy(),
            values=self.values.copy(),
            original_missing=self.original_missing.copy(),
        )


def update_curve_zero_level(curve: ExtractedCurve, zero_y_pixel: float) -> ExtractedCurve:
    updated = curve.copy()
    updated.zero_y_pixel = float(zero_y_pixel)
    updated.values = (updated.zero_y_pixel - updated.y_pixels) / updated.pixels_per_div * updated.scale_per_div
    updated.zero_score = 1.0
    return updated


def _read_image(path: str | Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def _hex_to_bgr(color_hex: str) -> np.ndarray:
    value = color_hex.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"无效颜色：{color_hex}")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return np.array([blue, green, red], dtype=np.uint8)


def snap_zero_level_to_color(
    image_path: str | Path,
    roi: tuple[int, int, int, int],
    clicked_y_pixel: int,
    color_hex: str,
    *,
    search_radius: int = 12,
    color_tolerance: float = 52.0,
) -> tuple[int, float]:
    """Snap an approximate zero click to the strongest nearby same-color horizontal trace."""
    image = _read_image(image_path)
    roi_x, roi_y, roi_width, roi_height = roi
    local_click = int(clicked_y_pixel) - roi_y
    top = max(0, local_click - max(2, int(search_radius)))
    bottom = min(roi_height, local_click + max(2, int(search_radius)) + 1)
    crop = image[roi_y + top : roi_y + bottom, roi_x : roi_x + roi_width]
    if crop.size == 0:
        return int(clicked_y_pixel), 0.0
    target = _hex_to_bgr(color_hex).reshape(1, 1, 3)
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    distance = np.linalg.norm(lab - target_lab, axis=2)
    mask = (distance <= color_tolerance) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 55)
    row_scores = mask.sum(axis=1).astype(float)
    if not np.any(row_scores):
        return int(clicked_y_pixel), 0.0
    distance_from_click = np.abs(np.arange(top, bottom) - local_click)
    adjusted_score = row_scores - distance_from_click * max(0.2, float(np.max(row_scores)) * 0.002)
    best_local = int(np.argmax(adjusted_score))
    best_score = float(row_scores[best_local])
    minimum_support = max(6.0, roi_width * 0.005)
    if best_score < minimum_support:
        return int(clicked_y_pixel), min(0.4, best_score / minimum_support * 0.4)
    snapped = roi_y + top + best_local
    confidence = min(1.0, best_score / max(roi_width * 0.30, minimum_support))
    return int(snapped), float(confidence)


def _interpolate_missing(values: np.ndarray) -> np.ndarray:
    result = values.astype(float, copy=True)
    valid = np.isfinite(result)
    if np.count_nonzero(valid) < 2:
        return result
    indices = np.arange(result.size)
    result[~valid] = np.interp(indices[~valid], indices[valid], result[valid])
    return result


def _refine_target_color(
    lab: np.ndarray,
    hsv: np.ndarray,
    initial_target: np.ndarray,
    zero_y_local: float | None,
    color_tolerance: float,
    pixels_per_div: float,
) -> tuple[np.ndarray, bool]:
    """Use confirmed zero-line pixels as an in-image color calibration sample."""
    if zero_y_local is None or not 0 <= zero_y_local < lab.shape[0]:
        return initial_target, False
    radius = max(3, min(12, round(pixels_per_div * 0.12)))
    top = max(0, round(zero_y_local) - radius)
    bottom = min(lab.shape[0], round(zero_y_local) + radius + 1)
    band_lab = lab[top:bottom]
    band_hsv = hsv[top:bottom]
    distance = np.linalg.norm(band_lab - initial_target, axis=2)
    candidates = (
        (distance <= max(18.0, color_tolerance))
        & (band_hsv[:, :, 1] >= 65)
        & (band_hsv[:, :, 2] >= 55)
    )
    minimum_samples = max(20, lab.shape[1] // 100)
    if np.count_nonzero(candidates) < minimum_samples:
        return initial_target, False
    return np.median(band_lab[candidates], axis=0).astype(np.float32), True


def _remove_vertical_artifacts(mask: np.ndarray, pixels_per_div: float) -> tuple[np.ndarray, np.ndarray]:
    """Remove tall same-color runs such as cursors, labels and measurement arrows."""
    cleaned = mask.copy()
    rejected = np.zeros(mask.shape[1], dtype=bool)
    tall_threshold = max(8, round(pixels_per_div * 0.32))
    for x_index in range(mask.shape[1]):
        rows = np.flatnonzero(mask[:, x_index])
        if not rows.size:
            continue
        boundaries = np.flatnonzero(np.diff(rows) > 1) + 1
        for run in np.split(rows, boundaries):
            if run.size >= tall_threshold:
                cleaned[run, x_index] = False
                rejected[x_index] = True
    return cleaned, rejected


def _track_continuous_path(
    mask: np.ndarray,
    distance: np.ndarray,
    color_tolerance: float,
    pixels_per_div: float,
    anchor_y: float | None = None,
) -> np.ndarray:
    """Viterbi-style path search that prefers color matches and plausible local slope."""
    height, width = mask.shape
    gap_cost = 1.55
    data_cost = np.full((height, width), gap_cost, dtype=np.float32)
    normalized_distance = np.minimum(distance / max(color_tolerance, 1.0), 2.0)
    support = cv2.boxFilter(
        mask.astype(np.float32),
        cv2.CV_32F,
        (5, 1),
        normalize=False,
        borderType=cv2.BORDER_REPLICATE,
    )
    data_cost[mask] = normalized_distance[mask] * 0.72 - np.minimum(support[mask], 5.0) * 0.055
    if anchor_y is not None and np.isfinite(anchor_y):
        # ponytail: a confirmed zero click is the cheapest way to keep same-color
        # cursor/math traces from winning over the intended channel trace.
        rows = np.arange(height, dtype=np.float32)
        anchor_distance_divs = np.abs(rows - float(anchor_y)) / max(float(pixels_per_div), 1.0)
        data_cost += (np.minimum(anchor_distance_divs, 4.0) ** 1.3 * 0.12).reshape(-1, 1)

    max_jump = max(8, min(32, round(pixels_per_div * 0.55)))
    jump_cost = 0.055
    backtrack = np.zeros((width, height), dtype=np.int16)
    previous = data_cost[:, 0].copy()
    for x_index in range(1, width):
        best = previous.copy()
        best_delta = np.zeros(height, dtype=np.int16)
        for delta in range(-max_jump, max_jump + 1):
            if delta == 0:
                continue
            shifted = np.full(height, np.inf, dtype=np.float32)
            if delta > 0:
                shifted[delta:] = previous[:-delta]
            else:
                shifted[:delta] = previous[-delta:]
            shifted += abs(delta) * jump_cost
            better = shifted < best
            best[better] = shifted[better]
            best_delta[better] = delta
        current = data_cost[:, x_index] + best
        current -= float(np.min(current))
        backtrack[x_index] = best_delta
        previous = current

    path = np.empty(width, dtype=float)
    y_index = int(np.argmin(previous))
    path[-1] = y_index
    for x_index in range(width - 1, 0, -1):
        y_index -= int(backtrack[x_index, y_index])
        y_index = min(max(y_index, 0), height - 1)
        path[x_index - 1] = y_index
    return path


def _sample_near_path(
    path: np.ndarray,
    mask: np.ndarray,
    distance: np.ndarray,
    pixels_per_div: float,
) -> tuple[np.ndarray, np.ndarray]:
    sampled = np.full(path.size, np.nan, dtype=float)
    sampled_distance = np.full(path.size, np.nan, dtype=float)
    radius = max(3, min(10, round(pixels_per_div * 0.16)))
    for x_index, predicted in enumerate(path):
        center = int(round(predicted))
        top = max(0, center - radius)
        bottom = min(mask.shape[0], center + radius + 1)
        rows = np.flatnonzero(mask[top:bottom, x_index]) + top
        if not rows.size:
            continue
        nearest = rows[int(np.argmin(np.abs(rows - predicted)))]
        run = rows[np.abs(rows - nearest) <= 2]
        sampled[x_index] = float(np.median(run))
        sampled_distance[x_index] = float(np.median(distance[run, x_index]))
    return sampled, sampled_distance


def _reject_short_spikes(values: np.ndarray, pixels_per_div: float) -> tuple[np.ndarray, np.ndarray]:
    """Hampel-like rejection for isolated spikes while retaining real peaks and ringing."""
    result = values.copy()
    flagged = np.zeros(values.size, dtype=bool)
    radius = max(4, min(12, round(pixels_per_div * 0.18)))
    for index, value in enumerate(values):
        if not np.isfinite(value):
            continue
        local = values[max(0, index - radius) : min(values.size, index + radius + 1)]
        local = local[np.isfinite(local)]
        if local.size < 5:
            continue
        median = float(np.median(local))
        mad = float(np.median(np.abs(local - median)))
        limit = max(3.0, pixels_per_div * 0.10, 4.5 * 1.4826 * mad)
        flagged[index] = abs(value - median) > limit

    # A genuine edge/peak occupies several adjacent columns. Only reject short bursts.
    indices = np.flatnonzero(flagged)
    if indices.size:
        boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
        maximum_spike_width = max(2, min(5, round(pixels_per_div * 0.08)))
        for run in np.split(indices, boundaries):
            if run.size <= maximum_spike_width:
                result[run] = np.nan
            else:
                flagged[run] = False
    return result, flagged


def _reject_square_pulses(values: np.ndarray, pixels_per_div: float) -> tuple[np.ndarray, np.ndarray]:
    """Remove same-color cursor/math plateaus that jump away and return to baseline."""
    result = values.copy()
    rejected = np.zeros(values.size, dtype=bool)
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 20:
        return result, rejected

    smooth = _interpolate_missing(values)
    diff = np.diff(smooth)
    jump_limit = max(8.0, pixels_per_div * 0.35)
    flat_limit = max(2.0, pixels_per_div * 0.06)
    return_limit = max(6.0, pixels_per_div * 0.25)
    min_width = max(8, round(pixels_per_div * 0.18))
    max_width = max(min_width + 1, min(values.size // 3, round(pixels_per_div * 5.2)))
    jumps = np.flatnonzero(np.abs(diff) >= jump_limit)
    for left, right in zip(jumps[:-1], jumps[1:]):
        width = int(right - left)
        if width < min_width or width > max_width or diff[left] * diff[right] >= 0:
            continue
        before = smooth[max(0, left - min_width) : left + 1]
        plateau = smooth[left + 1 : right + 1]
        after = smooth[right + 1 : min(values.size, right + 1 + min_width)]
        if before.size < 3 or plateau.size < 3 or after.size < 3:
            continue
        baseline_before = float(np.nanmedian(before))
        baseline_after = float(np.nanmedian(after))
        plateau_level = float(np.nanmedian(plateau))
        plateau_noise = float(np.nanpercentile(np.abs(plateau - plateau_level), 90))
        if abs(baseline_before - baseline_after) > return_limit:
            continue
        if abs(plateau_level - baseline_before) < jump_limit or plateau_noise > flat_limit:
            continue
        start, stop = left + 1, right + 1
        result[start:stop] = np.nan
        rejected[start:stop] = True
    return result, rejected


def _edge_preserving_smooth(values: np.ndarray, pixels_per_div: float) -> np.ndarray:
    """Five-point Savitzky-Golay smoothing, disabled locally on fast edges."""
    if values.size < 7:
        return values.copy()
    coefficients = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    padded = np.pad(values, 2, mode="edge")
    smooth = np.convolve(padded, coefficients, mode="valid")
    gradient = np.abs(np.gradient(values))
    edge_limit = max(1.5, pixels_per_div * 0.10, float(np.nanpercentile(gradient, 92)))
    edges = gradient > edge_limit
    if np.any(edges):
        edges = np.convolve(edges.astype(np.uint8), np.ones(5, dtype=np.uint8), mode="same") > 0
        smooth[edges] = values[edges]
    return smooth


def _confidence_components(
    missing: np.ndarray,
    sampled_distance: np.ndarray,
    color_tolerance: float,
    cleaned_y: np.ndarray,
    rejected: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    observed_coverage = 1.0 - float(np.mean(missing))
    interpolation_score = _interpolation_reliability(missing, cleaned_y)
    coverage = observed_coverage + (1.0 - observed_coverage) * interpolation_score
    finite_distance = sampled_distance[np.isfinite(sampled_distance) & ~missing]
    color_score = (
        max(0.0, 1.0 - float(np.median(finite_distance)) / max(color_tolerance, 1.0))
        if finite_distance.size
        else 0.0
    )
    second_difference = np.abs(np.diff(cleaned_y, n=2))
    roughness = float(np.median(second_difference)) if second_difference.size else 0.0
    continuity = float(np.exp(-roughness / 2.0))
    artifact_rate = float(np.mean(rejected))
    artifact_score = float(np.exp(-20.0 * artifact_rate))
    confidence = 0.35 * coverage + 0.20 * color_score + 0.20 * continuity + 0.25 * artifact_score
    # Even safely interpolated gaps cannot carry the same evidence as observed pixels.
    confidence *= 0.85 + 0.15 * observed_coverage
    return (
        coverage,
        observed_coverage,
        interpolation_score,
        color_score,
        continuity,
        artifact_score,
        min(max(confidence, 0.0), 1.0),
    )


def _interpolation_reliability(missing: np.ndarray, interpolated_y: np.ndarray) -> float:
    indices = np.flatnonzero(missing)
    if not indices.size:
        return 1.0
    scores: list[tuple[int, float]] = []
    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
    width = missing.size
    for run in np.split(indices, boundaries):
        left = int(run[0]) - 1
        right = int(run[-1]) + 1
        if left < 0 or right >= width:
            score = 0.10
        else:
            endpoint_delta = abs(float(interpolated_y[right] - interpolated_y[left]))
            flatness = float(np.exp(-endpoint_delta / 8.0))
            length_penalty = float(np.exp(-run.size / max(width * 0.35, 1.0)))
            score = flatness * length_penalty
        scores.append((run.size, score))
    total = sum(length for length, _score in scores)
    return sum(length * score for length, score in scores) / max(total, 1)


def extract_colored_curve(
    image_path: str | Path,
    roi: tuple[int, int, int, int],
    setting: ConfirmedChannelSetting,
    *,
    pixels_per_div: float,
    zero_y_pixel: float | None = None,
    color_tolerance: float = 52.0,
    grid_confidence: float | None = None,
) -> ExtractedCurve:
    if pixels_per_div <= 0:
        raise ValueError("纵向 pixels/div 必须大于 0。")
    image = _read_image(image_path)
    roi_x, roi_y, roi_width, roi_height = roi
    crop = image[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width]
    if crop.size == 0:
        raise ValueError("Waveform ROI 为空。")

    target = _hex_to_bgr(setting.color_hex).reshape(1, 1, 3)
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    zero_was_confirmed = zero_y_pixel is not None
    zero_y_local = None if zero_y_pixel is None else float(zero_y_pixel) - roi_y
    target_lab, color_adapted = _refine_target_color(
        lab,
        hsv,
        target_lab,
        zero_y_local,
        color_tolerance,
        pixels_per_div,
    )
    distance = np.linalg.norm(lab - target_lab, axis=2)
    mask = (distance <= color_tolerance) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 55)

    mask, vertical_artifacts = _remove_vertical_artifacts(mask, pixels_per_div)
    path = _track_continuous_path(
        mask,
        distance,
        color_tolerance,
        pixels_per_div,
        anchor_y=zero_y_local if zero_was_confirmed else None,
    )
    local_y, column_distance = _sample_near_path(path, mask, distance, pixels_per_div)
    local_y, short_spikes = _reject_short_spikes(local_y, pixels_per_div)
    square_pulses = np.zeros(local_y.size, dtype=bool)
    if zero_was_confirmed and setting.scale_unit in {"A", "mA", "kA"}:
        local_y, square_pulses = _reject_square_pulses(local_y, pixels_per_div)
    missing = ~np.isfinite(local_y)
    interpolated_y = _interpolate_missing(local_y)
    if np.count_nonzero(np.isfinite(interpolated_y)) < 2:
        raise ValueError(f"{setting.channel} 未找到足够的 {setting.color_hex} 颜色像素。")
    interpolated_y = _edge_preserving_smooth(interpolated_y, pixels_per_div)

    if zero_y_pixel is None:
        # Scope offset convention varies by vendor. This gives a useful initial
        # estimate; quantitative work should confirm the colored zero marker.
        zero_y_pixel = roi_y + roi_height / 2 + setting.offset / max(setting.scale_per_div, 1e-30) * pixels_per_div
    absolute_y = roi_y + interpolated_y
    values = (float(zero_y_pixel) - absolute_y) / pixels_per_div * setting.scale_per_div
    rejected = vertical_artifacts | short_spikes | square_pulses
    (
        coverage,
        observed_coverage,
        interpolation_score,
        color_score,
        continuity,
        artifact_score,
        confidence,
    ) = _confidence_components(
        missing,
        column_distance,
        color_tolerance,
        interpolated_y,
        rejected,
    )
    calibration_score = 0.85 if grid_confidence is None else min(max(float(grid_confidence), 0.0), 1.0)
    zero_score = 1.0 if zero_was_confirmed else 0.65
    confidence *= 0.80 + 0.10 * calibration_score + 0.10 * zero_score
    return ExtractedCurve(
        channel=setting.channel,
        color_hex=setting.color_hex,
        unit=setting.scale_unit,
        x_pixels=np.arange(roi_x, roi_x + roi_width, dtype=float),
        y_pixels=absolute_y,
        values=values,
        original_missing=missing,
        confidence=confidence,
        zero_y_pixel=float(zero_y_pixel),
        pixels_per_div=float(pixels_per_div),
        scale_per_div=float(setting.scale_per_div),
        coverage_score=coverage,
        observed_coverage=observed_coverage,
        interpolation_score=interpolation_score,
        color_score=color_score,
        continuity_score=continuity,
        artifact_score=artifact_score,
        rejected_columns=int(np.count_nonzero(rejected)),
        color_adapted=color_adapted,
        calibration_score=calibration_score,
        zero_score=zero_score,
    )


def remove_region_and_interpolate(
    curve: ExtractedCurve,
    region: tuple[int, int, int, int],
) -> ExtractedCurve:
    x, y, width, height = region
    affected = (
        (curve.x_pixels >= x)
        & (curve.x_pixels <= x + width)
        & (curve.y_pixels >= y)
        & (curve.y_pixels <= y + height)
    )
    if not np.any(affected):
        return curve.copy()
    updated = curve.copy()
    raw_y = updated.y_pixels.copy()
    raw_y[affected] = np.nan
    updated.y_pixels = _interpolate_missing(raw_y)
    updated.original_missing |= affected
    updated.values = (
        (updated.zero_y_pixel - updated.y_pixels) / updated.pixels_per_div * updated.scale_per_div
    )
    updated.observed_coverage = max(0.0, 1.0 - updated.missing_percent / 100.0)
    updated.interpolation_score = _interpolation_reliability(updated.original_missing, updated.y_pixels)
    updated.coverage_score = updated.observed_coverage + (
        1.0 - updated.observed_coverage
    ) * updated.interpolation_score
    updated.artifact_score = float(np.exp(-20.0 * updated.missing_percent / 100.0))
    updated.confidence = min(
        max(
            0.35 * updated.coverage_score
            + 0.20 * updated.color_score
            + 0.20 * updated.continuity_score
            + 0.25 * updated.artifact_score,
            0.0,
        ),
        1.0,
    )
    updated.confidence *= 0.85 + 0.15 * updated.observed_coverage
    return updated
