from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class ScopeRegions:
    waveform: tuple[int, int, int, int]
    ocr_regions: tuple[tuple[int, int, int, int], ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class GridSpacingResult:
    x_spacing: float
    y_spacing: float
    x_confidence: float
    y_confidence: float

    @property
    def confidence(self) -> float:
        return (self.x_confidence + self.y_confidence) / 2


def _read_image(path: str | Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def _dark_graticule(image: np.ndarray) -> tuple[int, int, int, int, float] | None:
    """Find the large black zoom graticule, independent of screenshot layout."""

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < 38).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _hierarchy = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, int, int, int, int]] = []
    for contour in contours:
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        if candidate_width < width * 0.55 or candidate_height < height * 0.25:
            continue
        aspect = candidate_width / max(candidate_height, 1)
        if aspect < 1.8:
            continue
        area = cv2.contourArea(contour)
        candidates.append((area, x, y, candidate_width, candidate_height))
    if not candidates:
        return None

    _area, left, component_top, component_width, component_height = max(candidates)
    right = left + component_width
    component_bottom = component_top + component_height

    # Text boxes and cursor lines cut a few rows. Close those short gaps and keep
    # the longest genuinely black run; this removes the grey zoom toolbar above it.
    row_darkness = (gray[:, left:right] < 45).mean(axis=1)
    rows = (row_darkness >= 0.62).astype(np.uint8)
    close_size = max(5, round(height * 0.012))
    rows = cv2.morphologyEx(rows[:, None], cv2.MORPH_CLOSE, np.ones((close_size, 1), np.uint8))[:, 0]
    changes = np.diff(np.r_[0, rows, 0].astype(np.int8))
    runs = [
        (start, end)
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)
        if start >= component_top - close_size
        and end <= component_bottom + close_size
        and end - start >= height * 0.25
    ]
    if not runs:
        return None
    top, bottom = max(runs, key=lambda run: run[1] - run[0])
    confidence = min(0.98, 0.72 + 0.26 * float(np.median(row_darkness[top:bottom])))
    return int(left), int(top), int(right), int(bottom), confidence


def detect_scope_regions(path: str | Path) -> ScopeRegions:
    """Locate the main graticule and derive three surrounding text regions.

    Oscilloscope screenshots usually draw the zoomed graticule as a wide rectangle
    bounded by long horizontal lines. We use those structural lines rather than a
    fixed percentage, then expose the surrounding top/bottom/right areas to OCR.
    """

    image = _read_image(path)
    height, width = image.shape[:2]
    structural = _dark_graticule(image)
    if structural is not None:
        left, top, right, bottom, confidence = structural
        margin = max(2, round(min(width, height) * 0.006))
        waveform = (left, top, right - left, bottom - top)
        ocr_candidates = [
            (0, 0, width, max(10, top - margin)),
            (0, min(height - 10, bottom + margin), width, max(10, height - bottom - margin)),
            (min(width - 10, right + margin), top, max(10, width - right - margin), bottom - top),
        ]
        return ScopeRegions(
            waveform=waveform,
            ocr_regions=tuple(region for region in ocr_candidates if region[2] >= 10 and region[3] >= 10),
            confidence=confidence,
        )

    # Light themes and synthetic screenshots fall back to line structure.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 130)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(80, width // 12),
        minLineLength=max(120, width // 3),
        maxLineGap=max(12, width // 100),
    )

    horizontal: list[tuple[int, int, int]] = []
    vertical: list[tuple[int, int, int]] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if abs(y2 - y1) <= 3 and abs(x2 - x1) >= width * 0.30:
                horizontal.append(((y1 + y2) // 2, min(x1, x2), max(x1, x2)))
            if abs(x2 - x1) <= 3 and abs(y2 - y1) >= height * 0.22:
                vertical.append(((x1 + x2) // 2, min(y1, y2), max(y1, y2)))

    y_values = sorted({y for y, _x1, _x2 in horizontal})
    best: tuple[float, int, int] | None = None
    for top in y_values:
        for bottom in y_values:
            span = bottom - top
            if span < height * 0.38 or span > height * 0.62:
                continue
            if top < height * 0.12 or bottom > height * 0.93:
                continue
            top_length = max((x2 - x1 for y, x1, x2 in horizontal if abs(y - top) <= 4), default=0)
            bottom_length = max((x2 - x1 for y, x1, x2 in horizontal if abs(y - bottom) <= 4), default=0)
            boundary_length = top_length + bottom_length
            target_span = height * 0.46
            score = (
                boundary_length / width
                - abs(span - target_span) / height * 2.0
                + bottom / height * 0.15
                + top / height * 0.8
            )
            if best is None or score > best[0]:
                best = (score, top, bottom)

    if best is None:
        top, bottom = round(height * 0.28), round(height * 0.80)
        confidence = 0.25
    else:
        _score, top, bottom = best
        confidence = 0.78

    left_candidates = [x for x, y1, y2 in vertical if y1 <= top + 20 and y2 >= bottom - 20 and x < width * 0.25]
    right_candidates = [x for x, y1, y2 in vertical if y1 <= top + 20 and y2 >= bottom - 20 and x > width * 0.62]
    left = max(0, min(left_candidates) if left_candidates else 0)
    right = min(width, max(right_candidates) if right_candidates else round(width * 0.88))
    if right - left < width * 0.55:
        left, right = 0, round(width * 0.88)
        confidence *= 0.8

    left, top, right, bottom = map(int, (left, top, right, bottom))
    waveform = (left, top, right - left, bottom - top)
    margin = max(2, round(min(width, height) * 0.006))
    ocr_candidates = [
        (0, 0, width, max(10, top - margin)),
        (0, min(height - 10, bottom + margin), width, max(10, height - bottom - margin)),
        (min(width - 10, right + margin), top, max(10, width - right - margin), bottom - top),
    ]
    ocr_regions = tuple(region for region in ocr_candidates if region[2] >= 10 and region[3] >= 10)
    return ScopeRegions(waveform=waveform, ocr_regions=ocr_regions, confidence=confidence)


def detect_grid_spacing_details(path: str | Path, roi: tuple[int, int, int, int]) -> GridSpacingResult:
    """Return vertical-line spacing, horizontal-line spacing and separate confidence."""

    image = _read_image(path)
    x, y, width, height = roi
    crop = image[y : y + height, x : x + width]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    vertical_projection = edges.mean(axis=0)
    horizontal_projection = edges.mean(axis=1)

    def spacing(projection: np.ndarray, low: int, high: int) -> tuple[float, float]:
        centered = projection.astype(float) - float(np.mean(projection))
        high = min(high, len(centered) // 2)
        if high <= low:
            return 0.0, 0.0
        scores = np.array(
            [float(np.dot(centered[:-lag], centered[lag:]) / (len(centered) - lag)) for lag in range(low, high + 1)]
        )
        best_index = int(np.argmax(scores))
        best = float(scores[best_index])
        baseline = float(np.median(np.abs(scores))) + 1e-9
        autocorrelation_confidence = min(1.0, max(0.0, best / baseline / 5.0))
        lag = float(low + best_index)
        # Parabolic interpolation reduces integer-pixel quantization of px/div.
        if 0 < best_index < scores.size - 1:
            left_score, center_score, right_score = scores[best_index - 1 : best_index + 2]
            denominator = left_score - 2.0 * center_score + right_score
            if abs(denominator) > 1e-12:
                lag += float(0.5 * (left_score - right_score) / denominator)

        # Validate the autocorrelation period against actual repeated projection peaks.
        local_peaks = np.flatnonzero(
            (projection[1:-1] >= projection[:-2])
            & (projection[1:-1] > projection[2:])
            & (projection[1:-1] >= np.median(projection) + 0.5 * np.std(projection))
        ) + 1
        regularity_confidence = autocorrelation_confidence
        if local_peaks.size >= 4:
            differences = np.diff(local_peaks).astype(float)
            near_period = differences[(differences >= lag * 0.70) & (differences <= lag * 1.30)]
            if near_period.size >= 2:
                refined = float(np.median(near_period))
                dispersion = float(np.median(np.abs(near_period - refined)))
                agreement = float(np.exp(-abs(refined - lag) / max(lag * 0.08, 1.0)))
                regularity = float(np.exp(-dispersion / max(lag * 0.06, 1.0)))
                regularity_confidence = agreement * regularity
                if abs(refined - lag) / max(lag, 1.0) <= 0.02:
                    lag = 0.85 * lag + 0.15 * refined
        confidence = 0.65 * autocorrelation_confidence + 0.35 * regularity_confidence
        return lag, min(max(confidence, 0.0), 1.0)

    x_spacing, x_confidence = spacing(vertical_projection, max(10, width // 16), max(20, width // 6))
    y_spacing, y_confidence = spacing(horizontal_projection, max(8, height // 14), max(16, height // 6))
    expected_x_spacing = width / 10.0
    if expected_x_spacing >= 10 and (
        x_confidence < 0.75 or abs(x_spacing - expected_x_spacing) / expected_x_spacing > 0.15
    ):
        x_spacing = expected_x_spacing
        x_confidence = max(x_confidence, 0.72)
    expected_y_spacing = height / 10.0
    if height >= 420 and expected_y_spacing >= 10 and (
        y_confidence < 0.75 or abs(y_spacing - expected_y_spacing) / expected_y_spacing > 0.15
    ):
        y_spacing = expected_y_spacing
        y_confidence = max(y_confidence, 0.72)
    return GridSpacingResult(x_spacing, y_spacing, x_confidence, y_confidence)


def detect_grid_spacing(path: str | Path, roi: tuple[int, int, int, int]) -> tuple[float, float, float]:
    """Return vertical-line spacing, horizontal-line spacing and combined confidence."""

    result = detect_grid_spacing_details(path, roi)
    return result.x_spacing, result.y_spacing, result.confidence
