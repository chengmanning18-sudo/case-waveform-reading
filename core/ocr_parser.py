from __future__ import annotations

import re
from collections.abc import Iterable

from models.ocr_models import ChannelOcrResult, OcrParseResult, OcrTextLine


_NUMBER = r"[-+]?\d+(?:[.,]\d+)?"
_CHANNEL_RE = re.compile(r"\b(?:CH(?:ANNEL)?\s*([1-8])|MATH\s*([1-8]))\b", re.I)
_TIME_DIV_RE = re.compile(
    rf"(?P<value>{_NUMBER})\s*(?P<unit>ps|ns|[uµμ]s|ms|s)\s*(?:/\s*div|per\s*div)\b",
    re.I,
)
_SCALE_DIV_RE = re.compile(
    rf"(?P<value>{_NUMBER})\s*(?P<unit>mV|kV|V|mA|kA|A|mW|kW|MW|W)\s*(?:/\s*div|per\s*div)\b",
    re.I,
)
_OFFSET_RE = re.compile(
    rf"(?:offset|ofs|位置|オフセット)\s*[:=]?\s*(?P<value>{_NUMBER})\s*(?P<unit>mV|kV|V|mA|kA|A|mW|kW|MW|W)?",
    re.I,
)

# A ratio is deliberately accepted only when it has explicit probe/attenuation
# context, or when a channel and a compact ratio token occur on the same line.
# This prevents values such as "100.00x zoom" from becoming a probe ratio.
_EXPLICIT_RATIO_RE = re.compile(
    rf"(?:probe(?:\s+(?:ratio|atten(?:uation)?))?|atten(?:uation)?|倍率|減衰(?:率)?)"
    rf"\s*[:=]?\s*(?P<ratio>{_NUMBER})\s*(?:[x×]|:\s*1)(?!\w)",
    re.I,
)
_CHANNEL_RATIO_RE = re.compile(
    rf"(?P<ratio>{_NUMBER})\s*(?:[x×]|:\s*1)(?!\w)",
    re.I,
)


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def _normalize_unit(unit: str) -> str:
    return unit.replace("μ", "µ").replace("u", "µ")


def _channel_name(match: re.Match[str]) -> str:
    if match.group(1):
        return f"CH{match.group(1)}"
    return f"MATH{match.group(2)}"


def _nearest_channel(
    line: OcrTextLine,
    anchors: list[tuple[str, tuple[float, float, float, float]]],
) -> str | None:
    """Associate stacked scope-card text by its horizontal position."""

    if line.bbox is None:
        return None
    x1, y1, x2, _ = line.bbox
    center_x = (x1 + x2) / 2
    candidates: list[tuple[float, str]] = []
    for channel, (anchor_x1, anchor_y1, anchor_x2, anchor_y2) in anchors:
        # Channel cards are stacked vertically. Ignore anchors below the value
        # and reject distant rows to avoid linking waveform labels/cursors.
        vertical_gap = y1 - anchor_y2
        if vertical_gap < -10 or vertical_gap > 180:
            continue
        anchor_center = (anchor_x1 + anchor_x2) / 2
        horizontal_distance = abs(center_x - anchor_center)
        overlaps = x2 >= anchor_x1 - 20 and x1 <= anchor_x2 + 100
        if overlaps or horizontal_distance <= 110:
            candidates.append((horizontal_distance, channel))
    return min(candidates)[1] if candidates else None


def parse_ocr_lines(lines: Iterable[OcrTextLine | tuple[str, float] | str]) -> OcrParseResult:
    """Parse OCR text into conservative Stage-2 candidates.

    Probe ratio extraction is intentionally conservative: ratios are never
    inferred from channel scale, impedance, bandwidth, cursor or zoom values.
    """

    normalized: list[OcrTextLine] = []
    for line in lines:
        if isinstance(line, OcrTextLine):
            item = line
        elif isinstance(line, str):
            item = OcrTextLine(line, 0.0)
        else:
            item = OcrTextLine(str(line[0]), float(line[1]))
        clean = " ".join(item.text.strip().split())
        if clean:
            normalized.append(OcrTextLine(clean, max(0.0, min(1.0, item.confidence)), item.bbox))

    result = OcrParseResult(raw_lines=normalized)
    active_channel: str | None = None
    anchors: list[tuple[str, tuple[float, float, float, float]]] = []
    for item in normalized:
        matches = list(_CHANNEL_RE.finditer(item.text))
        if len(matches) == 1 and item.bbox is not None and "*" not in item.text:
            name = _channel_name(matches[0])
            anchors.append((name, item.bbox))
            result.channels.setdefault(name, ChannelOcrResult(name))

    for item in normalized:
        text = item.text
        channel_matches = list(_CHANNEL_RE.finditer(text))
        channel_match = channel_matches[0] if len(channel_matches) == 1 else None
        if channel_match:
            active_channel = _channel_name(channel_match)
            channel = result.channels.setdefault(active_channel, ChannelOcrResult(active_channel))
            channel.source_text.append(text)
            channel.confidence = max(channel.confidence, item.confidence)
        else:
            spatial_channel = _nearest_channel(item, anchors)
            channel_name = spatial_channel or active_channel
            channel = result.channels.get(channel_name) if channel_name else None
            if channel is not None and spatial_channel:
                channel.source_text.append(text)

        time_match = _TIME_DIV_RE.search(text)
        if time_match and item.confidence >= result.time_confidence:
            result.time_per_div_value = _number(time_match.group("value"))
            result.time_per_div_unit = _normalize_unit(time_match.group("unit"))
            result.time_confidence = item.confidence

        scale_match = _SCALE_DIV_RE.search(text)
        if scale_match and channel is not None:
            channel.scale_value = _number(scale_match.group("value"))
            channel.scale_unit = _normalize_unit(scale_match.group("unit"))
            channel.confidence = max(channel.confidence, item.confidence)

        offset_match = _OFFSET_RE.search(text)
        if offset_match and channel is not None:
            channel.offset_value = _number(offset_match.group("value"))
            channel.offset_unit = _normalize_unit(offset_match.group("unit") or channel.scale_unit)
            channel.confidence = max(channel.confidence, item.confidence)

        ratio_match = _EXPLICIT_RATIO_RE.search(text)
        ratio_confidence = item.confidence
        if ratio_match is None and channel_match and "zoom" not in text.lower() and "ズーム" not in text:
            ratio_match = _CHANNEL_RATIO_RE.search(text)
            # Channel-only context is acceptable but less trustworthy.
            ratio_confidence *= 0.85
        if ratio_match and channel is not None:
            ratio = _number(ratio_match.group("ratio"))
            if 0.1 <= ratio <= 100000:
                channel.probe_ratio = ratio
                channel.probe_ratio_confidence = ratio_confidence

    return result
