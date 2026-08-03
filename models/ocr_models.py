from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(slots=True)
class OcrTextLine:
    """One OCR line after PaddleOCR output has been normalized."""

    text: str
    confidence: float = 0.0
    bbox: tuple[float, float, float, float] | None = None


@dataclass(slots=True)
class ChannelOcrResult:
    """Candidate settings extracted for one oscilloscope channel."""

    channel: str
    scale_value: float | None = None
    scale_unit: str = ""
    offset_value: float | None = None
    offset_unit: str = ""
    probe_ratio: float | None = None
    probe_ratio_confidence: float = 0.0
    confidence: float = 0.0
    source_text: list[str] = field(default_factory=list)


@dataclass(slots=True)
class OcrParseResult:
    """Stage-2 OCR candidates. Values are not applied until confirmed in the UI."""

    time_per_div_value: float | None = None
    time_per_div_unit: str = ""
    time_confidence: float = 0.0
    channels: dict[str, ChannelOcrResult] = field(default_factory=dict)
    raw_lines: list[OcrTextLine] = field(default_factory=list)

    def sorted_channels(self) -> Iterable[ChannelOcrResult]:
        def key(item: ChannelOcrResult) -> tuple[int, int]:
            name = item.channel.upper()
            if name.startswith("CH") and name[2:].isdigit():
                return (0, int(name[2:]))
            if name.startswith("MATH") and name[4:].isdigit():
                return (1, int(name[4:]))
            return (2, 0)

        return sorted(self.channels.values(), key=key)
