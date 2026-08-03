from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class CsvWaveformError(ValueError):
    """Raised when a CSV file does not contain usable waveform columns."""


@dataclass(slots=True)
class ChannelSeries:
    name: str
    unit: str
    values: np.ndarray
    color_hex: str = ""

    def statistics(self) -> dict[str, float]:
        finite = self.values[np.isfinite(self.values)]
        if finite.size == 0:
            return {key: math.nan for key in ("min", "max", "peak_to_peak", "mean", "rms")}
        minimum = float(np.min(finite))
        maximum = float(np.max(finite))
        return {
            "min": minimum,
            "max": maximum,
            "peak_to_peak": maximum - minimum,
            "mean": float(np.mean(finite)),
            "rms": float(np.sqrt(np.mean(np.square(finite)))),
        }


@dataclass(slots=True)
class CsvWaveformData:
    path: Path
    x_name: str
    x_unit: str
    x: np.ndarray
    channels: list[ChannelSeries]
    metadata: dict[str, str]

    @property
    def sample_count(self) -> int:
        return int(self.x.size)

    @property
    def duration(self) -> float:
        return float(self.x[-1] - self.x[0]) if self.x.size > 1 else 0.0

    @property
    def sample_interval(self) -> float | None:
        if self.x.size < 2:
            return None
        differences = np.diff(self.x)
        differences = differences[np.isfinite(differences) & (differences != 0)]
        return float(np.median(np.abs(differences))) if differences.size else None


_UNIT_PATTERN = re.compile(r"(?:\(([^()]*)\)|\[([^\[\]]*)\])\s*$")
_TIME_WORDS = ("time", "timestamp", "second", "sec", "时间", "x-axis", "x axis")
_UNIT_ALIASES = {
    "second": "s",
    "seconds": "s",
    "volt": "V",
    "volts": "V",
    "amp": "A",
    "amps": "A",
    "ampere": "A",
    "amperes": "A",
}


def _decode_csv(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CsvWaveformError("无法识别 CSV 文件编码。")


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:80])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        counts = {delimiter: sample.count(delimiter) for delimiter in (",", ";", "\t")}
        return max(counts, key=counts.get)


def _as_float(value: str, delimiter: str) -> float | None:
    cleaned = value.strip().strip('"').replace("\u2212", "-").replace("\xa0", "")
    if not cleaned:
        return None
    if delimiter != "," and "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    cleaned = cleaned.replace(" ", "")
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _numeric_count(row: list[str], delimiter: str) -> int:
    return sum(_as_float(cell, delimiter) is not None for cell in row)


def _find_header_and_data(rows: list[list[str]], delimiter: str) -> tuple[int | None, int]:
    limit = min(len(rows), 250)
    best: tuple[int, int, int] | None = None
    for header_index in range(limit):
        header = rows[header_index]
        header_text = " ".join(header).lower()
        has_x_keyword = any(word in header_text for word in _TIME_WORDS)
        if len(header) < 2 or (
            _numeric_count(header, delimiter) >= max(2, len(header) // 2) and not has_x_keyword
        ):
            continue
        for data_index in range(header_index + 1, min(header_index + 6, limit)):
            if _numeric_count(rows[data_index], delimiter) < 2:
                continue
            width = max(len(header), len(rows[data_index]))
            numeric_rows = 0
            for candidate in rows[data_index : min(data_index + 5, limit)]:
                if _numeric_count(candidate, delimiter) >= 2:
                    numeric_rows += 1
            if numeric_rows < min(2, max(1, len(rows) - data_index)):
                continue
            keyword_score = sum(word in header_text for word in (*_TIME_WORDS, "ch", "volt", "amp"))
            score = numeric_rows * 10 + keyword_score * 4 + min(width, 12)
            if has_x_keyword:
                score += min(_numeric_count(header, delimiter), 4) * 10
            candidate_score = (score, header_index, data_index)
            if best is None or candidate_score[0] > best[0]:
                best = candidate_score
            break
    if best is not None:
        return best[1], best[2]

    for index, row in enumerate(rows[:limit]):
        if _numeric_count(row, delimiter) >= 2:
            return None, index
    raise CsvWaveformError("CSV 中没有找到至少两列数值型波形数据。")


def _split_name_and_unit(label: str) -> tuple[str, str]:
    label = label.strip().strip('"')
    match = _UNIT_PATTERN.search(label)
    if match:
        unit = (match.group(1) or match.group(2) or "").strip()
        name = label[: match.start()].strip() or label
        return name, unit
    lowered = label.lower()
    for suffix, unit in (("_sec", "s"), ("_seconds", "s"), ("_volt", "V"), ("_volts", "V")):
        if lowered.endswith(suffix):
            return label[: -len(suffix)], unit
    return label, ""


def _looks_like_x_column(label: str) -> bool:
    normalized = label.strip().lower().replace("_", " ")
    return normalized in {"x", "t", "index", "sample", "sample index"} or any(
        word in normalized for word in _TIME_WORDS
    )


def _is_monotonic(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return False
    differences = np.diff(finite)
    return bool(np.all(differences >= 0) or np.all(differences <= 0)) and bool(np.any(differences != 0))


def load_scope_csv(path: str | Path) -> CsvWaveformData:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise CsvWaveformError(f"找不到 CSV 文件：{csv_path}")

    text = _decode_csv(csv_path)
    delimiter = _detect_delimiter(text)
    rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(io.StringIO(text), delimiter=delimiter)
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise CsvWaveformError("CSV 文件为空。")

    header_index, data_index = _find_header_and_data(rows, delimiter)
    width = max(len(row) for row in rows[data_index:])
    if header_index is None:
        headers = [f"Column {index + 1}" for index in range(width)]
    else:
        headers = [cell or f"Column {index + 1}" for index, cell in enumerate(rows[header_index])]
        headers.extend(f"Column {index + 1}" for index in range(len(headers), width))
        if data_index > header_index + 1:
            unit_row = rows[data_index - 1]
            if _numeric_count(unit_row, delimiter) == 0:
                for index, unit_text in enumerate(unit_row[: len(headers)]):
                    unit = _UNIT_ALIASES.get(unit_text.strip().lower(), unit_text.strip())
                    if unit and not _UNIT_PATTERN.search(headers[index]):
                        headers[index] = f"{headers[index]} ({unit})"

    columns = np.full((len(rows) - data_index, width), np.nan, dtype=float)
    for row_number, row in enumerate(rows[data_index:]):
        for column_number, cell in enumerate(row[:width]):
            value = _as_float(cell, delimiter)
            if value is not None:
                columns[row_number, column_number] = value

    usable = [index for index in range(width) if np.count_nonzero(np.isfinite(columns[:, index])) >= 2]
    if len(usable) < 2:
        raise CsvWaveformError("CSV 中没有找到可用的时间列和通道列。")

    time_candidates = [
        index
        for index in usable
        if _looks_like_x_column(headers[index])
    ]
    if time_candidates:
        x_index = time_candidates[0]
    else:
        monotonic = [index for index in usable if _is_monotonic(columns[:, index])]
        x_index = monotonic[0] if monotonic else usable[0]

    valid_x = np.isfinite(columns[:, x_index])
    x = columns[valid_x, x_index]
    if x.size < 2:
        raise CsvWaveformError("时间/X 轴列的有效数据不足。")
    order = np.argsort(x, kind="stable")
    x = x[order]

    channels: list[ChannelSeries] = []
    for index in usable:
        if index == x_index:
            continue
        if _looks_like_x_column(headers[index]):
            continue
        values = columns[valid_x, index][order]
        if np.count_nonzero(np.isfinite(values)) < 2:
            continue
        name, unit = _split_name_and_unit(headers[index])
        channels.append(ChannelSeries(name=name, unit=unit, values=values))
    if not channels:
        raise CsvWaveformError("CSV 中没有找到有效的波形通道。")

    x_name, x_unit = _split_name_and_unit(headers[x_index])
    if not x_unit and any(word in x_name.lower() for word in _TIME_WORDS):
        x_unit = "s"

    metadata: dict[str, str] = {}
    if header_index is not None:
        for row in rows[:header_index]:
            nonempty = [cell for cell in row if cell]
            if len(nonempty) >= 2 and _as_float(nonempty[0], delimiter) is None:
                metadata[nonempty[0]] = nonempty[1]

    return CsvWaveformData(
        path=csv_path,
        x_name=x_name,
        x_unit=x_unit,
        x=x,
        channels=channels,
        metadata=metadata,
    )
