from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote


_MEASUREMENT_RE = re.compile(r":MEASUREMENT:(MEAS\d+):([A-Z0-9]+)\s+([^;\r\n]+)")


@dataclass(frozen=True, slots=True)
class WbgDdtSetting:
    signal: str
    source: str
    window: tuple[float, float]
    absolute: tuple[float, float] | None = None
    region: str = ""
    edge: str = ""


@dataclass(frozen=True, slots=True)
class WbgMeasurementSetting:
    kind: str
    label: str
    sources: tuple[str, str, str]
    start_percent: float
    end_percent: float
    start_absolute: float
    end_absolute: float
    region: str = ""
    start_signal: str = ""
    end_signal: str = ""


def load_setup_text(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    try:
        with zipfile.ZipFile(path) as archive:
            setup_name = next((name for name in archive.namelist() if name.lower().endswith(".set")), "")
            if not setup_name:
                return ""
            data = archive.read(setup_name)
    except (OSError, zipfile.BadZipFile):
        return ""

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as nested:
            setup_name = next((name for name in nested.namelist() if name.lower().endswith(".set")), "")
            if setup_name:
                data = nested.read(setup_name)
    except zipfile.BadZipFile:
        pass
    return data.decode("utf-8", "ignore")


def _measurement_tokens(text: str) -> dict[str, dict[str, str]]:
    measurements: dict[str, dict[str, str]] = {}
    for measurement, key, value in _MEASUREMENT_RE.findall(text):
        measurements.setdefault(measurement, {})[key] = value.strip().strip('"')
    return measurements


def load_record_length(path: str | Path) -> int | None:
    match = re.search(r":HORIZONTAL:RECORDLENGTH\s+(\d+)", load_setup_text(path))
    return None if match is None else int(match.group(1))


def load_wbg_ddt_settings(path: str | Path) -> dict[str, WbgDdtSetting]:
    """Read Tektronix WBG d/dt settings from a scope ZIP."""

    settings: dict[str, WbgDdtSetting] = {}
    measurements = _measurement_tokens(load_setup_text(path))
    for tokens in measurements.values():
        if tokens.get("TYPE", "").upper() != "WBGDDT":
            continue
        signal = tokens.get("STYPE", "").lower()
        if signal not in {"current", "voltage"}:
            continue
        try:
            start = float(tokens["SLPCT"]) / 100.0
            end = float(tokens["STLPCT"]) / 100.0
        except (KeyError, ValueError):
            continue
        start, end = sorted((max(0.0, start), min(1.0, end)))
        if end - start < 0.01:
            continue
        absolute = None
        try:
            absolute = tuple(sorted((float(tokens["SLABS"]), float(tokens["STLABS"]))))
        except (KeyError, ValueError):
            pass
        settings[signal] = WbgDdtSetting(
            signal=signal,
            source=tokens.get("SOURCE1", ""),
            window=(start, end),
            absolute=absolute,
            region=tokens.get("PREGION", ""),
            edge=tokens.get("EDGE1", tokens.get("FROMEDGE", "")),
        )
    return settings


def load_wbg_slew_windows(path: str | Path) -> dict[str, tuple[float, float]]:
    return {signal: setting.window for signal, setting in load_wbg_ddt_settings(path).items()}


def load_wbg_measurements(path: str | Path) -> dict[str, WbgMeasurementSetting]:
    settings: dict[str, WbgMeasurementSetting] = {}
    for tokens in _measurement_tokens(load_setup_text(path)).values():
        kind = tokens.get("TYPE", "").upper()
        if not kind.startswith("WBG"):
            continue
        try:
            start_percent = float(tokens["SLPCT"]) / 100.0
            end_percent = float(tokens["STLPCT"]) / 100.0
            start_absolute = float(tokens["SLABS"])
            end_absolute = float(tokens["STLABS"])
        except (KeyError, ValueError):
            continue
        settings[kind] = WbgMeasurementSetting(
            kind=kind,
            label=unquote(tokens.get("LABEL", kind)),
            sources=(
                tokens.get("SOURCE1", ""),
                tokens.get("SOURCE2", ""),
                tokens.get("SOURCE3", ""),
            ),
            start_percent=start_percent,
            end_percent=end_percent,
            start_absolute=start_absolute,
            end_absolute=end_absolute,
            region=tokens.get("PREGION", ""),
            start_signal=tokens.get("SLTYPE", "").upper(),
            end_signal=tokens.get("STLTYPE", "").upper(),
        )
    return settings
