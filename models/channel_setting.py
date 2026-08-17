from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ConfirmedChannelSetting:
    channel: str
    scale_per_div: float
    scale_unit: str
    offset: float
    offset_unit: str
    probe_ratio: float
    probe_ratio_confirmed: bool
    apply_probe_ratio_correction: bool
    raw_scale_per_div: float
    color_hex: str

    @classmethod
    def create(
        cls,
        *,
        channel: str,
        scale_per_div: float,
        scale_unit: str,
        offset: float,
        offset_unit: str,
        probe_ratio: float,
        probe_ratio_confirmed: bool,
        apply_probe_ratio_correction: bool,
        color_hex: str = "#00cfd5",
    ) -> "ConfirmedChannelSetting":
        # 物理意义：仅当截图量程尚未包含探头衰减时，才乘以 probe ratio。
        corrected_scale = scale_per_div * probe_ratio if apply_probe_ratio_correction else scale_per_div
        return cls(
            channel=channel,
            scale_per_div=corrected_scale,
            scale_unit=scale_unit,
            offset=offset,
            offset_unit=offset_unit,
            probe_ratio=probe_ratio,
            probe_ratio_confirmed=probe_ratio_confirmed,
            apply_probe_ratio_correction=apply_probe_ratio_correction,
            raw_scale_per_div=scale_per_div,
            color_hex=color_hex,
        )
