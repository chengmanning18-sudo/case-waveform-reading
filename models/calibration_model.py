from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimeCalibration:
    """图片横坐标到时间坐标的一次映射。"""

    source: str
    x1_pixel: float
    time1_seconds: float
    x2_pixel: float
    time2_seconds: float

    @property
    def seconds_per_pixel(self) -> float:
        return (self.time2_seconds - self.time1_seconds) / (self.x2_pixel - self.x1_pixel)

    @property
    def offset_seconds(self) -> float:
        """t = seconds_per_pixel * x + offset_seconds。"""
        return self.time1_seconds - self.seconds_per_pixel * self.x1_pixel

    def time_at_pixel(self, x_pixel: float) -> float:
        return self.seconds_per_pixel * x_pixel + self.offset_seconds

    def pixels_per_div(self, time_per_div_seconds: float) -> float:
        if time_per_div_seconds <= 0:
            raise ValueError("Time/div 必须大于 0。")
        return time_per_div_seconds / self.seconds_per_pixel
