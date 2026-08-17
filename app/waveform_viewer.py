from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from core.csv_waveform import CsvWaveformData


class WaveformViewer(QWidget):
    markers_changed = Signal(object)
    threshold_changed = Signal(str, float)
    COLORS = ["#00e676", "#ffca28", "#40c4ff", "#ff5252", "#e040fb", "#ffffff", "#ff8a65"]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self._data: CsvWaveformData | None = None
        self._zoom_x = 1.0
        self._start_fraction = 0.0
        self._pan_start: QPoint | None = None
        self._pan_origin = 0.0
        self._markers: dict[str, float] = {}
        self._thresholds: dict[str, tuple[float, str]] = {}
        self._marker_labels: dict[str, str] = {}
        self._marker_channels: dict[str, str] = {}
        self._drag_marker: str | None = None
        self._drag_threshold_channel: str | None = None
        self._last_plot: QRectF | None = None
        self._last_x_range: tuple[float, float] | None = None
        self._last_channel_ranges: dict[str, tuple[float, float, float, float]] = {}

    def set_data(self, data: CsvWaveformData) -> None:
        self._data = data
        self.fit_to_window()

    def fit_to_window(self) -> None:
        self._zoom_x = 1.0
        self._start_fraction = 0.0
        self.update()

    def set_analysis_overlays(
        self,
        markers: dict[str, float] | None = None,
        threshold_channel: str = "",
        threshold_value: float | None = None,
        *,
        thresholds: dict[str, tuple[float, str]] | None = None,
        marker_labels: dict[str, str] | None = None,
        marker_channels: dict[str, str] | None = None,
    ) -> None:
        self._markers = dict(markers or {})
        if thresholds is None and threshold_channel and threshold_value is not None:
            thresholds = {threshold_channel: (float(threshold_value), "Threshold")}
        self._thresholds = dict(thresholds or {})
        self._marker_labels = dict(marker_labels or {})
        self._marker_channels = dict(marker_channels or {})
        self.update()

    def _visible_bounds(self) -> tuple[float, float]:
        span = 1.0 / self._zoom_x
        start = min(max(self._start_fraction, 0.0), 1.0 - span)
        return start, start + span

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._data is None:
            return
        old_start, old_end = self._visible_bounds()
        position = min(max(event.position().x() / max(1, self.width()), 0.0), 1.0)
        anchor = old_start + position * (old_end - old_start)
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._zoom_x = min(max(self._zoom_x * factor, 1.0), 1000.0)
        new_span = 1.0 / self._zoom_x
        self._start_fraction = min(max(anchor - position * new_span, 0.0), 1.0 - new_span)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._data is not None:
            if self._last_plot is not None and self._last_x_range is not None:
                x_min, x_max = self._last_x_range
                for name, value in self._markers.items():
                    marker_x = self._last_plot.left() + (value - x_min) / max(x_max - x_min, 1e-30) * self._last_plot.width()
                    if abs(event.position().x() - marker_x) <= 8:
                        self._drag_marker = name
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                        return
                for channel_name, (threshold_value, _label) in self._thresholds.items():
                    threshold_range = self._last_channel_ranges.get(channel_name)
                    if threshold_range is None:
                        continue
                    low, high, lane_top, lane_height = threshold_range
                    threshold_y = lane_top + lane_height * (
                        0.88 - (threshold_value - low) / max(high - low, 1e-30) * 0.76
                    )
                    if abs(event.position().y() - threshold_y) <= 8:
                        self._drag_threshold_channel = channel_name
                        self.setCursor(Qt.CursorShape.SizeVerCursor)
                        return
            self._pan_start = event.position().toPoint()
            self._pan_origin = self._start_fraction
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_marker and self._last_plot is not None and self._last_x_range is not None:
            x_min, x_max = self._last_x_range
            fraction = min(max((event.position().x() - self._last_plot.left()) / self._last_plot.width(), 0.0), 1.0)
            self._markers[self._drag_marker] = x_min + fraction * (x_max - x_min)
            self.markers_changed.emit(dict(self._markers))
            self.update()
            return
        if self._drag_threshold_channel:
            channel_range = self._last_channel_ranges.get(self._drag_threshold_channel)
            if channel_range is not None:
                low, high, lane_top, lane_height = channel_range
                normalized = (0.88 - (event.position().y() - lane_top) / lane_height) / 0.76
                threshold_value = low + min(max(normalized, 0.0), 1.0) * (high - low)
                _old_value, label = self._thresholds[self._drag_threshold_channel]
                self._thresholds[self._drag_threshold_channel] = (float(threshold_value), label)
                self.threshold_changed.emit(self._drag_threshold_channel, float(threshold_value))
                self.update()
            return
        if self._pan_start is None:
            return
        delta = event.position().x() - self._pan_start.x()
        span = 1.0 / self._zoom_x
        self._start_fraction = min(max(self._pan_origin - delta / max(1, self.width()) * span, 0.0), 1.0 - span)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and (self._drag_marker or self._drag_threshold_channel):
            self._drag_marker = None
            self._drag_threshold_channel = None
            self.unsetCursor()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pan_start is not None:
            self._pan_start = None
            self.unsetCursor()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit_to_window()

    def paintEvent(self, event) -> None:  # noqa: ANN001
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#151719"))
        if self._data is None:
            painter.setPen(QColor("#b0b5ba"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开示波器 CSV 后在此显示波形")
            return

        plot = QRectF(72, 24, max(10, self.width() - 96), max(10, self.height() - 72))
        self._last_plot = plot
        painter.setPen(QPen(QColor("#343a40"), 1))
        for index in range(11):
            x = plot.left() + plot.width() * index / 10
            painter.drawLine(int(x), int(plot.top()), int(x), int(plot.bottom()))
        lane_count = max(1, len(self._data.channels))
        for index in range(lane_count + 1):
            y = plot.top() + plot.height() * index / lane_count
            painter.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))

        start_fraction, end_fraction = self._visible_bounds()
        x_all = self._data.x
        x_min = float(x_all[0] + (x_all[-1] - x_all[0]) * start_fraction)
        x_max = float(x_all[0] + (x_all[-1] - x_all[0]) * end_fraction)
        self._last_x_range = (x_min, x_max)
        self._last_channel_ranges.clear()
        visible = (x_all >= x_min) & (x_all <= x_max)
        indices = np.flatnonzero(visible)
        if indices.size < 2:
            return
        max_points = max(200, int(plot.width() * 2))
        step = max(1, math.ceil(indices.size / max_points))
        indices = indices[::step]

        for lane, channel in enumerate(self._data.channels):
            values = channel.values[indices]
            finite = np.isfinite(values)
            if np.count_nonzero(finite) < 2:
                continue
            low = float(np.nanmin(values))
            high = float(np.nanmax(values))
            if high == low:
                high = low + 1.0
            lane_top = plot.top() + plot.height() * lane / lane_count
            lane_height = plot.height() / lane_count
            self._last_channel_ranges[channel.name] = (low, high, lane_top, lane_height)
            path = QPainterPath()
            started = False
            for data_index, value, valid in zip(indices, values, finite):
                if not valid:
                    started = False
                    continue
                x = plot.left() + (float(x_all[data_index]) - x_min) / max(x_max - x_min, 1e-30) * plot.width()
                normalized = (float(value) - low) / (high - low)
                y = lane_top + lane_height * (0.88 - normalized * 0.76)
                if started:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
                    started = True
            color = QColor(channel.color_hex or self.COLORS[lane % len(self.COLORS)])
            painter.setPen(QPen(color, 1.4))
            painter.drawPath(path)
            painter.drawText(
                QRectF(6, lane_top, 62, lane_height),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"{channel.name}\n{low:.4g}…{high:.4g} {channel.unit}".strip(),
            )

        marker_colors = {"Start": QColor("#b866ff"), "End": QColor("#ff66b3")}
        for marker_index, (name, value) in enumerate(self._markers.items()):
            if x_min <= value <= x_max:
                marker_x = plot.left() + (value - x_min) / max(x_max - x_min, 1e-30) * plot.width()
                color = marker_colors.get(name, QColor("#bb66ff"))
                painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
                painter.drawLine(int(marker_x), int(plot.top()), int(marker_x), int(plot.bottom()))
                label = self._marker_labels.get(name, name)
                label_y = int(plot.top()) + 6 + marker_index * 20
                label_width = max(70, min(190, 8 * len(label)))
                label_x = min(max(int(marker_x) + 5, int(plot.left()) + 2), int(plot.right()) - label_width)
                label_rect = QRectF(label_x, label_y, label_width, 18)
                painter.fillRect(label_rect, QColor(21, 23, 25, 220))
                painter.setPen(color)
                painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        for channel_name, (threshold_value, label) in self._thresholds.items():
            channel_range = self._last_channel_ranges.get(channel_name)
            if channel_range is None:
                continue
            low, high, lane_top, lane_height = channel_range
            threshold_y = lane_top + lane_height * (
                0.88 - (threshold_value - low) / max(high - low, 1e-30) * 0.76
            )
            painter.setPen(QPen(QColor("#ff3b30"), 2, Qt.PenStyle.DashLine))
            painter.drawLine(int(plot.left()), int(threshold_y), int(plot.right()), int(threshold_y))
            text = f"{label}: {threshold_value:.4g}"
            text_rect = QRectF(plot.right() - min(210, 8 * len(text) + 12), threshold_y - 20, min(210, 8 * len(text) + 12), 18)
            painter.fillRect(text_rect, QColor(21, 23, 25, 220))
            painter.setPen(QColor("#ff665c"))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)

        # Percentage crossing dots make it obvious which threshold owns each marker.
        for marker_name, channel_name in self._marker_channels.items():
            if marker_name not in self._markers or channel_name not in self._thresholds:
                continue
            marker_value = self._markers[marker_name]
            if not x_min <= marker_value <= x_max:
                continue
            channel_range = self._last_channel_ranges.get(channel_name)
            if channel_range is None:
                continue
            low, high, lane_top, lane_height = channel_range
            threshold_value = self._thresholds[channel_name][0]
            marker_x = plot.left() + (marker_value - x_min) / max(x_max - x_min, 1e-30) * plot.width()
            threshold_y = lane_top + lane_height * (
                0.88 - (threshold_value - low) / max(high - low, 1e-30) * 0.76
            )
            painter.setBrush(QColor("#ff3b30"))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(QPoint(int(marker_x), int(threshold_y)), 5, 5)

        painter.setPen(QColor("#d5d9dd"))
        unit = f" {self._data.x_unit}" if self._data.x_unit else ""
        painter.drawText(QRectF(plot.left(), plot.bottom() + 5, plot.width(), 24), Qt.AlignmentFlag.AlignLeft, f"{x_min:.6g}{unit}")
        painter.drawText(QRectF(plot.left(), plot.bottom() + 5, plot.width(), 24), Qt.AlignmentFlag.AlignRight, f"{x_max:.6g}{unit}")
        painter.drawText(QRectF(plot.left(), plot.bottom() + 5, plot.width(), 24), Qt.AlignmentFlag.AlignCenter, f"{self._data.x_name}（滚轮缩放，拖动平移，双击复位）")
