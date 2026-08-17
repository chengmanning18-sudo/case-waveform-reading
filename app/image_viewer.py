from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import QWidget


class ImageViewer(QWidget):
    roi_selected = Signal(str, tuple)
    time_point_selected = Signal(str, int)
    time_points_selected = Signal(str, tuple)
    calibration_click_rejected = Signal(str)
    selection_rejected = Signal(str)
    interaction_cancelled = Signal(str)
    zero_level_selected = Signal(str, int)
    vertical_grid_point_selected = Signal(int)
    vertical_grid_points_selected = Signal(tuple)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pixmap = QPixmap()
        self._fitted = QPixmap()
        self._image_rect = QRect()
        self._drag_start: QPoint | None = None
        self._drag_current: QPoint | None = None
        self._selection_mode: str | None = None
        self._rois: dict[str, QRect] = {}
        self._time_selection_mode: str | None = None
        self._time_points: list[QPoint] = []
        self._time_markers: list[QPoint] = []
        self._zero_selection_channel: str | None = None
        self._zero_markers: dict[str, tuple[int, QColor]] = {}
        self._vertical_grid_selection = False
        self._vertical_grid_points: list[QPoint] = []
        self._vertical_grid_markers: list[QPoint] = []
        self._zoom = 1.0
        self._pan = QPoint()
        self._pan_start: QPoint | None = None
        self._pan_origin = QPoint()

    def set_image(self, path: str) -> bool:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            return False
        self._pixmap = pixmap
        self._rois.clear()
        self._zero_markers.clear()
        self._vertical_grid_points.clear()
        self._vertical_grid_markers.clear()
        self.clear_time_calibration()
        self.fit_to_window()
        return True

    def fit_to_window(self) -> None:
        self._zoom = 1.0
        self._pan = QPoint()
        self._fit_image()

    def set_roi(self, kind: str, roi: tuple[int, int, int, int]) -> None:
        if self._pixmap.isNull():
            return
        x, y, width, height = roi
        rect = QRect(x, y, width, height).intersected(self._pixmap.rect())
        if rect.width() >= 10 and rect.height() >= 10:
            self._rois[kind] = rect
            self.roi_selected.emit(kind, (rect.x(), rect.y(), rect.width(), rect.height()))
            self.update()

    def set_recommended_rois(
        self,
        waveform: tuple[int, int, int, int] | None = None,
        ocr_regions: tuple[tuple[int, int, int, int], ...] | None = None,
    ) -> None:
        if self._pixmap.isNull():
            return
        width = self._pixmap.width()
        height = self._pixmap.height()
        waveform = waveform or (0, round(height * 0.28), round(width * 0.88), round(height * 0.52))
        if ocr_regions is None:
            ocr_regions = (
                (0, 0, width, round(height * 0.27)),
                (0, round(height * 0.81), width, height - round(height * 0.81)),
                (round(width * 0.89), round(height * 0.28), width - round(width * 0.89), round(height * 0.52)),
            )
        self.set_roi("waveform", waveform)
        for index, region in enumerate(ocr_regions[:3], start=1):
            self.set_roi(f"ocr_{index}", region)

    def start_roi_selection(self, kind: str) -> None:
        if self._pixmap.isNull():
            return
        self.cancel_interaction()
        self._selection_mode = kind
        self.setFocus()
        self.setCursor(Qt.CursorShape.CrossCursor)

    def start_time_calibration(self, mode: str) -> bool:
        if self._pixmap.isNull() or "waveform" not in self._rois:
            return False
        self.cancel_interaction()
        self._time_selection_mode = mode
        self._time_points.clear()
        self.setFocus()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()
        return True

    def start_zero_level_selection(self, channel: str) -> bool:
        if self._pixmap.isNull() or "waveform" not in self._rois:
            return False
        self.cancel_interaction()
        self._zero_selection_channel = channel
        self._time_markers.clear()
        self._vertical_grid_markers.clear()
        self.setFocus()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()
        return True

    def start_vertical_grid_calibration(self) -> bool:
        if self._pixmap.isNull() or "waveform" not in self._rois:
            return False
        self.cancel_interaction()
        self._vertical_grid_selection = True
        self._vertical_grid_points.clear()
        self.setFocus()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()
        return True

    def set_zero_marker(self, channel: str, y_pixel: int, color: QColor) -> None:
        self._zero_markers[channel] = (int(y_pixel), color)
        self.update()

    def clear_time_calibration(self) -> None:
        self._time_selection_mode = None
        self._time_points.clear()
        self._time_markers.clear()
        self.unsetCursor()
        self.update()

    def cancel_interaction(self) -> bool:
        mode = self._time_selection_mode
        kind = self._selection_mode
        zero_channel = self._zero_selection_channel
        grid_selection = self._vertical_grid_selection
        if mode is None and kind is None and zero_channel is None and not grid_selection and self._drag_start is None:
            return False
        self._selection_mode = None
        self._time_selection_mode = None
        self._zero_selection_channel = None
        self._vertical_grid_selection = False
        self._drag_start = None
        self._drag_current = None
        self._time_points.clear()
        self._vertical_grid_points.clear()
        self.unsetCursor()
        self.update()
        cancelled = (
            f"time:{mode}"
            if mode
            else (f"zero:{zero_channel}" if zero_channel else ("grid:vertical" if grid_selection else str(kind or "selection")))
        )
        self.interaction_cancelled.emit(cancelled)
        return True

    def roi(self, kind: str) -> tuple[int, int, int, int] | None:
        rect = self._rois.get(kind)
        if rect is None:
            return None
        return rect.x(), rect.y(), rect.width(), rect.height()

    def _fit_image(self) -> None:
        if self._pixmap.isNull():
            return
        base_size = self._pixmap.size()
        base_size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target_width = max(1, round(base_size.width() * self._zoom))
        target_height = max(1, round(base_size.height() * self._zoom))
        self._fitted = self._pixmap.scaled(
            target_width,
            target_height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - self._fitted.width()) // 2 + self._pan.x()
        y = (self.height() - self._fitted.height()) // 2 + self._pan.y()
        self._image_rect = QRect(x, y, self._fitted.width(), self._fitted.height())
        self.update()

    def _widget_to_image(self, point: QPoint) -> QPoint:
        if self._image_rect.width() <= 0 or self._image_rect.height() <= 0:
            return QPoint()
        px = min(max(point.x(), self._image_rect.left()), self._image_rect.right())
        py = min(max(point.y(), self._image_rect.top()), self._image_rect.bottom())
        x = round((px - self._image_rect.x()) * self._pixmap.width() / self._image_rect.width())
        y = round((py - self._image_rect.y()) * self._pixmap.height() / self._image_rect.height())
        return QPoint(min(x, self._pixmap.width() - 1), min(y, self._pixmap.height() - 1))

    def _image_to_widget(self, rect: QRect) -> QRect:
        x = self._image_rect.x() + round(rect.x() * self._image_rect.width() / self._pixmap.width())
        y = self._image_rect.y() + round(rect.y() * self._image_rect.height() / self._pixmap.height())
        width = round(rect.width() * self._image_rect.width() / self._pixmap.width())
        height = round(rect.height() * self._image_rect.height() / self._pixmap.height())
        return QRect(x, y, width, height)

    def _image_x_to_widget(self, x_pixel: int) -> int:
        return self._image_rect.x() + round(x_pixel * self._image_rect.width() / self._pixmap.width())

    def _image_y_to_widget(self, y_pixel: int) -> int:
        return self._image_rect.y() + round(y_pixel * self._image_rect.height() / self._pixmap.height())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton and self.cancel_interaction():
            return
        if event.button() == Qt.MouseButton.LeftButton and self._vertical_grid_selection:
            widget_point = event.position().toPoint()
            image_point = self._widget_to_image(widget_point)
            waveform_roi = self._rois.get("waveform")
            if waveform_roi is None or not waveform_roi.contains(image_point):
                self.calibration_click_rejected.emit("请在 Waveform ROI 内点击两条相邻水平主网格线，上下顺序不限。")
                return
            self._vertical_grid_points.append(image_point)
            self.vertical_grid_point_selected.emit(len(self._vertical_grid_points))
            if len(self._vertical_grid_points) == 2:
                points = tuple((point.x(), point.y()) for point in self._vertical_grid_points)
                self._vertical_grid_markers = list(self._vertical_grid_points)
                self._vertical_grid_points.clear()
                self._vertical_grid_selection = False
                self.unsetCursor()
                self.vertical_grid_points_selected.emit(points)
            self.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._zero_selection_channel:
            widget_point = event.position().toPoint()
            image_point = self._widget_to_image(widget_point)
            waveform_roi = self._rois.get("waveform")
            if waveform_roi is None or not waveform_roi.contains(image_point):
                self.calibration_click_rejected.emit("请在 Waveform ROI 内点击通道零位。")
                return
            channel = self._zero_selection_channel
            self._zero_selection_channel = None
            self.unsetCursor()
            self.zero_level_selected.emit(channel, image_point.y())
            return
        if event.button() == Qt.MouseButton.LeftButton and self._time_selection_mode:
            widget_point = event.position().toPoint()
            if not self._image_rect.contains(widget_point):
                return
            image_point = self._widget_to_image(widget_point)
            waveform_roi = self._rois.get("waveform")
            if waveform_roi is None or not waveform_roi.contains(image_point):
                self.calibration_click_rejected.emit("请在 Waveform ROI 内点击校准点。")
                return

            mode = self._time_selection_mode
            self._time_points.append(image_point)
            self.time_point_selected.emit(mode, len(self._time_points))
            if len(self._time_points) == 2:
                points = tuple((point.x(), point.y()) for point in self._time_points)
                self._time_markers = list(self._time_points)
                self._time_points.clear()
                self._time_selection_mode = None
                self.unsetCursor()
                self.time_points_selected.emit(mode, points)
            self.update()
            return

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._selection_mode
            and self._image_rect.contains(event.position().toPoint())
        ):
            self._drag_start = event.position().toPoint()
            self._drag_current = self._drag_start
            self.update()
            return
        if (
            event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
            and self._selection_mode is None
            and self._time_selection_mode is None
            and self._zero_selection_channel is None
            and not self._vertical_grid_selection
            and not self._pixmap.isNull()
        ):
            self._pan_start = event.position().toPoint()
            self._pan_origin = QPoint(self._pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is not None:
            self._drag_current = event.position().toPoint()
            self.update()
        elif self._pan_start is not None:
            self._pan = self._pan_origin + event.position().toPoint() - self._pan_start
            self._fit_image()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan_start is not None and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._pan_start = None
            self.unsetCursor()
            return
        if event.button() != Qt.MouseButton.LeftButton or self._drag_start is None:
            return
        end = event.position().toPoint()
        start_image = self._widget_to_image(self._drag_start)
        end_image = self._widget_to_image(end)
        rect = QRect(start_image, end_image).normalized()
        kind = self._selection_mode
        self._drag_start = None
        self._drag_current = None
        self._selection_mode = None
        self.unsetCursor()
        if kind and rect.width() >= 10 and rect.height() >= 10:
            self._rois[kind] = rect
            if kind == "waveform":
                self._time_points.clear()
                self._time_markers.clear()
                self._vertical_grid_points.clear()
                self._vertical_grid_markers.clear()
            self.roi_selected.emit(kind, (rect.x(), rect.y(), rect.width(), rect.height()))
        elif kind:
            self.selection_rejected.emit("ROI 太小，宽和高都至少需要 10 px；请重新框选。")
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if (
            self._pixmap.isNull()
            or self._selection_mode
            or self._time_selection_mode
            or self._zero_selection_channel
            or self._vertical_grid_selection
        ):
            return
        old_rect = QRect(self._image_rect)
        position = event.position().toPoint()
        x_fraction = (position.x() - old_rect.x()) / max(1, old_rect.width())
        y_fraction = (position.y() - old_rect.y()) / max(1, old_rect.height())
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._zoom = min(max(self._zoom * factor, 1.0), 20.0)

        base_size = self._pixmap.size()
        base_size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        new_width = max(1, round(base_size.width() * self._zoom))
        new_height = max(1, round(base_size.height() * self._zoom))
        desired_x = position.x() - round(x_fraction * new_width)
        desired_y = position.y() - round(y_fraction * new_height)
        self._pan = QPoint(
            desired_x - (self.width() - new_width) // 2,
            desired_y - (self.height() - new_height) // 2,
        )
        if self._zoom == 1.0:
            self._pan = QPoint()
        self._fit_image()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self._selection_mode
            and not self._time_selection_mode
            and not self._zero_selection_channel
            and not self._vertical_grid_selection
        ):
            self.fit_to_window()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self.cancel_interaction():
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202124"))
        if not self._fitted.isNull():
            painter.drawPixmap(self._image_rect.topLeft(), self._fitted)
        colors = {
            "ocr_1": QColor("#ff9800"),
            "ocr_2": QColor("#ffb300"),
            "ocr_3": QColor("#ffcc80"),
            "waveform": QColor("#00c853"),
        }
        for kind, rect in self._rois.items():
            painter.setPen(QPen(colors.get(kind, QColor("white")), 2))
            painter.drawRect(self._image_to_widget(rect))
        waveform_roi = self._rois.get("waveform")
        calibration_points = self._time_points if self._time_selection_mode else self._time_markers
        if waveform_roi is not None and calibration_points:
            waveform_widget_rect = self._image_to_widget(waveform_roi)
            painter.setPen(QPen(QColor("#e040fb"), 2, Qt.PenStyle.DashLine))
            for index, point in enumerate(calibration_points, start=1):
                x = self._image_x_to_widget(point.x())
                painter.drawLine(x, waveform_widget_rect.top(), x, waveform_widget_rect.bottom())
                painter.drawText(x + 5, waveform_widget_rect.top() + 18, str(index))
        grid_points = self._vertical_grid_points if self._vertical_grid_selection else self._vertical_grid_markers
        if waveform_roi is not None and grid_points:
            waveform_widget_rect = self._image_to_widget(waveform_roi)
            painter.setPen(QPen(QColor("#ff9800"), 2, Qt.PenStyle.DashLine))
            for index, point in enumerate(grid_points, start=1):
                y = self._image_y_to_widget(point.y())
                painter.drawLine(waveform_widget_rect.left(), y, waveform_widget_rect.right(), y)
                painter.drawText(waveform_widget_rect.left() + 6, y - 4, f"grid {index}")
        if waveform_roi is not None:
            waveform_widget_rect = self._image_to_widget(waveform_roi)
            for channel, (y_pixel, color) in self._zero_markers.items():
                y = self._image_to_widget(QRect(waveform_roi.x(), y_pixel, 1, 1)).y()
                painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
                painter.drawLine(waveform_widget_rect.left(), y, waveform_widget_rect.right(), y)
                painter.drawText(waveform_widget_rect.left() + 6, y - 4, f"{channel} zero")
        if self._drag_start is not None and self._drag_current is not None:
            painter.setPen(QPen(colors.get(self._selection_mode or "", QColor("white")), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRect(self._drag_start, self._drag_current).normalized())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_image()
