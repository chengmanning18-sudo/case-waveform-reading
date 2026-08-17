from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QCloseEvent, QColor
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
)

from app.control_panel import ControlPanel
from app.image_viewer import ImageViewer
from app.waveform_viewer import WaveformViewer
from core.calibration import (
    CalibrationError,
    calibrate_adjacent_div,
    calibrate_two_time_points,
    scale_difference_percent,
)
from core.ocr_engine import OcrUnavailableError, PaddleOcrEngine
from core.ocr_parser import parse_ocr_lines
from core.csv_waveform import ChannelSeries, CsvWaveformData, CsvWaveformError, load_scope_csv
from core.roi_detection import detect_grid_spacing_details, detect_scope_regions
from core.scope_setup import load_wbg_measurements, load_wbg_slew_windows
from core.scope_wfm import calculate_wfm_ddt, calculate_wfm_iec, calculate_wfm_set
from core.waveform_extractor import (
    ExtractedCurve,
    extract_colored_curve,
    remove_region_and_interpolate,
    snap_zero_level_to_color,
    update_curve_zero_level,
)
from core.switching_analysis import (
    MarkerSet,
    calculate_reverse_recovery_metrics,
    calculate_switching_metrics,
    detect_switching_markers,
    detect_turnoff_wbg_markers,
    detect_wbg_reference_markers,
)
from models.calibration_model import TimeCalibration


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Waveform Analyzer v0.4 - 功率器件开关波形分析工具")
        self.setMinimumSize(700, 520)
        self._settings = QSettings("WaveformAnalyzer", "WaveformAnalyzer")
        saved_geometry = self._settings.value("windowGeometry")
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if saved_geometry is not None:
            self.restoreGeometry(saved_geometry)
        if available is not None and (
            saved_geometry is None or self.width() > available.width() or self.height() > available.height()
        ):
            self.resize(min(1500, round(available.width() * 0.94)), min(900, round(available.height() * 0.90)))
        elif saved_geometry is None:
            self.resize(1200, 760)
        self._image_path: Path | None = None
        self._csv_data: CsvWaveformData | None = None
        self._confirmed_channel_settings = []
        self._time_calibration: TimeCalibration | None = None
        self._pending_time_calibration: tuple[str, dict] | None = None
        self._grid_spacing: tuple[float, float, float] | None = None
        self._grid_history: list[tuple[float, float, float] | None] = []
        self._zero_levels: dict[str, int] = {}
        self._extracted_curves: dict[str, ExtractedCurve] = {}
        self._extraction_undo: list[dict[str, ExtractedCurve]] = []
        self._extraction_redo: list[dict[str, ExtractedCurve]] = []
        self._extracted_data: CsvWaveformData | None = None
        self._analysis_markers: MarkerSet | None = None
        self._analysis_threshold_overrides: dict[str, float] = {}
        self._scope_slew_windows: dict[str, tuple[float, float]] = {}
        self._scope_wbg_measurements = {}
        self._scope_zip_path: Path | None = None

        self.viewer = ImageViewer()
        self.csv_viewer = WaveformViewer()
        self.viewer_stack = QStackedWidget()
        self.viewer_stack.addWidget(self.viewer)
        self.viewer_stack.addWidget(self.csv_viewer)
        self.extracted_viewer = WaveformViewer()
        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.viewer_stack, "Source / Screenshot")
        self.result_tabs.addTab(self.extracted_viewer, "Extracted Waveform Plot")
        self.result_tabs.setTabEnabled(1, False)
        self.controls = ControlPanel()
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls_scroll.setWidget(self.controls)
        controls_scroll.setMinimumWidth(380)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(8)
        self.splitter.addWidget(controls_scroll)
        self.splitter.addWidget(self.result_tabs)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([500, 950])
        self.setCentralWidget(self.splitter)

        self.controls.open_image_requested.connect(self.open_image)
        self.controls.open_csv_requested.connect(self.open_csv)
        self.controls.select_roi_requested.connect(self._start_roi)
        self.controls.auto_roi_requested.connect(self._set_recommended_rois)
        self.controls.fit_view_requested.connect(self._fit_active_view)
        self.controls.run_ocr_requested.connect(self.run_ocr)
        self.controls.settings_applied.connect(self._settings_applied)
        self.controls.time_calibration_requested.connect(self._start_time_calibration)
        self.controls.time_calibration_clear_requested.connect(self._clear_time_calibration)
        self.controls.time_per_div_changed.connect(self._on_time_per_div_changed)
        self.controls.grid_detection_requested.connect(self._detect_grid)
        self.controls.manual_grid_requested.connect(self._start_manual_vertical_grid)
        self.controls.grid_undo_requested.connect(self._undo_grid_calibration)
        self.controls.zero_level_requested.connect(self._start_zero_level)
        self.controls.zero_level_nudge_requested.connect(self._nudge_zero_level)
        self.controls.extract_curves_requested.connect(self._extract_curves)
        self.controls.delete_region_requested.connect(self._start_delete_region)
        self.controls.extraction_undo_requested.connect(self._undo_extraction)
        self.controls.extraction_redo_requested.connect(self._redo_extraction)
        self.controls.auto_markers_requested.connect(self._auto_detect_markers)
        self.controls.recalculate_requested.connect(self._recalculate_analysis)
        self.controls.marker_times_edited.connect(self._markers_dragged)
        self.viewer.roi_selected.connect(self._roi_selected)
        self.viewer.time_point_selected.connect(self._time_point_selected)
        self.viewer.time_points_selected.connect(self._time_points_selected)
        self.viewer.calibration_click_rejected.connect(self.statusBar().showMessage)
        self.viewer.selection_rejected.connect(self.statusBar().showMessage)
        self.viewer.interaction_cancelled.connect(self._interaction_cancelled)
        self.viewer.zero_level_selected.connect(self._zero_level_selected)
        self.viewer.vertical_grid_point_selected.connect(self._vertical_grid_point_selected)
        self.viewer.vertical_grid_points_selected.connect(self._vertical_grid_points_selected)
        self.extracted_viewer.markers_changed.connect(self._markers_dragged)
        self.extracted_viewer.threshold_changed.connect(self._threshold_dragged)
        self.csv_viewer.markers_changed.connect(self._markers_dragged)
        self.csv_viewer.threshold_changed.connect(self._threshold_dragged)
        self._build_menu()
        self.statusBar().showMessage("请选择图片或示波器 CSV；图片使用独立双 ROI，CSV 直接读取原始采样值。")

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        open_action = QAction("打开图片…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)
        open_csv_action = QAction("打开示波器 CSV…", self)
        open_csv_action.setShortcut("Ctrl+Shift+O")
        open_csv_action.triggered.connect(self.open_csv)
        file_menu.addAction(open_csv_action)
        file_menu.addSeparator()
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._settings.setValue("windowGeometry", self.saveGeometry())
        super().closeEvent(event)

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开示波器截图",
            str(self._image_path.parent if self._image_path else Path.cwd()),
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            self.load_image(path)

    def open_csv(self) -> None:
        initial_directory = self._csv_data.path.parent if self._csv_data is not None else Path.cwd()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开示波器导出 CSV",
            str(initial_directory),
            "CSV / text data (*.csv *.txt *.tsv);;All files (*.*)",
        )
        if path:
            self.load_csv(path)

    def load_csv(self, path: str) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = load_scope_csv(path)
        except (CsvWaveformError, OSError) as exc:
            QMessageBox.critical(self, "无法打开 CSV", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._csv_data = data
        self._image_path = None
        self._scope_slew_windows = {}
        self._scope_wbg_measurements = {}
        self._scope_zip_path = None
        self._extracted_curves.clear()
        self._extracted_data = data
        self._analysis_markers = None
        self._analysis_threshold_overrides.clear()
        self.result_tabs.setTabEnabled(1, False)
        self.csv_viewer.set_data(data)
        self.viewer_stack.setCurrentWidget(self.csv_viewer)
        self.controls.set_source_mode("csv")
        self.controls.set_image_name(data.path.name)
        self.controls.populate_csv_data(data)
        self.statusBar().showMessage(
            f"CSV 已载入：{data.sample_count} 个采样点，{len(data.channels)} 个通道；统计结果已自动计算。"
        )

    def load_image(self, path: str) -> None:
        if not self.viewer.set_image(path):
            QMessageBox.critical(self, "无法打开图片", f"图片格式无效或文件不可读：\n{path}")
            return
        self._image_path = Path(path)
        scope_zip_path = self._image_path.with_suffix(".zip")
        self._scope_zip_path = scope_zip_path if scope_zip_path.exists() else None
        self._scope_slew_windows = load_wbg_slew_windows(scope_zip_path)
        self._scope_wbg_measurements = load_wbg_measurements(scope_zip_path)
        self._csv_data = None
        self.viewer_stack.setCurrentWidget(self.viewer)
        self.controls.set_source_mode("image")
        self._confirmed_channel_settings = []
        self._time_calibration = None
        self._pending_time_calibration = None
        self._grid_spacing = None
        self._zero_levels.clear()
        self._extracted_curves.clear()
        self._extracted_data = None
        self._analysis_markers = None
        self._analysis_threshold_overrides.clear()
        self._extraction_undo.clear()
        self._extraction_redo.clear()
        self.result_tabs.setTabEnabled(1, False)
        self.controls.reset_parameters()
        self.controls.set_image_name(self._image_path.name)
        self._set_recommended_rois()
        self.statusBar().showMessage(
            "图片已打开并生成推荐区域：橙色为参数 OCR，绿色为波形绘图区；不准确时分别重框。"
        )

    def _set_recommended_rois(self) -> None:
        if self._image_path is None:
            return
        try:
            regions = detect_scope_regions(self._image_path)
            self.viewer.set_recommended_rois(regions.waveform, regions.ocr_regions)
            self.statusBar().showMessage(
                f"已按网格结构生成波形区和 3 个 OCR 区域（置信度 {regions.confidence:.0%}），请检查边界。"
            )
        except Exception:
            self.viewer.set_recommended_rois()
            self.statusBar().showMessage("自动结构识别失败，已使用比例推荐区域；请人工调整。")

    def _fit_active_view(self) -> None:
        if self.result_tabs.currentIndex() == 1:
            self.extracted_viewer.fit_to_window()
            return
        if self.viewer_stack.currentWidget() is self.csv_viewer:
            self.csv_viewer.fit_to_window()
        else:
            self.viewer.fit_to_window()

    def _roi_selected(self, kind: str, roi: tuple[int, int, int, int]) -> None:
        if kind.startswith("delete:"):
            self._delete_extraction_region(kind.split(":", 1)[1], roi)
            return
        self.controls.set_roi(kind, roi)
        if kind == "waveform":
            self._time_calibration = None
            self._pending_time_calibration = None
            self.controls.clear_time_calibration_status()
            self._grid_spacing = None
            self._extracted_curves.clear()
            self._extracted_data = None
            self._analysis_markers = None
            self._analysis_threshold_overrides.clear()
            self.result_tabs.setTabEnabled(1, False)
            self.statusBar().showMessage("Waveform ROI 已更新，请重新校准时间轴。")

    def _start_roi(self, kind: str) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "请先打开图片", "选择 ROI 前需要先打开一张图片。")
            return
        self.viewer.start_roi_selection(kind)
        label = "参数/测量文字" if kind.startswith("ocr_") else "纯波形绘图区"
        self.statusBar().showMessage(f"请在图片上拖动鼠标框选{label}；按 Esc 或右键取消。")

    def run_ocr(self) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "请先打开图片", "运行 OCR 前需要先打开图片。")
            return
        rois = [self.viewer.roi(f"ocr_{index}") for index in range(1, 4)]
        rois = [roi for roi in rois if roi is not None]
        if not rois:
            self._set_recommended_rois()
            rois = [self.viewer.roi(f"ocr_{index}") for index in range(1, 4)]
            rois = [roi for roi in rois if roi is not None]
        if not rois:
            QMessageBox.information(self, "缺少参数 OCR 区域", "请先框选参数 OCR 区域。")
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.controls.run_button.setEnabled(False)
        self.statusBar().showMessage("正在运行 OCR…首次运行 PaddleOCR 可能需要较长时间。")
        QApplication.processEvents()
        try:
            engine = PaddleOcrEngine()
            lines = []
            for index, roi in enumerate(rois, start=1):
                self.statusBar().showMessage(f"正在识别 OCR 区域 {index}/{len(rois)}…")
                QApplication.processEvents()
                lines.extend(engine.run(self._image_path, roi).lines)
            parsed = parse_ocr_lines(lines)
            self.controls.populate_ocr_result(parsed)
            self.statusBar().showMessage("参数 OCR 完成。请逐行核对 Scale、Offset 和 Probe ratio；绿色区域不会送入 OCR。")
        except OcrUnavailableError as exc:
            self.controls.set_ocr_error(str(exc))
            QMessageBox.information(self, "OCR 不可用", str(exc))
        except Exception as exc:  # Paddle runtime errors must fall back to manual entry.
            message = f"OCR 运行失败：{exc}。可以继续手动填写参数。"
            self.controls.set_ocr_error(message)
            QMessageBox.warning(self, "OCR 运行失败", message)
        finally:
            self.controls.run_button.setEnabled(True)
            QApplication.restoreOverrideCursor()

    def _start_time_calibration(self, mode: str, data: dict) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "请先打开图片", "时间校准前需要先打开一张图片。")
            return
        if self.viewer.roi("waveform") is None:
            QMessageBox.information(self, "请先框选 Waveform ROI", "校准点必须位于 Waveform ROI 内。")
            return
        if not self.viewer.start_time_calibration(mode):
            self.controls.set_time_calibration_error("无法开始校准，请检查 Waveform ROI。")
            return
        self._pending_time_calibration = (mode, dict(data))
        if mode == "adjacent_div":
            message = "请点击任意两条相邻竖主网格线；只取比例，Waveform ROI 左边界仍为 t=0。"
        else:
            message = f"请依次点击 {data['time1']:g} 和 {data['time2']:g} {data['unit']} 对应的位置。"
        self.controls.time_calibration_status.setText(message)
        self.controls.time_calibration_status.setStyleSheet("color:#1d4ed8;")
        self.statusBar().showMessage(message)

    def _time_point_selected(self, mode: str, count: int) -> None:
        if count == 1:
            message = "第 1 个时间校准点已记录，请点击第 2 个点。"
            self.controls.time_calibration_status.setText(message)
            self.statusBar().showMessage(message)

    def _interaction_cancelled(self, kind: str) -> None:
        if kind.startswith("time:"):
            self._pending_time_calibration = None
            waveform_roi = self.viewer.roi("waveform")
            if self._time_calibration is not None and waveform_roi is not None:
                self.controls.show_time_calibration(self._time_calibration, waveform_roi)
            else:
                self.controls.clear_time_calibration_status()
        self.statusBar().showMessage("当前框选/校准操作已取消。")

    def _time_points_selected(self, mode: str, points: tuple) -> None:
        pending = self._pending_time_calibration
        waveform_roi = self.viewer.roi("waveform")
        if pending is None or pending[0] != mode or waveform_roi is None:
            self.controls.set_time_calibration_error("校准状态已失效，请重新开始。")
            return
        data = pending[1]
        x1 = points[0][0]
        x2 = points[1][0]
        try:
            if mode == "adjacent_div":
                calibration = calibrate_adjacent_div(
                    x1,
                    x2,
                    data["value"],
                    data["unit"],
                    roi_left_pixel=waveform_roi[0],
                )
            else:
                calibration = calibrate_two_time_points(
                    x1,
                    data["time1"],
                    x2,
                    data["time2"],
                    data["unit"],
                )
        except CalibrationError as exc:
            self._time_calibration = None
            self._pending_time_calibration = None
            self.viewer.clear_time_calibration()
            self.controls.set_time_calibration_error(str(exc))
            QMessageBox.warning(self, "时间校准失败", str(exc))
            return

        warning = ""
        if self._time_calibration is not None:
            difference = scale_difference_percent(self._time_calibration, calibration)
            if difference > 2.0:
                warning = f"与上一次校准的时间比例相差 {difference:.2f}%"
        self._time_calibration = calibration
        self._pending_time_calibration = None
        self.controls.show_time_calibration(calibration, waveform_roi, warning)
        self.statusBar().showMessage("时间轴校准完成。" + (f" {warning}。" if warning else ""))

    def _clear_time_calibration(self) -> None:
        self._time_calibration = None
        self._pending_time_calibration = None
        self.viewer.clear_time_calibration()
        self.controls.clear_time_calibration_status()
        self.statusBar().showMessage("时间轴校准已清除。")

    def _on_time_per_div_changed(self) -> None:
        if self._time_calibration is None:
            return
        if self._time_calibration.source == "adjacent_div":
            self._time_calibration = None
            self._pending_time_calibration = None
            self.viewer.clear_time_calibration()
            self.controls.set_time_calibration_error("Time/div 已改变，请重新执行相邻 div 校准。")
            return
        waveform_roi = self.viewer.roi("waveform")
        if waveform_roi is not None:
            self.controls.show_time_calibration(self._time_calibration, waveform_roi)

    def _push_grid_history(self) -> None:
        self._grid_history.append(self._grid_spacing)
        if len(self._grid_history) > 20:
            self._grid_history.pop(0)

    def _detect_grid(self) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "请先打开图片", "网格识别需要图片和 Waveform ROI。")
            return
        roi = self.viewer.roi("waveform")
        if roi is None:
            QMessageBox.information(self, "缺少波形区", "请先框选波形绘图区。")
            return
        result = detect_grid_spacing_details(self._image_path, roi)
        self._push_grid_history()
        self._grid_spacing = (result.x_spacing, result.y_spacing, result.y_confidence)
        self.controls.show_grid_detection(
            result.x_spacing,
            result.y_spacing,
            result.confidence,
            x_confidence=result.x_confidence,
            y_confidence=result.y_confidence,
        )
        self.statusBar().showMessage(
            f"网格识别完成：横向 {result.x_spacing:.2f} px/div，竖向 {result.y_spacing:.2f} px/div，竖向置信度 {result.y_confidence:.0%}。"
        )

    def _start_manual_vertical_grid(self) -> None:
        if not self.viewer.start_vertical_grid_calibration():
            QMessageBox.information(self, "无法校准网格", "请先打开图片并确认 Waveform ROI。")
            return
        self.result_tabs.setCurrentIndex(0)
        self.statusBar().showMessage("请点击两条相邻水平主网格线；上下顺序不限，用于校准竖向 px/div。")

    def _vertical_grid_point_selected(self, count: int) -> None:
        self.statusBar().showMessage(f"已选择第 {count} 条水平网格线；上下顺序不限，还需 {2 - count} 条。")

    def _vertical_grid_points_selected(self, points: tuple) -> None:
        if len(points) != 2:
            return
        y_spacing = abs(float(points[1][1]) - float(points[0][1]))
        if y_spacing < 5:
            self.statusBar().showMessage("两条网格线太近；请点击相邻的水平主网格线。")
            return
        x_spacing = self._grid_spacing[0] if self._grid_spacing is not None else 0.0
        self._push_grid_history()
        self._grid_spacing = (x_spacing, y_spacing, 1.0)
        self.controls.show_grid_detection(x_spacing, y_spacing, 1.0, y_confidence=1.0, source="手动")
        self.statusBar().showMessage(f"手动竖向网格校准完成：{y_spacing:.2f} px/div。")

    def _undo_grid_calibration(self) -> None:
        if not self._grid_history:
            self.statusBar().showMessage("没有可撤销的网格校准。")
            return
        self._grid_spacing = self._grid_history.pop()
        if self._grid_spacing is None:
            self.controls.clear_grid_detection()
        else:
            x_spacing, y_spacing, confidence = self._grid_spacing
            self.controls.show_grid_detection(x_spacing, y_spacing, confidence, y_confidence=confidence, source="恢复")
        suffix = "；已提取曲线如需采用新网格，请重新提取。" if self._extracted_curves else "。"
        self.statusBar().showMessage(f"网格校准已撤销{suffix}")

    def _start_zero_level(self, channel: str) -> None:
        if not channel or channel not in {item.channel for item in self._confirmed_channel_settings}:
            QMessageBox.information(self, "尚未选择通道", "请先勾选通道的“参数确认”并应用。")
            return
        if not self.viewer.start_zero_level_selection(channel):
            QMessageBox.information(self, "无法设置零位", "请先打开图片并确认 Waveform ROI。")
            return
        self.result_tabs.setCurrentIndex(0)
        self.statusBar().showMessage(f"请在绿色 Waveform ROI 中点击 {channel} 的 0 值水平位置。")

    def _channel_color(self, channel: str) -> QColor:
        setting = next((item for item in self._confirmed_channel_settings if item.channel == channel), None)
        return QColor(setting.color_hex) if setting is not None else QColor("white")

    def _apply_zero_level(
        self,
        channel: str,
        y_pixel: int,
        *,
        clicked_y: int | None = None,
        confidence: float = 0.0,
        push_undo: bool = False,
    ) -> None:
        self._zero_levels[channel] = int(y_pixel)
        self.viewer.set_zero_marker(channel, int(y_pixel), self._channel_color(channel))
        if channel in self._extracted_curves:
            if push_undo:
                self._extraction_undo.append(self._curves_snapshot())
                self._extraction_redo.clear()
            self._extracted_curves[channel] = update_curve_zero_level(self._extracted_curves[channel], y_pixel)
            current_tab = self.result_tabs.currentIndex()
            self._refresh_extracted_view()
            self.result_tabs.setCurrentIndex(current_tab)
        self.controls.show_zero_level(channel, int(y_pixel), clicked_y=clicked_y, confidence=confidence)

    def _zero_level_selected(self, channel: str, y_pixel: int) -> None:
        setting = next((item for item in self._confirmed_channel_settings if item.channel == channel), None)
        roi = self.viewer.roi("waveform")
        snapped_y, snap_confidence = y_pixel, 0.0
        if self._image_path is not None and setting is not None and roi is not None:
            search_radius = 12
            if self._grid_spacing is not None and self._grid_spacing[1] > 0:
                search_radius = max(6, round(self._grid_spacing[1] * 0.25))
            snapped_y, snap_confidence = snap_zero_level_to_color(
                self._image_path,
                roi,
                y_pixel,
                setting.color_hex,
                search_radius=search_radius,
                color_tolerance=self.controls.color_tolerance.value(),
            )
        self._apply_zero_level(channel, snapped_y, clicked_y=y_pixel, confidence=snap_confidence, push_undo=True)
        self.statusBar().showMessage(
            f"{channel} 零位：点击 y={y_pixel}px，同色轨迹吸附到 y={snapped_y}px（{snap_confidence:.0%}）。"
        )

    def _nudge_zero_level(self, channel: str, delta: int) -> None:
        if channel not in self._zero_levels:
            self.statusBar().showMessage("请先点击一次该通道零位，再用 ↑/↓ 微调。")
            return
        new_y = self._zero_levels[channel] + int(delta)
        roi = self.viewer.roi("waveform")
        if roi is not None:
            _x, top, _width, height = roi
            new_y = min(max(new_y, top), top + height - 1)
        self._apply_zero_level(channel, new_y, push_undo=True)
        self.statusBar().showMessage(f"{channel} 零位已微调到 y={new_y}px。")

    def _extract_curves(self) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "请先打开图片", "曲线提取仅适用于已打开的截图。")
            return
        if not self._confirmed_channel_settings:
            QMessageBox.information(self, "没有已选通道", "请勾选需要提取通道的“参数确认”，再点击应用。")
            return
        roi = self.viewer.roi("waveform")
        if roi is None:
            QMessageBox.information(self, "缺少 Waveform ROI", "请先确认绿色波形绘图区。")
            return
        pixels_per_div = self.controls.vertical_pixels_per_div.value()
        if pixels_per_div <= 0:
            self._detect_grid()
            pixels_per_div = self.controls.vertical_pixels_per_div.value()
        if pixels_per_div <= 0:
            QMessageBox.warning(self, "纵向校准不足", "无法识别横向网格间距，请手动填写纵向 px/div。")
            return

        curves: dict[str, ExtractedCurve] = {}
        failures = []
        grid_confidence = 0.90
        if self._grid_spacing is not None:
            detected_y = self._grid_spacing[1]
            if detected_y > 0 and abs(pixels_per_div - detected_y) / detected_y <= 0.02:
                grid_confidence = self._grid_spacing[2]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for setting in self._confirmed_channel_settings:
                try:
                    curves[setting.channel] = extract_colored_curve(
                        self._image_path,
                        roi,
                        setting,
                        pixels_per_div=pixels_per_div,
                        zero_y_pixel=self._zero_levels.get(setting.channel),
                        color_tolerance=self.controls.color_tolerance.value(),
                        grid_confidence=grid_confidence,
                    )
                except ValueError as exc:
                    failures.append(str(exc))
        finally:
            QApplication.restoreOverrideCursor()
        if not curves:
            QMessageBox.warning(self, "未提取到曲线", "\n".join(failures) or "请检查通道颜色和 Waveform ROI。")
            return
        self._extracted_curves = curves
        self._extraction_undo.clear()
        self._extraction_redo.clear()
        self._refresh_extracted_view()
        if failures:
            QMessageBox.warning(self, "部分通道提取失败", "\n".join(failures))

    def _curves_snapshot(self) -> dict[str, ExtractedCurve]:
        return {channel: curve.copy() for channel, curve in self._extracted_curves.items()}

    def _sync_zero_markers_from_curves(self, curves: list[ExtractedCurve]) -> None:
        for curve in curves:
            y_pixel = int(round(curve.zero_y_pixel))
            self._zero_levels[curve.channel] = y_pixel
            self.viewer.set_zero_marker(curve.channel, y_pixel, self._channel_color(curve.channel))

    def _refresh_extracted_view(self) -> None:
        curves = list(self._extracted_curves.values())
        if not curves or self._image_path is None:
            return
        self._sync_zero_markers_from_curves(curves)
        first = curves[0]
        if self._time_calibration is not None:
            x = np.array([self._time_calibration.time_at_pixel(value) for value in first.x_pixels])
            x_name, x_unit = "Time", "s"
        else:
            x = first.x_pixels.copy()
            x_name, x_unit = "Image X", "px"
        data = CsvWaveformData(
            path=self._image_path,
            x_name=x_name,
            x_unit=x_unit,
            x=x,
            channels=[
                ChannelSeries(curve.channel, curve.unit, curve.values.copy(), color_hex=curve.color_hex)
                for curve in curves
            ],
            metadata={"source": "image extraction"},
        )
        self._extracted_data = data
        self.extracted_viewer.set_data(data)
        if self._analysis_markers is not None:
            self._update_analysis_overlays()
        self.controls.show_extraction_results(curves)
        self.result_tabs.setTabEnabled(1, True)
        self.result_tabs.setCurrentIndex(1)
        summary = ", ".join(f"{curve.channel} {curve.confidence:.0%}" for curve in curves)
        self.statusBar().showMessage(f"曲线提取完成：{summary}。Missing 已插值；可框选删除误识别点。")

    def _start_delete_region(self, channel: str) -> None:
        if channel not in self._extracted_curves:
            QMessageBox.information(self, "没有可编辑曲线", "请先提取曲线并选择通道。")
            return
        self.result_tabs.setCurrentIndex(0)
        self.viewer.start_roi_selection(f"delete:{channel}")
        self.statusBar().showMessage(f"请在源截图上框住 {channel} 的误识别点；框内点会删除并插值。")

    def _delete_extraction_region(self, channel: str, roi: tuple[int, int, int, int]) -> None:
        curve = self._extracted_curves.get(channel)
        if curve is None:
            return
        self._extraction_undo.append(self._curves_snapshot())
        self._extraction_redo.clear()
        self._extracted_curves[channel] = remove_region_and_interpolate(curve, roi)
        self._refresh_extracted_view()

    def _undo_extraction(self) -> None:
        if not self._extraction_undo:
            self.statusBar().showMessage("没有可撤销的曲线编辑。")
            return
        self._extraction_redo.append(self._curves_snapshot())
        self._extracted_curves = self._extraction_undo.pop()
        self._refresh_extracted_view()

    def _redo_extraction(self) -> None:
        if not self._extraction_redo:
            self.statusBar().showMessage("没有可重做的曲线编辑。")
            return
        self._extraction_undo.append(self._curves_snapshot())
        self._extracted_curves = self._extraction_redo.pop()
        self._refresh_extracted_view()

    def _analysis_inputs(self):  # noqa: ANN201
        if self._extracted_data is None:
            raise ValueError("Stage 4 需要已提取图片曲线或已加载 CSV。")
        voltage_name = self.controls.voltage_channel.currentText()
        current_name = self.controls.current_channel.currentText()
        gate_name = self.controls.gate_channel.currentText()
        gate_name = "" if gate_name == "—" else gate_name
        if not voltage_name or not current_name or voltage_name == current_name:
            raise ValueError("请选择不同的 Voltage 和 Current 通道。")
        if gate_name and gate_name in {voltage_name, current_name}:
            raise ValueError("Gate/Vgs 必须选择第三个独立通道。")
        if self._image_path is not None:
            if self._time_calibration is None:
                raise ValueError("图片 Stage 4 需要先完成时间轴校准。")
            voltage_curve = self._extracted_curves.get(voltage_name)
            current_curve = self._extracted_curves.get(current_name)
            gate_curve = self._extracted_curves.get(gate_name) if gate_name else None
            x = self._extracted_data.x
        else:
            voltage_curve = next((item for item in self._extracted_data.channels if item.name == voltage_name), None)
            current_curve = next((item for item in self._extracted_data.channels if item.name == current_name), None)
            gate_curve = next((item for item in self._extracted_data.channels if item.name == gate_name), None)
            factor = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "ps": 1e-12}.get(
                self._extracted_data.x_unit
            )
            if factor is None:
                raise ValueError("CSV 的 X 轴单位不是可识别的时间单位。")
            x = self._extracted_data.x * factor
        if voltage_curve is None or current_curve is None:
            raise ValueError("所选 Voltage/Current 曲线不存在。")
        voltage_units = {"V", "mV", "kV"}
        current_units = {"A", "mA", "kA"}
        if getattr(voltage_curve, "unit", "") not in voltage_units:
            raise ValueError(
                f"Voltage 通道 {voltage_name} 的单位是 {getattr(voltage_curve, 'unit', '') or '空'}，请改选 V/mV/kV 通道。"
            )
        if getattr(current_curve, "unit", "") not in current_units:
            raise ValueError(
                f"Current 通道 {current_name} 的单位是 {getattr(current_curve, 'unit', '') or '空'}，请改选 A/mA/kA 通道。"
            )
        if self._image_path is not None:
            missing_zero = [
                curve.channel
                for curve in (voltage_curve, current_curve)
                if getattr(curve, "zero_score", 1.0) < 1.0
            ]
            if missing_zero:
                raise ValueError(
                    "图像计算 Eoff/di/dt 前，请先为 "
                    + ", ".join(missing_zero)
                    + " 点击零位；零位确认后重新提取或微调曲线。"
                )
        return x, voltage_curve, current_curve, gate_curve

    def _active_analysis_viewer(self) -> WaveformViewer:
        return self.csv_viewer if self._image_path is None else self.extracted_viewer

    def _detect_analysis_markers(
        self,
        x: np.ndarray,
        voltage,  # noqa: ANN001
        current,  # noqa: ANN001
        gate,  # noqa: ANN001
    ) -> MarkerSet:
        event = self.controls.event_type.currentText()
        eoff = self._scope_wbg_measurements.get("WBGEOFF")
        if event == "Turn-off" and gate is not None and eoff is not None:
            return detect_turnoff_wbg_markers(
                x,
                current.values,
                voltage.values,
                gate.values,
                gate_threshold=self._analysis_threshold_overrides.get("start", eoff.start_absolute),
                current_end_threshold=self._analysis_threshold_overrides.get("end", eoff.end_absolute),
                gate_percent=eoff.start_percent,
                current_end_percent=eoff.end_percent,
                region=eoff.region,
            )
        return detect_switching_markers(
            x,
            current.values,
            event,
            self.controls.threshold_fraction.value(),
            voltage=voltage.values,
            gate=None if gate is None else gate.values,
            start_threshold_override=self._analysis_threshold_overrides.get("start"),
            end_threshold_override=self._analysis_threshold_overrides.get("end"),
        )

    def _auto_detect_markers(self) -> None:
        try:
            x, voltage, current, gate = self._analysis_inputs()
            self._analysis_threshold_overrides.clear()
            markers = self._detect_analysis_markers(x, voltage, current, gate)
        except ValueError as exc:
            QMessageBox.warning(self, "Marker 检测失败", str(exc))
            return
        self._analysis_markers = markers
        self.controls.show_markers(
            markers.start,
            markers.end,
            "s",
            markers.start_rule,
            markers.end_rule,
        )
        self._update_analysis_overlays()
        self.result_tabs.setCurrentIndex(0 if self._image_path is None else 1)
        self.statusBar().showMessage("Marker 与 Threshold 已自动生成；可在曲线图中拖动后 Recalculate。")

    def _markers_dragged(self, markers: dict) -> None:
        if "Start" not in markers or "End" not in markers:
            return
        start, end = sorted((float(markers["Start"]), float(markers["End"])))
        previous = self._analysis_markers
        if previous is None:
            previous = MarkerSet(start, end, self.controls.threshold_fraction.value())
        self._analysis_markers = MarkerSet(
            start,
            end,
            previous.threshold_fraction,
            previous.start_signal,
            previous.end_signal,
            previous.start_threshold,
            previous.end_threshold,
            previous.start_rule,
            previous.end_rule,
            previous.event,
            previous.profile,
        )
        self.controls.show_markers(start, end, "s", previous.start_rule, previous.end_rule)
        self._update_analysis_overlays()

    def _threshold_dragged(self, channel: str, value: float) -> None:
        if self._analysis_markers is None:
            return
        voltage_name = self.controls.voltage_channel.currentText()
        current_name = self.controls.current_channel.currentText()
        gate_name = self.controls.gate_channel.currentText()
        signal_channels = {"Current": current_name, "Voltage": voltage_name, "Gate": gate_name}
        start_channel = signal_channels.get(self._analysis_markers.start_signal, voltage_name)
        role = "start" if channel == start_channel else "end"
        self._analysis_threshold_overrides[role] = float(value)
        try:
            x, voltage, current, gate = self._analysis_inputs()
            markers = self._detect_analysis_markers(x, voltage, current, gate)
        except ValueError as exc:
            self.statusBar().showMessage(f"Threshold 调整无效：{exc}")
            return
        self._analysis_markers = markers
        self.controls.show_markers(markers.start, markers.end, "s", markers.start_rule, markers.end_rule)
        self._update_analysis_overlays()
        equivalent = self._equivalent_threshold_percent(channel, value)
        self.statusBar().showMessage(
            f"{channel} Threshold = {value:.6g}（约 {equivalent:.1f}%）；Marker 已同步，规则模板未修改。"
        )

    def _equivalent_threshold_percent(self, channel: str, value: float) -> float:
        if self._extracted_data is None:
            return 0.0
        series = next((item for item in self._extracted_data.channels if item.name == channel), None)
        if series is None or series.values.size < 10:
            return 0.0
        count = series.values.size
        width = max(3, round(count * 0.10))
        pre = float(np.nanmedian(series.values[round(count * 0.10) : round(count * 0.10) + width]))
        post = float(np.nanmedian(series.values[round(count * 0.80) : round(count * 0.80) + width]))
        if post == pre:
            return 0.0
        low, high = sorted((pre, post))
        return (value - low) / (high - low) * 100.0

    def _threshold_label(self, channel: str, value: float, fallback: str) -> str:
        if self._extracted_data is None:
            return fallback or "Threshold"
        base = fallback.split()[0] if fallback else "Threshold"
        percent = self._equivalent_threshold_percent(channel, value)
        return f"{base} {percent:.1f}%"

    def _update_analysis_overlays(self) -> None:
        markers = self._analysis_markers
        if markers is None:
            return
        voltage_name = self.controls.voltage_channel.currentText()
        current_name = self.controls.current_channel.currentText()
        gate_name = self.controls.gate_channel.currentText()
        signal_channels = {"Current": current_name, "Voltage": voltage_name, "Gate": gate_name}
        start_channel = signal_channels.get(markers.start_signal, voltage_name)
        end_channel = signal_channels.get(markers.end_signal, voltage_name)
        thresholds: dict[str, tuple[float, str]] = {}
        if markers.start_threshold is not None:
            thresholds[start_channel] = (
                markers.start_threshold,
                self._threshold_label(start_channel, markers.start_threshold, markers.start_rule),
            )
        if markers.end_threshold is not None:
            thresholds[end_channel] = (
                markers.end_threshold,
                self._threshold_label(end_channel, markers.end_threshold, markers.end_rule),
            )
        self._active_analysis_viewer().set_analysis_overlays(
            {"Start": markers.start, "End": markers.end},
            thresholds=thresholds,
            marker_labels={"Start": f"Start · {markers.start_rule}", "End": f"End · {markers.end_rule}"},
            marker_channels={"Start": start_channel, "End": end_channel},
        )

    def _recalculate_analysis(self) -> None:
        if (
            self._analysis_markers is not None
            and self._analysis_markers.event
            and self._analysis_markers.event != self.controls.event_type.currentText()
        ):
            self._analysis_markers = None
            self._analysis_threshold_overrides.clear()
        if self._analysis_markers is None:
            self._auto_detect_markers()
        if self._analysis_markers is None:
            return
        try:
            x, voltage, current, gate = self._analysis_inputs()
            common = {
                "voltage_confidence": getattr(voltage, "confidence", 1.0),
                "current_confidence": getattr(current, "confidence", 1.0),
            }
            if self.controls.event_type.currentText() == "Reverse recovery":
                metrics = calculate_reverse_recovery_metrics(
                    x,
                    voltage.values,
                    voltage.unit,
                    current.values,
                    current.unit,
                    self._analysis_markers,
                    **common,
                )
            else:
                slew_kwargs = {}
                if "current" in self._scope_slew_windows:
                    slew_kwargs["current_slew_window"] = self._scope_slew_windows["current"]
                if "voltage" in self._scope_slew_windows:
                    slew_kwargs["voltage_slew_window"] = self._scope_slew_windows["voltage"]
                if slew_kwargs:
                    slew_kwargs["slew_window_source"] = "ZIP SET"
                metrics = calculate_switching_metrics(
                    x,
                    voltage.values,
                    voltage.unit,
                    current.values,
                    current.unit,
                    self._analysis_markers,
                    event=self.controls.event_type.currentText(),
                    gate=None if gate is None else gate.values,
                    gate_unit="V" if gate is None else gate.unit,
                    **slew_kwargs,
                    **common,
                )
                zip_metrics = None
                zip_status = "未找到同名 ZIP；原始 WFM + SET 结果不可计算。"
                if self._scope_zip_path is not None:
                    event = self.controls.event_type.currentText()
                    raw_iec = calculate_wfm_iec(self._scope_zip_path, event)
                    raw_set = calculate_wfm_set(self._scope_zip_path, event)
                    if raw_iec is not None:
                        metrics = replace(
                            metrics,
                            energy_joule=raw_iec.energy_joule,
                            voltage_peak=raw_iec.voltage_peak,
                            current_peak=raw_iec.current_peak,
                            delay_seconds=raw_iec.delay_seconds,
                            transition_seconds=raw_iec.transition_seconds,
                            total_switching_seconds=raw_iec.total_switching_seconds,
                            duration_seconds=raw_iec.end_seconds - raw_iec.start_seconds,
                            energy_rule=raw_iec.energy_rule,
                            timing_rule=raw_iec.timing_rule,
                            profile="IEC（ZIP 原始 WFM）",
                        )
                    zip_overrides = {}
                    current_ddt = calculate_wfm_ddt(self._scope_zip_path, "current")
                    voltage_ddt = calculate_wfm_ddt(self._scope_zip_path, "voltage")
                    if current_ddt is not None:
                        zip_overrides["custom_di_dt_a_per_s"] = current_ddt.value_per_s
                    if voltage_ddt is not None:
                        zip_overrides["custom_dv_dt_v_per_s"] = voltage_ddt.value_per_s
                    if raw_set is not None:
                        zip_metrics = replace(
                            metrics,
                            energy_joule=raw_set.energy_joule,
                            voltage_peak=raw_set.voltage_peak,
                            current_peak=raw_set.current_peak,
                            delay_seconds=raw_set.delay_seconds,
                            transition_seconds=raw_set.transition_seconds,
                            total_switching_seconds=raw_set.total_switching_seconds,
                            duration_seconds=raw_set.end_seconds - raw_set.start_seconds,
                            energy_rule=raw_set.energy_rule,
                            timing_rule=raw_set.timing_rule,
                            profile="ZIP WFM + Tek WBG SET",
                            slew_window_source="ZIP WFM",
                            **zip_overrides,
                        )
                        zip_status = ""
                    else:
                        zip_status = "同名 ZIP 中缺少可读的 WFM 或 WBG SET。"
                elif gate is not None:
                    try:
                        event = self.controls.event_type.currentText()
                        reference_markers = detect_wbg_reference_markers(
                            x, current.values, voltage.values, gate.values, event
                        )
                        reference_kwargs = dict(slew_kwargs)
                        if event == "Turn-on":
                            reference_kwargs.update(
                                turnon_timing_signal="ID",
                                turnon_timing_rule="ZIP 预设: td(on) Vgs10→Id10；tr Id10→Id90",
                            )
                        zip_metrics = calculate_switching_metrics(
                            x,
                            voltage.values,
                            voltage.unit,
                            current.values,
                            current.unit,
                            reference_markers,
                            event=event,
                            gate=gate.values,
                            gate_unit=gate.unit,
                            **reference_kwargs,
                            **common,
                        )
                        zip_status = ""
                    except ValueError as exc:
                        zip_status = f"截图/CSV 的 ZIP 规则参考值不可计算：{exc}"
        except ValueError as exc:
            QMessageBox.warning(self, "重新计算失败", str(exc))
            return
        if self.controls.event_type.currentText() == "Reverse recovery":
            self.controls.show_reverse_recovery_metrics(metrics, voltage, current)
        else:
            self.controls.show_analysis_metrics(metrics, zip_metrics, zip_status)
        self.statusBar().showMessage("Stage 4 指标已重新计算。")

    def _settings_applied(self, settings: list) -> None:
        self._confirmed_channel_settings = settings
        self.controls.set_extraction_channels(settings)
        corrected = [item.channel for item in settings if item.apply_probe_ratio_correction]
        suffix = f"；已对 {', '.join(corrected)} 应用 probe ratio 修正" if corrected else "；未应用 probe ratio 修正"
        self.statusBar().showMessage(f"已应用 {len(settings)} 个通道参数{suffix}。")
