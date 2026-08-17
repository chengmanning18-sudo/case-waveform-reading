from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from models.channel_setting import ConfirmedChannelSetting
from models.calibration_model import TimeCalibration
from models.ocr_models import OcrParseResult
from core.csv_waveform import CsvWaveformData


CHANNELS = [*(f"CH{i}" for i in range(1, 9)), "MATH1"]
SCALE_UNITS = ["V", "mV", "kV", "A", "mA", "kA", "W", "mW", "kW", "MW"]
TIME_UNITS = ["ps", "ns", "µs", "ms", "s"]
DEFAULT_CHANNEL_COLORS = {
    "CH1": "#ffd400",
    "CH2": "#22cbd3",
    "CH3": "#d24a63",
    "CH4": "#78a52b",
    "CH5": "#d98722",
    "CH6": "#4c7fff",
    "CH7": "#d94ba5",
    "CH8": "#40d89a",
    "MATH1": "#ff9800",
}


class ControlPanel(QWidget):
    open_image_requested = Signal()
    open_csv_requested = Signal()
    select_roi_requested = Signal(str)
    auto_roi_requested = Signal()
    fit_view_requested = Signal()
    run_ocr_requested = Signal()
    settings_applied = Signal(object)
    time_calibration_requested = Signal(str, object)
    time_calibration_clear_requested = Signal()
    time_per_div_changed = Signal()
    grid_detection_requested = Signal()
    manual_grid_requested = Signal()
    grid_undo_requested = Signal()
    zero_level_requested = Signal(str)
    zero_level_nudge_requested = Signal(str, int)
    extract_curves_requested = Signal()
    delete_region_requested = Signal(str)
    extraction_undo_requested = Signal()
    extraction_redo_requested = Signal()
    auto_markers_requested = Signal()
    recalculate_requested = Signal()
    marker_times_edited = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(360)
        self._updating_ui = False
        self._time_from_ocr = False
        self._updating_markers = False
        self._channel_colors = dict(DEFAULT_CHANNEL_COLORS)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        self.source_group = QGroupBox("1. 数据源与视图")
        image_layout = QVBoxLayout(self.source_group)
        top = QHBoxLayout()
        open_button = QPushButton("打开图片…")
        open_button = self._action_button("打开图片", "打开示波器截图。", 82)
        open_button.clicked.connect(lambda: self.open_image_requested.emit())
        top.addWidget(open_button)
        open_csv_button = QPushButton("打开示波器 CSV…")
        open_csv_button = self._action_button("打开 CSV", "打开示波器导出的 CSV/TXT/TSV 波形数据。", 82)
        open_csv_button.clicked.connect(lambda: self.open_csv_requested.emit())
        top.addWidget(open_csv_button)
        fit_button = QPushButton("适应窗口")
        fit_button = self._action_button("适配视图", "将当前图片或波形缩放到窗口内。", 82)
        fit_button.clicked.connect(lambda: self.fit_view_requested.emit())
        top.addWidget(fit_button)
        top.addStretch(1)
        image_layout.addLayout(top)
        self.image_label = QLabel("尚未打开数据文件")
        self.image_label.setWordWrap(True)
        image_layout.addWidget(self.image_label)
        roi_buttons = QHBoxLayout()
        self.auto_roi_button = QPushButton("自动推荐两个区域")
        self.auto_roi_button.setText("自动推荐区域")
        self.ocr_region_selector = QComboBox()
        self.ocr_region_selector.addItem("OCR 区域 1（顶部信息）", "ocr_1")
        self.ocr_region_selector.addItem("OCR 区域 2（底部通道卡）", "ocr_2")
        self.ocr_region_selector.addItem("OCR 区域 3（右侧测量）", "ocr_3")
        self.ocr_roi_button = QPushButton("重框所选 OCR 区域")
        self.waveform_roi_button = QPushButton("重框波形绘图区")
        self.auto_roi_button = self._action_button("自动 ROI", "自动推荐 OCR 区域和波形绘图区。", 82)
        self.auto_roi_button.clicked.connect(lambda: self.auto_roi_requested.emit())
        self.ocr_roi_button = self._action_button("框选 OCR", "重新框选当前下拉框选择的 OCR 区域。", 82)
        self.ocr_roi_button.clicked.connect(
            lambda: self.select_roi_requested.emit(str(self.ocr_region_selector.currentData()))
        )
        self.waveform_roi_button = self._action_button("框选波形", "重新框选用于颜色曲线提取的波形绘图区。", 88)
        self.waveform_roi_button.clicked.connect(lambda: self.select_roi_requested.emit("waveform"))
        roi_buttons.addWidget(self.auto_roi_button)
        roi_buttons.addWidget(self.ocr_region_selector)
        roi_buttons.addWidget(self.ocr_roi_button)
        roi_buttons.addWidget(self.waveform_roi_button)
        roi_buttons.addStretch(1)
        image_layout.addLayout(roi_buttons)
        self.roi_label = QLabel("OCR 1/2/3：未选择；Waveform：未选择")
        self.roi_label.setWordWrap(True)
        image_layout.addWidget(self.roi_label)
        root.addWidget(self.source_group)

        self.csv_group = QGroupBox("2. CSV 波形与自动测量")
        csv_layout = QVBoxLayout(self.csv_group)
        self.csv_summary = QLabel("尚未打开 CSV。")
        self.csv_summary.setWordWrap(True)
        csv_layout.addWidget(self.csv_summary)
        self.csv_table = QTableWidget(0, 8)
        self.csv_table.setHorizontalHeaderLabels(
            ["通道", "单位", "点数", "最小值", "最大值", "峰峰值", "均值", "RMS"]
        )
        self.csv_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.csv_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.csv_table.verticalHeader().setVisible(False)
        self.csv_table.setMinimumHeight(220)
        csv_layout.addWidget(self.csv_table)
        csv_hint = QLabel(
            "CSV 使用原始采样值直接测量，不需要 OCR、Scale/div 或 ROI。"
            "波形图支持滚轮缩放、拖动平移、双击复位。"
        )
        csv_hint.setWordWrap(True)
        csv_layout.addWidget(csv_hint)
        self.csv_group.setVisible(False)
        root.addWidget(self.csv_group, 1)

        self.ocr_group = QGroupBox("2. 图片参数 OCR 与人工确认")
        ocr_layout = QVBoxLayout(self.ocr_group)
        run_row = QHBoxLayout()
        self.run_button = QPushButton("识别全部 OCR 区域")
        self.run_button = self._action_button("运行 OCR", "识别所有已框选的 OCR 区域。", 86)
        self.run_button.clicked.connect(lambda: self.run_ocr_requested.emit())
        run_row.addWidget(self.run_button)
        self.ocr_status = QLabel("OCR 结果仅作为候选值，点击“应用”前请确认。")
        run_row.addWidget(self.ocr_status, 1)
        ocr_layout.addLayout(run_row)

        time_form = QFormLayout()
        time_row = QHBoxLayout()
        self.time_value = QDoubleSpinBox()
        self.time_value.setDecimals(6)
        self.time_value.setRange(0.0, 1e12)
        self.time_value.setSpecialValueText("未识别")
        self.time_unit = QComboBox()
        self.time_unit.addItems(TIME_UNITS)
        self.time_confirmed = QCheckBox("已确认")
        time_row.addWidget(self.time_value)
        time_row.addWidget(self.time_unit)
        time_row.addWidget(self.time_confirmed)
        time_row.addStretch(1)
        time_form.addRow("Time/div", time_row)
        ocr_layout.addLayout(time_form)
        self.time_value.valueChanged.connect(self._on_time_value_edited)
        self.time_unit.currentTextChanged.connect(self._on_time_value_edited)
        self.time_confirmed.toggled.connect(lambda _checked: self.time_per_div_changed.emit())

        self.table = QTableWidget(len(CHANNELS), 12)
        self.table.setHorizontalHeaderLabels(
            [
                "通道",
                "Scale/div",
                "单位",
                "Offset",
                "单位",
                "Probe ratio",
                "来源",
                "参数确认",
                "倍率确认",
                "应用 ratio 修正",
                "有效 Scale/div",
                "曲线颜色",
            ]
        )
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setMinimumHeight(330)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        for row, channel in enumerate(CHANNELS):
            channel_item = QTableWidgetItem(channel)
            channel_item.setFlags(channel_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, channel_item)

            scale = self._number_spinbox(0.0, 1e12, 6)
            scale.setSpecialValueText("—")
            self.table.setCellWidget(row, 1, scale)
            scale_unit = QComboBox()
            scale_unit.addItems(SCALE_UNITS)
            scale_unit.setCurrentText("W" if channel.startswith("MATH") else "V")
            self.table.setCellWidget(row, 2, scale_unit)

            offset = self._number_spinbox(-1e12, 1e12, 6)
            self.table.setCellWidget(row, 3, offset)
            offset_unit = QComboBox()
            offset_unit.addItems(SCALE_UNITS)
            offset_unit.setCurrentText(scale_unit.currentText())
            self.table.setCellWidget(row, 4, offset_unit)

            ratio = self._number_spinbox(0.1, 100000.0, 3)
            ratio.setValue(1.0)
            ratio.setSuffix(" ×")
            ratio.setToolTip("可输入 0.1–100000；必须根据截图/探头设置确认，不能由 Scale/div 推断。")
            self.table.setCellWidget(row, 5, ratio)
            source = QTableWidgetItem("未识别，请手动填写")
            source.setForeground(QColor("#b45309"))
            self.table.setItem(row, 6, source)

            parameter_confirmed = QCheckBox()
            parameter_confirmed.setToolTip("确认本行 Scale/div、单位和 Offset 均已核对。")
            self.table.setCellWidget(row, 7, self._centered(parameter_confirmed))
            ratio_confirmed = QCheckBox()
            ratio_confirmed.setToolTip("仅表示 Probe ratio 已根据截图或探头设置核对。")
            self.table.setCellWidget(row, 8, self._centered(ratio_confirmed))
            correction = QCheckBox()
            correction.setEnabled(True)
            correction.setToolTip(
                "仅当截图中的 Scale/div 尚未包含探头倍率时启用；多数示波器截图已包含倍率。"
            )
            self.table.setCellWidget(row, 9, self._centered(correction))
            effective = QTableWidgetItem("—")
            self.table.setItem(row, 10, effective)
            color_button = QPushButton()
            color_button.setToolTip("选择截图中该通道波形的颜色，用于颜色曲线提取。")
            color_button.setFixedWidth(82)
            color_button.clicked.connect(lambda _checked=False, r=row: self._choose_channel_color(r))
            self.table.setCellWidget(row, 11, color_button)
            self._refresh_color_button(row)

            scale.valueChanged.connect(lambda _value, r=row: self._on_parameter_edited(r))
            scale_unit.currentTextChanged.connect(lambda _value, r=row: self._on_parameter_edited(r))
            offset.valueChanged.connect(lambda _value, r=row: self._on_parameter_edited(r))
            offset_unit.currentTextChanged.connect(lambda _value, r=row: self._on_parameter_edited(r))
            ratio.valueChanged.connect(lambda _value, r=row: self._on_ratio_edited(r))
            parameter_confirmed.toggled.connect(lambda _checked: self._update_validation())
            ratio_confirmed.toggled.connect(lambda _checked: self._update_validation())
            correction.toggled.connect(lambda _checked, r=row: self._on_correction_toggled(r))

        self.table.resizeColumnsToContents()
        ocr_layout.addWidget(self.table)

        note = QLabel(
            "说明：OCR 只在出现明确的 Probe/Attenuation + 10X、100:1 等文字时自动识别。"
            "需要记录或应用倍率修正时，必须手动填写并单独确认 Probe ratio。"
            "修正公式：有效 Scale/div = 原始 Scale/div × Probe ratio。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#555; padding:4px;")
        ocr_layout.addWidget(note)

        apply_row = QHBoxLayout()
        self.validation_label = QLabel("")
        self.validation_label.setStyleSheet("color:#b91c1c;")
        apply_row.addWidget(self.validation_label, 1)
        apply_button = QPushButton("应用已确认的 OCR / 通道参数")
        apply_button = self._action_button("应用参数", "应用已确认的 OCR/手动通道参数。", 88)
        apply_button.clicked.connect(self._apply)
        apply_row.addWidget(apply_button)
        ocr_layout.addLayout(apply_row)
        root.addWidget(self.ocr_group, 1)

        self.calibration_group = QGroupBox("3. 图片波形时间轴校准")
        calibration_layout = QVBoxLayout(self.calibration_group)
        calibration_hint = QLabel(
            "相邻格只校准 Time/div 比例：可任选两条相邻竖主网格，ROI 左边界仍为 t=0。"
            "两点时间用于已知绝对时间位置。"
        )
        calibration_hint.setWordWrap(True)
        calibration_layout.addWidget(calibration_hint)

        adjacent_row = QGridLayout()
        adjacent_button = self._action_button("相邻格校准", "点击两条相邻主垂直网格线，用 Time/div 标定时间轴。", 100)
        adjacent_button.clicked.connect(self._request_adjacent_calibration)
        adjacent_note = QLabel("任选相邻竖主网格；不会把左点击线当作 t=0。")
        adjacent_note.setWordWrap(True)
        adjacent_row.addWidget(QLabel("方法 1"), 0, 0)
        adjacent_row.addWidget(adjacent_button, 0, 1)
        adjacent_row.addWidget(adjacent_note, 0, 2)
        adjacent_row.setColumnStretch(2, 1)
        calibration_layout.addLayout(adjacent_row)

        two_point_row = QGridLayout()
        two_point_row.addWidget(QLabel("方法 2"), 0, 0)
        two_point_row.addWidget(QLabel("点 1 时间"), 0, 1)
        self.time_point_1 = self._number_spinbox(-1e12, 1e12, 9)
        self.time_point_1.setMinimumWidth(104)
        self.time_point_1.setToolTip("第 1 个已知时间点；点击顺序需与时间从左到右递增一致。")
        two_point_row.addWidget(self.time_point_1, 0, 2)
        two_point_row.addWidget(QLabel("点 2 时间"), 1, 1)
        self.time_point_2 = self._number_spinbox(-1e12, 1e12, 9)
        self.time_point_2.setMinimumWidth(104)
        self.time_point_2.setToolTip("第 2 个已知时间点；点击顺序需与时间从左到右递增一致。")
        two_point_row.addWidget(self.time_point_2, 1, 2)
        self.time_points_unit = QComboBox()
        self.time_points_unit.addItems(TIME_UNITS)
        self.time_points_unit.setCurrentText("µs")
        two_point_row.addWidget(self.time_points_unit, 0, 3)
        two_point_button = self._action_button("两点时间校准", "用两个已知时间点标定时间轴。", 112)
        two_point_button.clicked.connect(self._request_two_point_calibration)
        two_point_row.addWidget(two_point_button, 1, 3)
        two_point_row.setColumnStretch(2, 1)
        calibration_layout.addLayout(two_point_row)

        result_row = QHBoxLayout()
        self.time_calibration_status = QLabel("尚未校准时间轴。")
        self.time_calibration_status.setWordWrap(True)
        result_row.addWidget(self.time_calibration_status, 1)
        clear_button = QPushButton("清除校准")
        clear_button = self._action_button("清除校准", "清除当前时间轴校准。", 82)
        clear_button.clicked.connect(lambda: self.time_calibration_clear_requested.emit())
        result_row.addWidget(clear_button)
        calibration_layout.addLayout(result_row)
        root.addWidget(self.calibration_group)

        self.extraction_group = QGroupBox("4. 颜色曲线提取与纵向校准")
        extraction_layout = QVBoxLayout(self.extraction_group)
        grid_row = QHBoxLayout()
        detect_grid_button = self._action_button(
            "自动网格",
            "自动检测截图中的水平/垂直网格，填写纵向 px/div。",
            86,
        )
        detect_grid_button.clicked.connect(lambda: self.grid_detection_requested.emit())
        grid_row.addWidget(detect_grid_button)
        manual_grid_button = QPushButton("两点校准竖向div")
        manual_grid_button = self._action_button(
            "两点纵校准",
            "手动点两条相邻水平主网格线，校准纵向 px/div；上下顺序不限。",
            96,
        )
        manual_grid_button.clicked.connect(lambda: self.manual_grid_requested.emit())
        grid_row.addWidget(manual_grid_button)
        grid_undo_button = self._action_button("撤销网格", "撤销上一次网格校准。")
        grid_undo_button.clicked.connect(lambda: self.grid_undo_requested.emit())
        grid_row.addWidget(grid_undo_button)
        grid_row.addStretch(1)
        extraction_layout.addLayout(grid_row)

        scale_row = QGridLayout()
        scale_row.addWidget(QLabel("纵向 px/div"), 0, 0)
        self.vertical_pixels_per_div = self._number_spinbox(0.0, 10000.0, 3)
        self.vertical_pixels_per_div.setSpecialValueText("未识别")
        self.vertical_pixels_per_div.setMinimumWidth(110)
        self.vertical_pixels_per_div.setToolTip("每个纵向主网格对应的像素数，可自动识别、两点校准或手动输入。")
        scale_row.addWidget(self.vertical_pixels_per_div, 0, 1)
        scale_row.addWidget(QLabel("颜色容差"), 0, 2)
        self.color_tolerance = self._number_spinbox(5.0, 150.0, 1)
        self.color_tolerance.setValue(52.0)
        self.color_tolerance.setMinimumWidth(86)
        self.color_tolerance.setToolTip("颜色匹配允许范围；误吸同色光标时可适当降低。")
        scale_row.addWidget(self.color_tolerance, 0, 3)
        scale_row.setColumnStretch(1, 1)
        extraction_layout.addLayout(scale_row)
        self.grid_status = QLabel("尚未识别网格。纵向 px/div 会直接影响提取曲线的物理值。")
        self.grid_status.setWordWrap(True)
        extraction_layout.addWidget(self.grid_status)

        zero_row = QHBoxLayout()
        zero_row.addWidget(QLabel("通道零位"))
        self.zero_channel = QComboBox()
        zero_row.addWidget(self.zero_channel)
        zero_button = QPushButton("在波形图点击零位")
        zero_button = self._action_button(
            "设零位",
            "在源图里点击当前通道的 0 值水平位置；Eoff/di/dt 计算会要求电压和电流都已设零位。",
            76,
        )
        zero_button.clicked.connect(
            lambda: self.zero_level_requested.emit(self.zero_channel.currentText())
        )
        zero_row.addWidget(zero_button)
        zero_up_button = QPushButton("↑1px")
        zero_up_button = self._action_button("↑ 1px", "当前通道零位上移 1 像素。", 60)
        zero_up_button.clicked.connect(
            lambda: self.zero_level_nudge_requested.emit(self.zero_channel.currentText(), -1)
        )
        zero_row.addWidget(zero_up_button)
        zero_down_button = QPushButton("↓1px")
        zero_down_button = self._action_button("↓ 1px", "当前通道零位下移 1 像素。", 60)
        zero_down_button.clicked.connect(
            lambda: self.zero_level_nudge_requested.emit(self.zero_channel.currentText(), 1)
        )
        zero_row.addWidget(zero_down_button)
        zero_row.addStretch(1)
        extraction_layout.addLayout(zero_row)
        self.zero_status = QLabel("勾选参数确认后可设置")
        self.zero_status.setWordWrap(True)
        extraction_layout.addWidget(self.zero_status)

        extract_row = QHBoxLayout()
        extract_button = self._action_button(
            "提取曲线",
            "按通道颜色、网格和零位提取曲线。",
            88,
        )
        extract_button.clicked.connect(lambda: self.extract_curves_requested.emit())
        extract_row.addWidget(extract_button)
        self.edit_channel = QComboBox()
        extract_row.addWidget(self.edit_channel, 1)
        extraction_layout.addLayout(extract_row)

        edit_row = QHBoxLayout()
        delete_button = self._action_button(
            "删误点",
            "在源图框选当前通道的误识别区域，并用邻近曲线插值补齐。",
            76,
        )
        delete_button.clicked.connect(
            lambda: self.delete_region_requested.emit(self.edit_channel.currentText())
        )
        edit_row.addWidget(delete_button)
        undo_button = self._action_button("撤销", "撤销上一次曲线编辑。", 64)
        undo_button.clicked.connect(lambda: self.extraction_undo_requested.emit())
        edit_row.addWidget(undo_button)
        redo_button = self._action_button("重做", "重做上一次撤销的曲线编辑。", 64)
        redo_button.clicked.connect(lambda: self.extraction_redo_requested.emit())
        edit_row.addWidget(redo_button)
        edit_row.addStretch(1)
        extraction_layout.addLayout(edit_row)

        self.extraction_table = QTableWidget(0, 6)
        self.extraction_table.setHorizontalHeaderLabels(
            ["通道", "Missing", "Confidence", "提取诊断", "Zero Y", "状态"]
        )
        self.extraction_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.extraction_table.verticalHeader().setVisible(False)
        self.extraction_table.setMinimumHeight(150)
        extraction_layout.addWidget(self.extraction_table)
        root.addWidget(self.extraction_group)

        self.analysis_group = QGroupBox("5. Stage 4 开关过程分析")
        analysis_layout = QVBoxLayout(self.analysis_group)
        analysis_row = QHBoxLayout()
        analysis_row.addWidget(QLabel("器件"))
        self.device_type = QComboBox()
        self.device_type.addItems(["MOSFET", "IGBT"])
        analysis_row.addWidget(self.device_type)
        analysis_row.addWidget(QLabel("事件"))
        self.event_type = QComboBox()
        self.event_type.addItems(["Turn-on", "Turn-off", "Reverse recovery"])
        analysis_row.addWidget(self.event_type)
        analysis_row.addWidget(QLabel("标准"))
        self.analysis_preset = QComboBox()
        self.analysis_preset.addItem("IEC / Keysight")
        self.analysis_preset.setEnabled(False)
        analysis_row.addWidget(self.analysis_preset, 1)
        analysis_layout.addLayout(analysis_row)

        mapping_row = QHBoxLayout()
        mapping_row.addWidget(QLabel("电压通道"))
        self.voltage_channel = QComboBox()
        self.voltage_channel.setMinimumWidth(90)
        mapping_row.addWidget(self.voltage_channel, 1)
        mapping_row.addWidget(QLabel("电流通道"))
        self.current_channel = QComboBox()
        self.current_channel.setMinimumWidth(90)
        mapping_row.addWidget(self.current_channel, 1)
        mapping_row.addWidget(QLabel("Gate/Vgs"))
        self.gate_channel = QComboBox()
        self.gate_channel.setMinimumWidth(90)
        mapping_row.addWidget(self.gate_channel, 1)
        analysis_layout.addLayout(mapping_row)

        rule_row = QHBoxLayout()
        rule_row.addWidget(QLabel("IEC 百分比"))
        self.threshold_fraction = self._number_spinbox(0.01, 0.49, 2)
        self.threshold_fraction.setValue(0.10)
        self.threshold_fraction.setSuffix("  (10%)")
        self.threshold_fraction.valueChanged.connect(
            lambda value: self.threshold_fraction.setSuffix(f"  ({value:.0%})")
        )
        rule_row.addWidget(self.threshold_fraction)
        rule_row.addStretch(1)
        auto_marker_button = QPushButton("自动检测 Marker")
        auto_marker_button = self._action_button("自动 Marker", "按当前事件和百分比自动检测 Start/End Marker。", 96)
        auto_marker_button.clicked.connect(lambda: self.auto_markers_requested.emit())
        rule_row.addWidget(auto_marker_button)
        recalculate_button = QPushButton("重新计算")
        recalculate_button = self._action_button("重新计算", "用当前 Marker/Threshold 重新计算 Eoff、di/dt、dv/dt 等指标。", 88)
        recalculate_button.clicked.connect(lambda: self.recalculate_requested.emit())
        rule_row.addWidget(recalculate_button)
        analysis_layout.addLayout(rule_row)

        analysis_layout.addWidget(QLabel("自定义平均：Id/Ic 67–100%；Vds/Vce 50–80%（沿用 ZIP2 SET）"))
        self.rule_help = QLabel(
            "结果同时保留 IEC 与 Tek WBG SET 两套规则；同名 ZIP 存在时，两套规则都使用原始 WFM。"
            "SET 的信号和阈值严格读取文件（tf 可能是 Id，也可能是 Vds）。"
            "没有同名 ZIP 时，第二组按固定 Tek 百分比规则由截图/CSV 估算，并明确标记为参考值。"
            "IGBT 对应替换为 Ic/Vce/Vge。di/dt、dv/dt 报告 10–90% 区间内的鲁棒高分位导数。"
            "同时报告 ZIP2 自定义 threshold 两端之间的平均斜率。"
            "反向恢复采用 Keysight 实用 JESD 规则：I=0→峰后 Irr25%。"
        )
        self.rule_help.setWordWrap(True)
        self.rule_help.setStyleSheet("color:#555;")
        analysis_layout.addWidget(self.rule_help)

        marker_help = QLabel(
            "紫色线：积分 Start/End，可水平拖动；红色短线：对应通道的百分比阈值，可上下拖动。"
            "双击 Marker 时间可输入 6.5 µs、20 ns 或 2.5e-7 s。"
        )
        marker_help.setWordWrap(True)
        marker_help.setStyleSheet("color:#555;")
        analysis_layout.addWidget(marker_help)

        self.marker_table = QTableWidget(2, 3)
        self.marker_table.setHorizontalHeaderLabels(["Marker", "判定规则", "时间（可编辑）"])
        self.marker_table.setItem(0, 0, QTableWidgetItem("Start"))
        self.marker_table.setItem(1, 0, QTableWidgetItem("End"))
        for row in range(2):
            self.marker_table.setItem(row, 1, QTableWidgetItem("—"))
            self.marker_table.setItem(row, 2, QTableWidgetItem(""))
            for column in (0, 1):
                item = self.marker_table.item(row, column)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.marker_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.marker_table.itemChanged.connect(self._marker_item_changed)
        self.marker_table.verticalHeader().setVisible(False)
        self.marker_table.horizontalHeader().setStretchLastSection(True)
        self.marker_table.setMaximumHeight(120)
        analysis_layout.addWidget(self.marker_table)
        self.analysis_results = QLabel("请先提取曲线，然后选择 Voltage/Current/Gate 通道并自动检测 Marker。")
        self.analysis_results.setWordWrap(True)
        self.analysis_results.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.analysis_results.setStyleSheet("padding:5px; background:#f7f7f7; border:1px solid #ddd;")
        analysis_layout.addWidget(self.analysis_results)
        root.addWidget(self.analysis_group)

    @staticmethod
    def _number_spinbox(minimum: float, maximum: float, decimals: int) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setDecimals(decimals)
        widget.setRange(minimum, maximum)
        widget.setKeyboardTracking(False)
        return widget

    @staticmethod
    def _action_button(text: str, tooltip: str, minimum_width: int = 72) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tooltip)
        button.setStatusTip(tooltip)
        button.setMinimumWidth(minimum_width)
        button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        return button

    @staticmethod
    def _centered(widget: QWidget) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignCenter)
        return container

    def _cell_widget(self, row: int, column: int, widget_type):  # noqa: ANN001
        widget = self.table.cellWidget(row, column)
        if isinstance(widget, widget_type):
            return widget
        return widget.findChild(widget_type)

    def _choose_channel_color(self, row: int) -> None:
        channel = CHANNELS[row]
        color = QColorDialog.getColor(QColor(self._channel_colors[channel]), self, f"选择 {channel} 波形颜色")
        if color.isValid():
            self._channel_colors[channel] = color.name()
            self._refresh_color_button(row)

    def _refresh_color_button(self, row: int) -> None:
        channel = CHANNELS[row]
        button = self.table.cellWidget(row, 11)
        if isinstance(button, QPushButton):
            color = self._channel_colors[channel]
            button.setStyleSheet(f"background:{color}; border:1px solid #555; min-height:20px;")
            button.setText(color)

    def channel_color(self, channel: str) -> str:
        return self._channel_colors.get(channel, "#ffffff")

    def set_image_name(self, name: str) -> None:
        self.image_label.setText(name)

    def set_source_mode(self, mode: str) -> None:
        is_image = mode == "image"
        for widget in (
            self.auto_roi_button,
            self.ocr_region_selector,
            self.ocr_roi_button,
            self.waveform_roi_button,
            self.roi_label,
        ):
            widget.setVisible(is_image)
        self.ocr_group.setVisible(is_image)
        self.calibration_group.setVisible(is_image)
        self.extraction_group.setVisible(is_image)
        self.analysis_group.setVisible(mode in {"image", "csv"})
        self.csv_group.setVisible(mode == "csv")

    def populate_csv_data(self, data: CsvWaveformData) -> None:
        interval = data.sample_interval
        interval_text = f"{interval:.6g} {data.x_unit}" if interval is not None else "未知"
        duration_unit = f" {data.x_unit}" if data.x_unit else ""
        self.csv_summary.setText(
            f"文件：{data.path.name}；X 轴：{data.x_name} ({data.x_unit or '无单位'})；"
            f"采样点：{data.sample_count}；通道：{len(data.channels)}；"
            f"跨度：{data.duration:.6g}{duration_unit}；典型采样间隔：{interval_text}"
        )
        self.csv_table.setRowCount(len(data.channels))
        for row, channel in enumerate(data.channels):
            stats = channel.statistics()
            values = [
                channel.name,
                channel.unit or "—",
                str(int(channel.values.size)),
                f"{stats['min']:.8g}",
                f"{stats['max']:.8g}",
                f"{stats['peak_to_peak']:.8g}",
                f"{stats['mean']:.8g}",
                f"{stats['rms']:.8g}",
            ]
            for column, value in enumerate(values):
                self.csv_table.setItem(row, column, QTableWidgetItem(value))
        self.csv_table.resizeColumnsToContents()
        channels = [channel.name for channel in data.channels]
        for combo in (self.voltage_channel, self.current_channel):
            combo.clear()
            combo.addItems(channels)
        self.gate_channel.clear()
        self.gate_channel.addItem("—")
        self.gate_channel.addItems(channels)
        if len(channels) >= 2:
            self.current_channel.setCurrentIndex(1)
        if len(channels) >= 3:
            self.gate_channel.setCurrentText(channels[2])

    def set_extraction_channels(self, settings: list[ConfirmedChannelSetting]) -> None:
        channels = [setting.channel for setting in settings]
        for combo in (self.zero_channel, self.edit_channel):
            current = combo.currentText()
            combo.clear()
            combo.addItems(channels)
            if current in channels:
                combo.setCurrentText(current)
        self.zero_status.setText("请选择通道并点击其零值所在的水平位置。" if channels else "尚未选择通道")

    def show_grid_detection(
        self,
        x_spacing: float,
        y_spacing: float,
        confidence: float,
        *,
        x_confidence: float | None = None,
        y_confidence: float | None = None,
        source: str = "自动",
    ) -> None:
        if y_spacing > 0:
            self.vertical_pixels_per_div.setValue(y_spacing)
        display_confidence = confidence if y_confidence is None else y_confidence
        uncertainty = max(0.2, y_spacing * (1.0 - display_confidence) * 0.08)
        detail = ""
        if x_confidence is not None and y_confidence is not None:
            detail = f"横向置信度 {x_confidence:.0%}，竖向置信度 {y_confidence:.0%}。"
        self.grid_status.setText(
            f"{source}网格：横向 {x_spacing:.2f} px/div，竖向 {y_spacing:.2f} px/div；"
            f"竖向估计误差 ±{uncertainty:.2f} px，采用置信度 {display_confidence:.0%}。{detail}"
            "低于 60% 时建议用“两点校准竖向div”兜底。"
        )
        self.grid_status.setStyleSheet("color:#166534;" if display_confidence >= 0.6 else "color:#b45309;")

    def clear_grid_detection(self) -> None:
        self.vertical_pixels_per_div.setValue(0.0)
        self.grid_status.setText("网格校准已撤销；可重新自动识别，或手动输入/两点校准竖向 px/div。")
        self.grid_status.setStyleSheet("color:#b45309;")

    def show_zero_level(
        self,
        channel: str,
        y_pixel: int,
        *,
        clicked_y: int | None = None,
        confidence: float = 0.0,
    ) -> None:
        if clicked_y is not None and confidence > 0:
            self.zero_status.setText(
                f"{channel} zero：点击 y {clicked_y} → 同色轨迹 y {y_pixel} px（吸附 {confidence:.0%}）"
            )
        else:
            self.zero_status.setText(f"{channel} zero = 图片 y {y_pixel} px")

    def show_extraction_results(self, curves) -> None:  # noqa: ANN001
        self.extraction_table.setRowCount(len(curves))
        for row, curve in enumerate(curves):
            status = "良好" if curve.confidence >= 0.85 else ("需检查" if curve.confidence >= 0.55 else "不足")
            zero_confirmed = getattr(curve, "zero_score", 1.0) >= 1.0
            values = [
                curve.channel,
                f"{curve.missing_count} ({curve.missing_percent:.1f}%)",
                f"{curve.confidence:.1%}",
                (
                    f"观测 {curve.observed_coverage:.0%} / 安全插值 {curve.interpolation_score:.0%} / "
                    f"伪影列 {curve.rejected_columns} / "
                    f"零线取色 {'是' if curve.color_adapted else '否'}"
                ),
                f"{curve.zero_y_pixel:.1f} px ({'已设' if zero_confirmed else '猜测'})",
                status,
            ]
            for column, value in enumerate(values):
                self.extraction_table.setItem(row, column, QTableWidgetItem(value))
        self.extraction_table.resizeColumnsToContents()
        channels = [curve.channel for curve in curves]
        for combo in (self.voltage_channel, self.current_channel):
            current = combo.currentText()
            combo.clear()
            combo.addItems(channels)
            if current in channels:
                combo.setCurrentText(current)
        gate = self.gate_channel.currentText()
        self.gate_channel.clear()
        self.gate_channel.addItem("—")
        self.gate_channel.addItems(channels)
        if gate in channels:
            self.gate_channel.setCurrentText(gate)
        elif len(channels) >= 3:
            self.gate_channel.setCurrentText(channels[2])
        if len(channels) >= 2:
            self.current_channel.setCurrentIndex(1)

    def show_markers(
        self,
        start: float,
        end: float,
        unit: str,
        start_rule: str = "",
        end_rule: str = "",
    ) -> None:
        self._updating_markers = True
        try:
            self.marker_table.item(0, 1).setText(start_rule or "—")
            self.marker_table.item(1, 1).setText(end_rule or "—")
            self.marker_table.item(0, 2).setText(self._format_marker_time(start, unit))
            self.marker_table.item(1, 2).setText(self._format_marker_time(end, unit))
            self.marker_table.resizeColumnsToContents()
        finally:
            self._updating_markers = False

    def _marker_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_markers or item.column() != 2:
            return
        try:
            start = self._parse_time_text(self.marker_table.item(0, 2).text())
            end = self._parse_time_text(self.marker_table.item(1, 2).text())
        except ValueError:
            self.analysis_results.setText("Marker 时间格式无效，例如 6.5 µs、20 ns 或 2.5e-7 s。")
            return
        if end <= start:
            self.analysis_results.setText("End 必须晚于 Start。")
            return
        self.marker_times_edited.emit({"Start": start, "End": end})

    def show_analysis_metrics(self, metrics, zip_metrics=None, zip_status: str = "") -> None:  # noqa: ANN001
        def window_text(window: tuple[float, float]) -> str:
            start, end = sorted(window)
            return f"{start * 100:.0f}-{end * 100:.0f}%"

        turn_on = self.event_type.currentText() == "Turn-on"
        def result_block(item) -> str:  # noqa: ANN001
            delay_text = "N/A" if item.delay_seconds is None else self._format_seconds(item.delay_seconds)
            transition_text = (
                "N/A" if item.transition_seconds is None else self._format_seconds(item.transition_seconds)
            )
            peak = item.current_peak if turn_on else item.voltage_peak
            peak_text = "N/A" if peak is None else f"{peak:.4g}"
            energy_name, peak_name = ("Eon", "Ipeak") if turn_on else ("Eoff", "Vpeak")
            peak_unit = "A" if turn_on else "V"
            timing_rule = getattr(item, "timing_rule", "") or (
                "IEC: td(on) Vgs10→Vds90；tr Vds90→Vds10"
                if turn_on
                else "IEC: td(off) Vgs90→Id90；tf Id90→Id10"
            )
            return (
                f"{getattr(item, 'profile', '') or '当前 Marker'}\n"
                f"{energy_name} {item.energy_joule * 1e6:.6g} µJ | "
                f"{peak_name} {peak_text} {peak_unit}\n"
                f"能量边界: {getattr(item, 'energy_rule', '') or 'Start→End'}\n"
                f"时间边界: {timing_rule} = {delay_text} | {transition_text}"
            )

        timing_note = (
            "\n提示：时间值为 N/A 时，请检查 Gate/Vgs 通道选择；没有可读的同名 ZIP WFM 时，"
            "还需确认截图中的对应 SET 阈值 crossing 位于当前窗口。"
            if metrics.delay_seconds is None or metrics.transition_seconds is None
            else ""
        )
        slew_metrics = zip_metrics or metrics
        source = getattr(slew_metrics, "slew_window_source", "自定义")
        current_window = window_text(getattr(slew_metrics, "custom_current_window", (0.67, 1.0)))
        voltage_window = window_text(getattr(slew_metrics, "custom_voltage_window", (0.50, 0.80)))
        di_dt = (
            f"10-90 max: di/dt {metrics.di_dt_a_per_s / 1e9:.4g} kA/µs | "
            f"dV/dt 10-90 max {metrics.dv_dt_v_per_s / 1e9:.4g} kV/µs"
        )
        custom = (
            f"{source}: di/dt {current_window} avg {slew_metrics.custom_di_dt_a_per_s / 1e9:.4g} kA/µs | "
            f"dV/dt {voltage_window} avg {slew_metrics.custom_dv_dt_v_per_s / 1e9:.4g} kV/µs"
        )
        zip_block = result_block(zip_metrics) if zip_metrics is not None else f"ZIP WFM + Tek WBG SET\nN/A：{zip_status}"
        self.analysis_results.setText(
            f"{result_block(metrics)}\n\n"
            f"{zip_block}\n\n"
            f"{di_dt}\n"
            f"{custom}"
            f"{timing_note}"
        )

    def show_reverse_recovery_metrics(self, metrics, voltage_curve=None, current_curve=None) -> None:  # noqa: ANN001
        self.analysis_results.setText(
            f"Err {metrics.energy_joule * 1e6:.6g} µJ | Irr {metrics.peak_current_ampere:.4g} A | "
            f"Qrr {metrics.charge_coulomb * 1e9:.4g} nC\n"
            f"Keysight/JESD: trr {self._format_seconds(metrics.recovery_seconds)} (I=0→峰后 Irr25%) | "
            f"dir/dt {metrics.di_dt_a_per_s / 1e9:.4g} kA/µs"
        )

    def reset_parameters(self) -> None:
        self._updating_ui = True
        try:
            self.time_value.setValue(0.0)
            self.time_unit.setCurrentText("ns")
            self.time_confirmed.setChecked(False)
            self._time_from_ocr = False
            self.ocr_status.setText("OCR 结果仅作为候选值，点击“应用”前请确认。")
            self.ocr_status.setStyleSheet("")
            self.validation_label.setText("")
            self.time_point_1.setValue(0.0)
            self.time_point_2.setValue(0.0)
            self.time_points_unit.setCurrentText("µs")
            self.clear_time_calibration_status()
            self._roi_labels = {
                "ocr_1": "未选择",
                "ocr_2": "未选择",
                "ocr_3": "未选择",
                "waveform": "未选择",
            }
            self.roi_label.setText("OCR 1/2/3：未选择；Waveform：未选择")
            for row, channel in enumerate(CHANNELS):
                scale_unit = self._cell_widget(row, 2, QComboBox)
                offset_unit = self._cell_widget(row, 4, QComboBox)
                default_unit = "W" if channel.startswith("MATH") else "V"
                self._cell_widget(row, 1, QDoubleSpinBox).setValue(0.0)
                scale_unit.setCurrentText(default_unit)
                self._cell_widget(row, 3, QDoubleSpinBox).setValue(0.0)
                offset_unit.setCurrentText(default_unit)
                self._cell_widget(row, 5, QDoubleSpinBox).setValue(1.0)
                self._cell_widget(row, 7, QCheckBox).setChecked(False)
                self._cell_widget(row, 8, QCheckBox).setChecked(False)
                self._cell_widget(row, 9, QCheckBox).setChecked(False)
                source = self.table.item(row, 6)
                source.setText("未识别，请手动填写")
                source.setForeground(QColor("#b45309"))
                self._refresh_effective_scale(row)
        finally:
            self._updating_ui = False

    def set_roi(self, kind: str, roi: tuple[int, int, int, int]) -> None:
        labels = getattr(
            self,
            "_roi_labels",
            {"ocr_1": "未选择", "ocr_2": "未选择", "ocr_3": "未选择", "waveform": "未选择"},
        )
        if kind not in labels:
            return
        labels[kind] = f"{roi[0]},{roi[1]} {roi[2]}×{roi[3]}"
        self._roi_labels = labels
        self.roi_label.setText(
            f"OCR1：{labels['ocr_1']}；OCR2：{labels['ocr_2']}；"
            f"OCR3：{labels['ocr_3']}；Waveform：{labels['waveform']}"
        )

    def populate_ocr_result(self, result: OcrParseResult) -> None:
        self._updating_ui = True
        try:
            if result.time_per_div_value is not None:
                self.time_value.setValue(result.time_per_div_value)
                self.time_unit.setCurrentText(result.time_per_div_unit)
                self.time_confirmed.setChecked(False)
                self._time_from_ocr = True
            elif self._time_from_ocr and not self.time_confirmed.isChecked():
                self.time_value.setValue(0.0)
                self._time_from_ocr = False

            # 重跑 OCR 时只替换旧 OCR 候选；人工输入的行保留，避免误删用户修正。
            for row in range(len(CHANNELS)):
                if self.table.item(row, 6).text().startswith("OCR 候选"):
                    self._reset_channel_row(row)

            for channel in result.sorted_channels():
                if channel.channel not in CHANNELS:
                    continue
                row = CHANNELS.index(channel.channel)
                source_item = self.table.item(row, 6)
                if source_item.text() == "手动输入" and (
                    self._cell_widget(row, 7, QCheckBox).isChecked()
                    or self._cell_widget(row, 8, QCheckBox).isChecked()
                ):
                    continue
                scale = self._cell_widget(row, 1, QDoubleSpinBox)
                scale_unit = self._cell_widget(row, 2, QComboBox)
                offset = self._cell_widget(row, 3, QDoubleSpinBox)
                offset_unit = self._cell_widget(row, 4, QComboBox)
                ratio = self._cell_widget(row, 5, QDoubleSpinBox)
                if channel.scale_value is not None:
                    scale.setValue(channel.scale_value)
                    scale_unit.setCurrentText(channel.scale_unit)
                if channel.offset_value is not None:
                    offset.setValue(channel.offset_value)
                    offset_unit.setCurrentText(channel.offset_unit or channel.scale_unit)
                if channel.probe_ratio is not None:
                    ratio.setValue(channel.probe_ratio)
                self._cell_widget(row, 7, QCheckBox).setChecked(False)
                self._cell_widget(row, 8, QCheckBox).setChecked(False)
                self._cell_widget(row, 9, QCheckBox).setChecked(False)
                confidence = max(channel.confidence, channel.probe_ratio_confidence)
                source_item.setText(f"OCR 候选 ({confidence:.0%})")
                source_item.setForeground(QColor("#166534"))
                self._refresh_effective_scale(row)
        finally:
            self._updating_ui = False

        ratio_count = sum(c.probe_ratio is not None for c in result.channels.values())
        self.ocr_status.setText(
            f"识别到 {len(result.raw_lines)} 行文字、{len(result.channels)} 个通道、{ratio_count} 个明确 probe ratio。"
        )
        self.ocr_status.setStyleSheet("")
        self._update_validation()

    def set_ocr_error(self, message: str) -> None:
        self.ocr_status.setText(message)
        self.ocr_status.setStyleSheet("color:#b91c1c;")

    def _request_adjacent_calibration(self) -> None:
        if self.time_value.value() <= 0 or not self.time_confirmed.isChecked():
            self.set_time_calibration_error("请先填写并确认上方 Time/div。")
            return
        self.time_calibration_requested.emit(
            "adjacent_div",
            {"value": self.time_value.value(), "unit": self.time_unit.currentText()},
        )

    def _request_two_point_calibration(self) -> None:
        time1 = self.time_point_1.value()
        time2 = self.time_point_2.value()
        if time1 == time2:
            self.set_time_calibration_error("两个已知时间不能相同。")
            return
        self.time_calibration_requested.emit(
            "two_point",
            {"time1": time1, "time2": time2, "unit": self.time_points_unit.currentText()},
        )

    def show_time_calibration(
        self,
        calibration: TimeCalibration,
        waveform_roi: tuple[int, int, int, int],
        warning: str = "",
    ) -> None:
        source = "相邻 div 手动校准" if calibration.source == "adjacent_div" else "两点时间手动校准"
        roi_left, _roi_top, roi_width, _roi_height = waveform_roi
        start = calibration.time_at_pixel(roi_left)
        end = calibration.time_at_pixel(roi_left + max(roi_width - 1, 0))
        scale_text = self._format_seconds(calibration.seconds_per_pixel)
        range_text = f"{self._format_seconds(start)} ～ {self._format_seconds(end)}"
        detail = f"{source}；{scale_text}/px；ROI 时间范围 {range_text}"
        if self.time_value.value() > 0:
            from core.calibration import time_to_seconds

            time_per_div = time_to_seconds(self.time_value.value(), self.time_unit.currentText())
            detail += f"；约 {calibration.pixels_per_div(time_per_div):.2f} px/div"
        if warning:
            detail += f"；警告：{warning}"
        self.time_calibration_status.setText(detail)
        self.time_calibration_status.setStyleSheet("color:#b45309;" if warning else "color:#166534;")

    def set_time_calibration_error(self, message: str) -> None:
        self.time_calibration_status.setText(message)
        self.time_calibration_status.setStyleSheet("color:#b91c1c;")

    def clear_time_calibration_status(self) -> None:
        self.time_calibration_status.setText("尚未校准时间轴。")
        self.time_calibration_status.setStyleSheet("")

    @staticmethod
    def _format_seconds(value: float) -> str:
        if value == 0:
            return "0 s"
        absolute = abs(value)
        for factor, unit in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns"), (1e-12, "ps")):
            if absolute >= factor or factor == 1e-12:
                return f"{value / factor:.6g} {unit}"
        return "0 s"

    @classmethod
    def _format_marker_time(cls, value: float, unit: str) -> str:
        return cls._format_seconds(value) if unit in {"", "s"} else f"{value:.6g} {unit}".strip()

    @staticmethod
    def _parse_time_text(text: str) -> float:
        match = re.fullmatch(
            r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Zµμ]*)\s*",
            text,
        )
        if match is None:
            raise ValueError(text)
        value = float(match.group(1))
        unit = (match.group(2) or "s").replace("μ", "µ")
        factors = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "ps": 1e-12}
        if unit not in factors:
            raise ValueError(text)
        return value * factors[unit]

    def _on_time_value_edited(self, _value) -> None:  # noqa: ANN001
        if self._updating_ui:
            return
        self._time_from_ocr = False
        if self.time_confirmed.isChecked():
            self.time_confirmed.setChecked(False)
        else:
            self.time_per_div_changed.emit()

    def _mark_manual_input(self, row: int) -> None:
        source = self.table.item(row, 6)
        source.setText("手动输入")
        source.setForeground(QColor("#1d4ed8"))

    def _on_parameter_edited(self, row: int) -> None:
        self._refresh_effective_scale(row)
        if self._updating_ui:
            return
        self._mark_manual_input(row)
        self._cell_widget(row, 7, QCheckBox).setChecked(False)
        self._update_validation()

    def _on_ratio_edited(self, row: int) -> None:
        self._refresh_effective_scale(row)
        if self._updating_ui:
            return
        self._mark_manual_input(row)
        self._cell_widget(row, 8, QCheckBox).setChecked(False)
        self._update_validation()

    def _on_correction_toggled(self, row: int) -> None:
        self._refresh_effective_scale(row)
        if not self._updating_ui:
            self._update_validation()

    def _update_validation(self) -> None:
        pending_ratios = []
        for row, channel in enumerate(CHANNELS):
            parameter_confirmed = self._cell_widget(row, 7, QCheckBox).isChecked()
            ratio_confirmed = self._cell_widget(row, 8, QCheckBox).isChecked()
            correction = self._cell_widget(row, 9, QCheckBox).isChecked()
            if parameter_confirmed and correction and not ratio_confirmed:
                pending_ratios.append(channel)
        messages = []
        if pending_ratios:
            messages.append(f"{', '.join(pending_ratios)}：请确认 Probe ratio")
        self.validation_label.setText("；".join(messages))

    def _refresh_effective_scale(self, row: int) -> None:
        scale = self._cell_widget(row, 1, QDoubleSpinBox).value()
        unit = self._cell_widget(row, 2, QComboBox).currentText()
        ratio = self._cell_widget(row, 5, QDoubleSpinBox).value()
        correction = self._cell_widget(row, 9, QCheckBox).isChecked()
        effective = scale * ratio if correction else scale
        self.table.item(row, 10).setText("—" if scale <= 0 else f"{effective:g} {unit}/div")

    def _reset_channel_row(self, row: int) -> None:
        channel = CHANNELS[row]
        default_unit = "W" if channel.startswith("MATH") else "V"
        self._cell_widget(row, 1, QDoubleSpinBox).setValue(0.0)
        self._cell_widget(row, 2, QComboBox).setCurrentText(default_unit)
        self._cell_widget(row, 3, QDoubleSpinBox).setValue(0.0)
        self._cell_widget(row, 4, QComboBox).setCurrentText(default_unit)
        self._cell_widget(row, 5, QDoubleSpinBox).setValue(1.0)
        self._cell_widget(row, 7, QCheckBox).setChecked(False)
        self._cell_widget(row, 8, QCheckBox).setChecked(False)
        self._cell_widget(row, 9, QCheckBox).setChecked(False)
        source = self.table.item(row, 6)
        source.setText("未识别，请手动填写")
        source.setForeground(QColor("#b45309"))
        self._refresh_effective_scale(row)

    def _apply(self) -> None:
        settings: list[ConfirmedChannelSetting] = []
        errors: list[str] = []
        for row, channel in enumerate(CHANNELS):
            scale = self._cell_widget(row, 1, QDoubleSpinBox).value()
            ratio = self._cell_widget(row, 5, QDoubleSpinBox).value()
            parameter_confirmed = self._cell_widget(row, 7, QCheckBox).isChecked()
            ratio_confirmed = self._cell_widget(row, 8, QCheckBox).isChecked()
            correction = self._cell_widget(row, 9, QCheckBox).isChecked()
            if not parameter_confirmed:
                continue
            if scale <= 0:
                errors.append(f"{channel} 已选择，但 Scale/div 必须大于 0")
                continue
            if correction and not ratio_confirmed:
                errors.append(f"{channel} 已启用 ratio 修正，但 Probe ratio 尚未确认")
                continue
            settings.append(
                ConfirmedChannelSetting.create(
                    channel=channel,
                    scale_per_div=scale,
                    scale_unit=self._cell_widget(row, 2, QComboBox).currentText(),
                    offset=self._cell_widget(row, 3, QDoubleSpinBox).value(),
                    offset_unit=self._cell_widget(row, 4, QComboBox).currentText(),
                    probe_ratio=ratio,
                    probe_ratio_confirmed=ratio_confirmed,
                    apply_probe_ratio_correction=correction,
                    color_hex=self._channel_colors[channel],
                )
            )
        if errors:
            self.validation_label.setText("；".join(errors))
            return
        if not settings:
            self.validation_label.setText("请至少勾选一个通道的“参数确认”；未勾选通道会被忽略。")
            return
        self.validation_label.setText("")
        self.settings_applied.emit(settings)
