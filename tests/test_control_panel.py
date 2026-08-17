from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox

from app.control_panel import ControlPanel
from core.csv_waveform import ChannelSeries, CsvWaveformData
from core.ocr_parser import parse_ocr_lines


class ControlPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.panel = ControlPanel()

    def tearDown(self) -> None:
        self.panel.close()

    def test_only_confirmed_channels_are_applied(self) -> None:
        emitted = []
        self.panel.settings_applied.connect(lambda settings: emitted.append(settings))
        self.panel._cell_widget(0, 1, QDoubleSpinBox).setValue(5.0)

        self.panel._apply()
        self.assertEqual(emitted, [])
        self.assertIn("至少勾选一个通道", self.panel.validation_label.text())

        self.panel._cell_widget(0, 7, QCheckBox).setChecked(True)
        self.panel._cell_widget(1, 1, QDoubleSpinBox).setValue(10.0)
        self.panel._apply()
        self.assertEqual(len(emitted), 1)
        self.assertEqual(len(emitted[0]), 1)
        self.assertEqual(emitted[0][0].scale_per_div, 5.0)

    def test_probe_ratio_has_independent_confirmation(self) -> None:
        emitted = []
        self.panel.settings_applied.connect(lambda settings: emitted.append(settings))
        self.panel._cell_widget(0, 1, QDoubleSpinBox).setValue(5.0)
        self.panel._cell_widget(0, 7, QCheckBox).setChecked(True)
        self.panel._cell_widget(0, 5, QDoubleSpinBox).setValue(100.0)
        self.panel._cell_widget(0, 9, QCheckBox).setChecked(True)

        self.panel._apply()
        self.assertEqual(emitted, [])
        self.assertIn("Probe ratio 尚未确认", self.panel.validation_label.text())

        self.panel._cell_widget(0, 8, QCheckBox).setChecked(True)
        self.panel._apply()
        self.assertEqual(emitted[0][0].scale_per_div, 500.0)
        self.assertTrue(emitted[0][0].probe_ratio_confirmed)

    def test_editing_values_revokes_only_relevant_confirmation(self) -> None:
        parameter_confirmed = self.panel._cell_widget(0, 7, QCheckBox)
        ratio_confirmed = self.panel._cell_widget(0, 8, QCheckBox)
        parameter_confirmed.setChecked(True)
        ratio_confirmed.setChecked(True)

        self.panel._cell_widget(0, 1, QDoubleSpinBox).setValue(2.0)
        self.assertFalse(parameter_confirmed.isChecked())
        self.assertTrue(ratio_confirmed.isChecked())

        parameter_confirmed.setChecked(True)
        self.panel._cell_widget(0, 5, QDoubleSpinBox).setValue(10.0)
        self.assertTrue(parameter_confirmed.isChecked())
        self.assertFalse(ratio_confirmed.isChecked())

    def test_reset_clears_units_and_confirmation_state(self) -> None:
        self.panel._cell_widget(0, 2, QComboBox).setCurrentText("A")
        self.panel._cell_widget(0, 4, QComboBox).setCurrentText("mA")
        self.panel._cell_widget(0, 7, QCheckBox).setChecked(True)
        self.panel._cell_widget(0, 8, QCheckBox).setChecked(True)
        self.panel._cell_widget(0, 9, QCheckBox).setChecked(True)

        self.panel.reset_parameters()

        self.assertEqual(self.panel._cell_widget(0, 2, QComboBox).currentText(), "V")
        self.assertEqual(self.panel._cell_widget(0, 4, QComboBox).currentText(), "V")
        self.assertEqual(self.panel._cell_widget(8, 2, QComboBox).currentText(), "W")
        self.assertFalse(self.panel._cell_widget(0, 7, QCheckBox).isChecked())
        self.assertFalse(self.panel._cell_widget(0, 8, QCheckBox).isChecked())
        self.assertFalse(self.panel._cell_widget(0, 9, QCheckBox).isChecked())
        self.assertEqual(self.panel.time_unit.currentText(), "ns")

    def test_rerun_ocr_removes_stale_candidates_and_clears_error_style(self) -> None:
        self.panel.set_ocr_error("failed")
        self.panel.populate_ocr_result(parse_ocr_lines([("CH1 5 V/div", 0.95)]))
        self.assertEqual(self.panel._cell_widget(0, 1, QDoubleSpinBox).value(), 5.0)
        self.assertTrue(self.panel.table.item(0, 6).text().startswith("OCR 候选"))
        self.assertEqual(self.panel.ocr_status.styleSheet(), "")

        self.panel.populate_ocr_result(parse_ocr_lines([]))
        self.assertEqual(self.panel._cell_widget(0, 1, QDoubleSpinBox).value(), 0.0)
        self.assertEqual(self.panel.table.item(0, 6).text(), "未识别，请手动填写")

    def test_confirmed_manual_value_survives_ocr_rerun(self) -> None:
        self.panel._cell_widget(0, 1, QDoubleSpinBox).setValue(7.0)
        self.panel._cell_widget(0, 7, QCheckBox).setChecked(True)

        self.panel.populate_ocr_result(parse_ocr_lines([("CH1 5 V/div", 0.95)]))

        self.assertEqual(self.panel._cell_widget(0, 1, QDoubleSpinBox).value(), 7.0)
        self.assertEqual(self.panel.table.item(0, 6).text(), "手动输入")

    def test_editing_time_per_div_revokes_confirmation(self) -> None:
        self.panel.time_value.setValue(40.0)
        self.panel.time_confirmed.setChecked(True)

        self.panel.time_value.setValue(50.0)

        self.assertFalse(self.panel.time_confirmed.isChecked())

    def test_marker_times_can_be_edited_directly(self) -> None:
        emitted = []
        self.panel.marker_times_edited.connect(emitted.append)
        self.panel.show_markers(1e-7, 2e-7, "s", "Id 10%", "Vds 10%")
        self.assertEqual(self.panel.marker_table.item(0, 2).text(), "100 ns")

        self.panel.marker_table.item(1, 2).setText("2.5e-7 s")

        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(emitted[0]["Start"], 1e-7)
        self.assertAlmostEqual(emitted[0]["End"], 2.5e-7)

    def test_marker_times_parse_human_units(self) -> None:
        emitted = []
        self.panel.marker_times_edited.connect(emitted.append)
        self.panel.show_markers(6.5e-6, 6.54e-6, "s", "Vds 10%", "Id 10%")

        self.panel.marker_table.item(1, 2).setText("6.55 µs")

        self.assertAlmostEqual(emitted[-1]["Start"], 6.5e-6)
        self.assertAlmostEqual(emitted[-1]["End"], 6.55e-6)

    def test_third_channel_defaults_to_gate(self) -> None:
        data = CsvWaveformData(
            path=Path("sample.csv"),
            x_name="Time",
            x_unit="s",
            x=np.array([0.0, 1.0]),
            channels=[
                ChannelSeries("CH1", "V", np.array([0.0, 1.0])),
                ChannelSeries("CH2", "A", np.array([0.0, 1.0])),
                ChannelSeries("CH3", "V", np.array([0.0, 1.0])),
            ],
            metadata={},
        )

        self.panel.populate_csv_data(data)

        self.assertEqual(self.panel.gate_channel.currentText(), "CH3")

    def test_third_extracted_curve_defaults_to_gate(self) -> None:
        curves = [
            SimpleNamespace(
                channel=channel,
                missing_count=0,
                missing_percent=0.0,
                confidence=1.0,
                observed_coverage=1.0,
                interpolation_score=1.0,
                rejected_columns=0,
                color_adapted=False,
                zero_y_pixel=100.0,
            )
            for channel in ("CH1", "CH2", "CH3")
        ]

        self.panel.show_extraction_results(curves)

        self.assertEqual(self.panel.gate_channel.currentText(), "CH3")

    def test_timing_na_mentions_gate_when_missing(self) -> None:
        metrics = SimpleNamespace(
            delay_seconds=None,
            transition_seconds=None,
            current_peak=None,
            voltage_peak=None,
            energy_joule=0.0,
            di_dt_a_per_s=0.0,
            dv_dt_v_per_s=0.0,
            custom_current_window=(0.1, 0.9),
            custom_voltage_window=(0.1, 0.9),
            custom_di_dt_a_per_s=0.0,
            custom_dv_dt_v_per_s=0.0,
            quality_score=1.0,
            timing_rule="",
        )

        self.panel.show_analysis_metrics(metrics)

        self.assertIn("Gate/Vgs", self.panel.analysis_results.text())

    def test_analysis_results_keep_iec_and_zip_blocks(self) -> None:
        values = dict(
            delay_seconds=10e-9,
            transition_seconds=20e-9,
            current_peak=12.0,
            voltage_peak=None,
            energy_joule=1e-6,
            di_dt_a_per_s=0.0,
            dv_dt_v_per_s=0.0,
            custom_current_window=(0.1, 0.9),
            custom_voltage_window=(0.1, 0.9),
            custom_di_dt_a_per_s=0.0,
            custom_dv_dt_v_per_s=0.0,
            slew_window_source="ZIP WFM",
            timing_rule="IEC timing",
            energy_rule="IEC energy",
            profile="IEC（ZIP 原始 WFM）",
        )
        iec = SimpleNamespace(**values)
        zip_result = SimpleNamespace(
            **{**values, "energy_joule": 2e-6, "profile": "ZIP WFM + Tek WBG SET"}
        )

        self.panel.show_analysis_metrics(iec, zip_result)

        text = self.panel.analysis_results.text()
        self.assertIn("IEC（ZIP 原始 WFM）", text)
        self.assertIn("ZIP WFM + Tek WBG SET", text)
        self.assertIn("Eon 1 µJ", text)
        self.assertIn("Eon 2 µJ", text)


if __name__ == "__main__":
    unittest.main()
