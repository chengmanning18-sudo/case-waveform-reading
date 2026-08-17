from __future__ import annotations

import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from core.roi_detection import detect_grid_spacing, detect_grid_spacing_details, detect_scope_regions
from core.scope_setup import load_wbg_measurements, load_wbg_slew_windows
from core.scope_wfm import calculate_wfm_ddt, calculate_wfm_iec, calculate_wfm_set, calculate_wfm_turnoff
from core.switching_analysis import (
    calculate_reverse_recovery_metrics,
    calculate_switching_metrics,
    detect_switching_markers,
    detect_turnoff_wbg_markers,
    detect_wbg_reference_markers,
)
from core.waveform_extractor import (
    ExtractedCurve,
    _reject_square_pulses,
    extract_colored_curve,
    remove_region_and_interpolate,
    snap_zero_level_to_color,
    update_curve_zero_level,
)
from models.channel_setting import ConfirmedChannelSetting


class WaveformPipelineTests(unittest.TestCase):
    def test_scope_setup_reads_nested_zip_slew_windows(self) -> None:
        inner = BytesIO()
        setup = (
            ":MEASUREMENT:MEAS9:TYPE WBGDDT;:MEASUREMENT:MEAS9:STYPE CURRENT;"
            ":MEASUREMENT:MEAS9:SLPCT 67.0000;:MEASUREMENT:MEAS9:STLPCT 100.0000;"
            ":MEASUREMENT:MEAS10:TYPE WBGDDT;:MEASUREMENT:MEAS10:STYPE VOLTAGE;"
            ":MEASUREMENT:MEAS10:SLPCT 50.0000;:MEASUREMENT:MEAS10:STLPCT 80.0000;"
        )
        with zipfile.ZipFile(inner, "w") as archive:
            archive.writestr("scope_lrn.set", setup)
        handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        handle.close()
        path = Path(handle.name)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("scope.set", inner.getvalue())
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        windows = load_wbg_slew_windows(path)

        self.assertEqual(windows["current"], (0.67, 1.0))
        self.assertEqual(windows["voltage"], (0.5, 0.8))

    def test_scope_setup_reads_wbg_eoff_timing_thresholds(self) -> None:
        inner = BytesIO()
        setup = (
            ":MEASUREMENT:MEAS4:TYPE WBGEOFF;:MEASUREMENT:MEAS4:LABEL Eoff;"
            ":MEASUREMENT:MEAS4:SOURCE1 CH1;:MEASUREMENT:MEAS4:SOURCE2 CH2;"
            ":MEASUREMENT:MEAS4:SOURCE3 CH3;:MEASUREMENT:MEAS4:PREGION FPULSE;"
            ":MEASUREMENT:MEAS4:SLTYPE VGS;:MEASUREMENT:MEAS4:STLTYPE ID;"
            ":MEASUREMENT:MEAS4:SLPCT 90.0000;:MEASUREMENT:MEAS4:STLPCT 2.0000;"
            ":MEASUREMENT:MEAS4:SLABS 16.2000;:MEASUREMENT:MEAS4:STLABS 2.3000;"
        )
        with zipfile.ZipFile(inner, "w") as archive:
            archive.writestr("scope_lrn.set", setup)
        handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        handle.close()
        path = Path(handle.name)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("scope.set", inner.getvalue())
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        eoff = load_wbg_measurements(path)["WBGEOFF"]

        self.assertEqual(eoff.sources, ("CH1", "CH2", "CH3"))
        self.assertEqual(eoff.start_percent, 0.9)
        self.assertEqual(eoff.end_percent, 0.02)
        self.assertEqual(eoff.start_absolute, 16.2)
        self.assertEqual(eoff.end_absolute, 2.3)
        self.assertEqual(eoff.start_signal, "VGS")
        self.assertEqual(eoff.end_signal, "ID")

    def test_wfm_ddt_uses_second_pulse_absolute_thresholds(self) -> None:
        sample_interval = 1e-9
        values = np.zeros(1000)
        values[100:111] = np.linspace(0, 20, 11)
        values[111:180] = 20
        values[800] = 0
        values[801] = 13.4
        values[802:860] = 20
        header = bytearray(838)
        struct_values = [
            (0, "<H", 0x0F0F),
            (2, "8s", b":WFM#003"),
            (15, "b", 2),
            (16, "<i", 838),
            (168, "<d", 0.1),
            (176, "<d", 0.0),
            (240, "<i", 0),
            (488, "<d", sample_interval),
        ]
        import struct

        for offset, fmt, value in struct_values:
            struct.pack_into(fmt, header, offset, value)
        raw = np.rint(values / 0.1).astype("<i2")
        setup = (
            ":HORIZONTAL:RECORDLENGTH 1000;"
            ":MEASUREMENT:MEAS9:TYPE WBGDDT;:MEASUREMENT:MEAS9:STYPE CURRENT;"
            ":MEASUREMENT:MEAS9:SOURCE1 CH2;:MEASUREMENT:MEAS9:PREGION SPULSE;"
            ":MEASUREMENT:MEAS9:EDGE1 RISE;:MEASUREMENT:MEAS9:SLPCT 67.0000;"
            ":MEASUREMENT:MEAS9:STLPCT 100.0000;:MEASUREMENT:MEAS9:SLABS 13.4000;"
            ":MEASUREMENT:MEAS9:STLABS 20.0000;"
        )
        inner = BytesIO()
        with zipfile.ZipFile(inner, "w") as archive:
            archive.writestr("scope_lrn.set", setup)
        handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        handle.close()
        path = Path(handle.name)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("scope.set", inner.getvalue())
            archive.writestr("ch2.wfm", bytes(header) + raw.tobytes())
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        result = calculate_wfm_ddt(path, "current")

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result.value_per_s, 6.6e9, delta=0.1e9)

    def test_wfm_turnoff_uses_raw_energy_and_set_signal_types(self) -> None:
        import struct

        sample_interval = 1e-9
        points = np.arange(1000)
        voltage = np.interp(points, [0, 100, 120, 250, 270, 999], [400, 400, 0, 0, 400, 400])
        current = np.interp(points, [0, 100, 120, 260, 280, 999], [0, 0, 20, 20, 0, 0])
        gate = np.interp(points, [0, 80, 100, 180, 200, 999], [0, 0, 18, 18, 0, 0])

        def wfm(values: np.ndarray, scale: float) -> bytes:
            header = bytearray(838)
            for offset, fmt, value in (
                (2, "8s", b":WFM#003"),
                (15, "b", 2),
                (16, "<i", 838),
                (168, "<d", scale),
                (176, "<d", 0.0),
                (240, "<i", 0),
                (488, "<d", sample_interval),
            ):
                struct.pack_into(fmt, header, offset, value)
            return bytes(header) + np.rint(values / scale).astype("<i2").tobytes()

        setup = (
            ":HORIZONTAL:RECORDLENGTH 1000;"
            ":MEASUREMENT:MEAS1:TYPE WBGEON;:MEASUREMENT:MEAS1:SOURCE1 CH1;"
            ":MEASUREMENT:MEAS1:SOURCE2 CH2;:MEASUREMENT:MEAS1:SOURCE3 CH3;"
            ":MEASUREMENT:MEAS1:PREGION SPULSE;:MEASUREMENT:MEAS1:SLTYPE VGS;"
            ":MEASUREMENT:MEAS1:STLTYPE VDS;:MEASUREMENT:MEAS1:SLPCT 10;"
            ":MEASUREMENT:MEAS1:STLPCT 2;:MEASUREMENT:MEAS1:SLABS 1.8;"
            ":MEASUREMENT:MEAS1:STLABS 16;"
            ":MEASUREMENT:MEAS2:TYPE WBGTDON;:MEASUREMENT:MEAS2:SLTYPE VGS;"
            ":MEASUREMENT:MEAS2:STLTYPE ID;:MEASUREMENT:MEAS2:SLPCT 10;"
            ":MEASUREMENT:MEAS2:STLPCT 10;:MEASUREMENT:MEAS2:SLABS 1.8;"
            ":MEASUREMENT:MEAS2:STLABS 2;"
            ":MEASUREMENT:MEAS3:TYPE WBGTR;:MEASUREMENT:MEAS3:SLTYPE ID;"
            ":MEASUREMENT:MEAS3:STLTYPE ID;:MEASUREMENT:MEAS3:SLPCT 10;"
            ":MEASUREMENT:MEAS3:STLPCT 90;:MEASUREMENT:MEAS3:SLABS 2;"
            ":MEASUREMENT:MEAS3:STLABS 18;"
            ":MEASUREMENT:MEAS4:TYPE WBGEOFF;:MEASUREMENT:MEAS4:SOURCE1 CH1;"
            ":MEASUREMENT:MEAS4:SOURCE2 CH2;:MEASUREMENT:MEAS4:SOURCE3 CH3;"
            ":MEASUREMENT:MEAS4:PREGION FPULSE;:MEASUREMENT:MEAS4:SLTYPE VGS;"
            ":MEASUREMENT:MEAS4:STLTYPE ID;:MEASUREMENT:MEAS4:SLPCT 90;"
            ":MEASUREMENT:MEAS4:STLPCT 2;:MEASUREMENT:MEAS4:SLABS 16.2;"
            ":MEASUREMENT:MEAS4:STLABS 0.4;"
            ":MEASUREMENT:MEAS7:TYPE WBGTDOFF;:MEASUREMENT:MEAS7:SLTYPE VGS;"
            ":MEASUREMENT:MEAS7:STLTYPE ID;:MEASUREMENT:MEAS7:SLPCT 90;"
            ":MEASUREMENT:MEAS7:STLPCT 90;:MEASUREMENT:MEAS7:SLABS 16.2;"
            ":MEASUREMENT:MEAS7:STLABS 18;"
            ":MEASUREMENT:MEAS8:TYPE WBGTF;:MEASUREMENT:MEAS8:SLTYPE VDS;"
            ":MEASUREMENT:MEAS8:STLTYPE VDS;:MEASUREMENT:MEAS8:SLPCT 10;"
            ":MEASUREMENT:MEAS8:STLPCT 90;:MEASUREMENT:MEAS8:SLABS 40;"
            ":MEASUREMENT:MEAS8:STLABS 360;"
        )
        handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        handle.close()
        path = Path(handle.name)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("scope.set", setup)
            archive.writestr("ch1.wfm", wfm(voltage, 0.05))
            archive.writestr("ch2.wfm", wfm(current, 0.01))
            archive.writestr("ch3.wfm", wfm(gate, 0.01))
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        result = calculate_wfm_turnoff(path)

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result.voltage_peak, 400.0, places=6)
        self.assertAlmostEqual(result.delay_seconds * 1e9, 80.0, delta=0.2)
        self.assertAlmostEqual(result.transition_seconds * 1e9, 16.0, delta=0.2)
        self.assertEqual(result.energy_rule, "Vgs 90%→Id 2%")
        self.assertIn("tf Vds 40 V→Vds 360 V", result.timing_rule)

        turnon = calculate_wfm_set(path, "Turn-on")
        iec = calculate_wfm_iec(path, "Turn-on")
        self.assertIsNotNone(turnon)
        self.assertIsNotNone(iec)
        self.assertAlmostEqual(turnon.current_peak, 19.0, places=6)
        self.assertAlmostEqual(turnon.delay_seconds * 1e9, 20.0, delta=0.2)
        self.assertAlmostEqual(turnon.transition_seconds * 1e9, 16.0, delta=0.2)
        self.assertEqual(iec.energy_rule, "IEC: Id 10%→Vds 10%")

    def _scope_image(self) -> Path:
        image = np.zeros((600, 900, 3), dtype=np.uint8)
        image[:] = (25, 25, 25)
        left, top, right, bottom = 20, 210, 780, 510
        for x in range(left, right + 1, 76):
            cv2.line(image, (x, top), (x, bottom), (90, 90, 90), 1)
        for y in range(top, bottom + 1, 50):
            cv2.line(image, (left, y), (right, y), (90, 90, 90), 1)
        cv2.rectangle(image, (left, top), (right, bottom), (180, 180, 180), 2)
        points = np.array([[x, 360 - round(55 * np.sin(x / 70))] for x in range(left, right + 1)])
        cv2.polylines(image, [points], False, (211, 203, 34), 2)
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        path = Path(handle.name)
        cv2.imencode(".png", image)[1].tofile(str(path))
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def test_roi_grid_and_color_extraction(self) -> None:
        path = self._scope_image()
        regions = detect_scope_regions(path)
        self.assertGreater(regions.waveform[2], 600)
        x_spacing, y_spacing, confidence = detect_grid_spacing(path, (20, 210, 760, 300))
        details = detect_grid_spacing_details(path, (20, 210, 760, 300))
        self.assertAlmostEqual(x_spacing, 76, delta=4)
        self.assertAlmostEqual(y_spacing, 50, delta=4)
        self.assertGreater(confidence, 0.5)
        self.assertAlmostEqual(details.y_spacing, y_spacing)
        self.assertGreater(details.y_confidence, 0.5)

        setting = ConfirmedChannelSetting.create(
            channel="CH2",
            scale_per_div=50,
            scale_unit="A",
            offset=0,
            offset_unit="A",
            probe_ratio=1,
            probe_ratio_confirmed=False,
            apply_probe_ratio_correction=False,
            color_hex="#22cbd3",
        )
        curve = extract_colored_curve(
            path,
            (20, 210, 760, 300),
            setting,
            pixels_per_div=50,
            zero_y_pixel=360,
            color_tolerance=65,
        )
        self.assertGreater(curve.confidence, 0.8)
        edited = remove_region_and_interpolate(curve, (300, 300, 80, 120))
        self.assertGreater(edited.missing_count, curve.missing_count)

    def test_large_scope_roi_falls_back_to_ten_vertical_divisions(self) -> None:
        image = np.full((540, 1716, 3), 24, dtype=np.uint8)
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        path = Path(handle.name)
        cv2.imencode(".png", image)[1].tofile(str(path))
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        details = detect_grid_spacing_details(path, (0, 0, 1716, 540))

        self.assertAlmostEqual(details.y_spacing, 54.0, delta=0.1)
        self.assertGreaterEqual(details.y_confidence, 0.72)

    def test_zero_level_update_recomputes_values(self) -> None:
        curve = ExtractedCurve(
            channel="CH2",
            color_hex="#22cbd3",
            unit="A",
            x_pixels=np.array([0.0, 1.0]),
            y_pixels=np.array([60.0, 40.0]),
            values=np.array([40.0, 60.0]),
            original_missing=np.array([False, False]),
            confidence=1.0,
            zero_y_pixel=100.0,
            pixels_per_div=50.0,
            scale_per_div=50.0,
        )

        updated = update_curve_zero_level(curve, 105.0)

        np.testing.assert_allclose(updated.values, [45.0, 65.0])
        self.assertEqual(curve.zero_y_pixel, 100.0)

    def test_roi_prefers_black_zoom_plot_over_grey_overview(self) -> None:
        image = np.full((600, 900, 3), 65, dtype=np.uint8)
        image[220:520, 20:780] = 0
        cv2.line(image, (20, 360), (780, 360), (220, 220, 220), 2)
        cv2.rectangle(image, (20, 220), (780, 520), (230, 230, 230), 2)
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        path = Path(handle.name)
        cv2.imencode(".png", image)[1].tofile(str(path))
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        waveform = detect_scope_regions(path).waveform

        self.assertAlmostEqual(waveform[1], 220, delta=4)
        self.assertAlmostEqual(waveform[3], 300, delta=6)

        source = np.float32([[0, 0], [899, 0], [899, 599], [0, 599]])
        target = np.float32([[45, 25], [860, 0], [899, 570], [0, 599]])
        angled = cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, target), (900, 600))
        cv2.imencode(".png", angled)[1].tofile(str(path))
        angled_waveform = detect_scope_regions(path).waveform
        self.assertGreater(angled_waveform[2], 650)
        self.assertGreater(angled_waveform[3], 250)

    def test_marker_detection_and_metrics(self) -> None:
        x = np.linspace(0, 1e-6, 1000)
        current = 100 / (1 + np.exp(-(x - 0.5e-6) / 0.03e-6))
        voltage = 400 - 350 / (1 + np.exp(-(x - 0.5e-6) / 0.03e-6))
        markers = detect_switching_markers(x, current, "Turn-on", 0.1)
        self.assertLess(markers.start, markers.end)
        metrics = calculate_switching_metrics(x, voltage, "V", current, "A", markers)
        self.assertGreater(metrics.energy_joule, 0)
        self.assertGreater(metrics.dv_dt_v_per_s, 0)
        self.assertGreater(metrics.di_dt_a_per_s, 0)

    def test_continuity_tracker_rejects_vertical_artifacts_but_keeps_peak(self) -> None:
        height, width = 300, 640
        image = np.full((height, width, 3), 25, dtype=np.uint8)
        x = np.arange(width)
        transition = 220 - 115 / (1 + np.exp(-(x - 300) / 18))
        ringing = np.where(x > 300, 25 * np.exp(-(x - 300) / 130) * np.sin((x - 300) / 13), 0)
        expected_y = transition - ringing
        points = np.column_stack((x, np.rint(expected_y).astype(int)))
        cv2.polylines(image, [points], False, (211, 203, 34), 2)
        for artifact_x in (90, 250, 430, 540):
            cv2.line(image, (artifact_x, 15), (artifact_x, height - 15), (211, 203, 34), 2)

        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        path = Path(handle.name)
        cv2.imencode(".png", image)[1].tofile(str(path))
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        setting = ConfirmedChannelSetting.create(
            channel="CH2",
            scale_per_div=50,
            scale_unit="A",
            offset=0,
            offset_unit="A",
            probe_ratio=1,
            probe_ratio_confirmed=False,
            apply_probe_ratio_correction=False,
            color_hex="#22cbd3",
        )

        curve = extract_colored_curve(
            path,
            (0, 0, width, height),
            setting,
            pixels_per_div=50,
            zero_y_pixel=220,
            color_tolerance=52,
        )

        self.assertGreater(curve.rejected_columns, 0)
        self.assertLess(np.max(np.abs(np.diff(curve.y_pixels))), 20)
        self.assertAlmostEqual(float(np.min(curve.y_pixels)), float(np.min(expected_y)), delta=8)

    def test_zero_click_snaps_to_same_color_horizontal_trace(self) -> None:
        image = np.full((120, 400, 3), 25, dtype=np.uint8)
        cv2.line(image, (20, 63), (380, 63), (211, 203, 34), 2)
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        path = Path(handle.name)
        cv2.imencode(".png", image)[1].tofile(str(path))
        self.addCleanup(lambda: path.unlink(missing_ok=True))

        snapped, confidence = snap_zero_level_to_color(
            path, (0, 0, 400, 120), 59, "#22cbd3", search_radius=10
        )

        self.assertAlmostEqual(snapped, 63, delta=1)
        self.assertGreater(confidence, 0.5)

    def test_current_extraction_rejects_returning_square_pulses(self) -> None:
        x = np.arange(420)
        values = np.full(x.size, 190.0)
        values[45:100] = 112.0
        values[145:205] = 116.0
        edge = 70 / (1 + np.exp(-(x - 285) / 12))
        ringing = np.where(x > 285, 16 * np.exp(-(x - 285) / 110) * np.sin((x - 285) / 10), 0)
        values = np.where(x > 240, 190 - edge + ringing, values)

        cleaned, rejected = _reject_square_pulses(values, pixels_per_div=50)

        self.assertTrue(np.all(rejected[50:95]))
        self.assertTrue(np.all(rejected[150:200]))
        self.assertFalse(np.any(rejected[270:330]))
        self.assertTrue(np.isfinite(cleaned[285]))

    def test_iec_turn_on_metrics_report_current_not_voltage_overshoot(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        current = 100 * edge + 20 * np.exp(-((x - 0.53e-6) / 0.025e-6) ** 2)
        voltage = 400 - 380 * edge

        markers = detect_switching_markers(x, current, "Turn-on", 0.1, voltage=voltage)
        metrics = calculate_switching_metrics(
            x, voltage, "V", current, "A", markers, event="Turn-on"
        )

        self.assertEqual(markers.start_signal, "Current")
        self.assertEqual(markers.end_signal, "Voltage")
        self.assertIsNone(metrics.voltage_overshoot_percent)
        self.assertIsNotNone(metrics.current_overshoot_percent)
        self.assertGreater(metrics.current_overshoot_percent, 10)
        self.assertGreater(metrics.dv_dt_avg_v_per_s, 0)
        self.assertGreater(metrics.di_dt_avg_a_per_s, 0)
        self.assertEqual(metrics.di_dt_rule, "10-90% robust")
        self.assertGreaterEqual(metrics.di_dt_a_per_s, metrics.di_dt_avg_a_per_s)
        self.assertGreater(metrics.custom_di_dt_a_per_s, 0)
        self.assertGreater(metrics.custom_dv_dt_v_per_s, 0)
        self.assertLessEqual(metrics.custom_di_dt_a_per_s, metrics.di_dt_a_per_s)
        self.assertLessEqual(metrics.custom_dv_dt_v_per_s, metrics.dv_dt_v_per_s)

    def test_slew_rate_rejects_single_sample_derivative_spike(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        current = 100 * edge
        voltage = 400 - 380 * edge
        noisy_current = current.copy()
        noisy_current[900] += 500

        markers = detect_switching_markers(x, current, "Turn-on", voltage=voltage)
        clean = calculate_switching_metrics(
            x, voltage, "V", current, "A", markers, event="Turn-on"
        )
        noisy = calculate_switching_metrics(
            x, voltage, "V", noisy_current, "A", markers, event="Turn-on"
        )

        self.assertLess(noisy.di_dt_a_per_s, clean.di_dt_a_per_s * 3)

    def test_custom_current_slew_window_allows_full_endpoint(self) -> None:
        x = np.linspace(0, 1e-6, 2001)
        edge = np.clip((x - 0.45e-6) / 0.05e-6, 0.0, 1.0)
        current = 60 * (1 - edge)
        voltage = 20 + 380 * edge

        markers = detect_switching_markers(x, current, "Turn-off", voltage=voltage)
        metrics = calculate_switching_metrics(
            x,
            voltage,
            "V",
            current,
            "A",
            markers,
            event="Turn-off",
            current_slew_window=(0.67, 1.0),
        )

        self.assertGreater(metrics.custom_di_dt_a_per_s, 0)

    def test_marker_levels_ignore_early_same_color_false_plateau(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.55e-6) / 0.018e-6))
        current = 20 * (1 - edge)
        current[:300] = 60
        voltage = 20 + 420 * edge

        markers = detect_switching_markers(x, current, "Turn-off", voltage=voltage)

        self.assertLess(markers.end_threshold, 4)

    def test_current_peak_rejects_isolated_pixel_noise(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        current = 100 * edge + 20 * np.exp(-((x - 0.53e-6) / 0.025e-6) ** 2)
        voltage = 400 - 380 * edge
        markers = detect_switching_markers(x, current, "Turn-on", voltage=voltage)
        noisy_current = current.copy()
        noisy_current[np.argmax(current) + 40] = 1000

        metrics = calculate_switching_metrics(
            x, voltage, "V", noisy_current, "A", markers, event="Turn-on"
        )

        self.assertLess(metrics.current_peak, 150)

    def test_voltage_peak_rejects_isolated_pixel_noise(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        current = 100 * (1 - edge)
        voltage = 20 + 380 * edge + 45 * np.exp(-((x - 0.53e-6) / 0.025e-6) ** 2)
        markers = detect_switching_markers(x, current, "Turn-off", voltage=voltage)
        noisy_voltage = voltage.copy()
        noisy_voltage[np.argmax(voltage) + 40] = 2000

        metrics = calculate_switching_metrics(
            x, noisy_voltage, "V", current, "A", markers, event="Turn-off"
        )

        self.assertLess(metrics.voltage_peak, 500)

    def test_iec_turn_off_metrics_report_voltage_not_current_overshoot(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        current = 100 * (1 - edge)
        voltage = 20 + 380 * edge + 45 * np.exp(-((x - 0.53e-6) / 0.025e-6) ** 2)

        markers = detect_switching_markers(x, current, "Turn-off", 0.1, voltage=voltage)
        metrics = calculate_switching_metrics(
            x, voltage, "V", current, "A", markers, event="Turn-off"
        )

        self.assertEqual(markers.start_signal, "Voltage")
        self.assertEqual(markers.end_signal, "Current")
        self.assertIsNone(metrics.current_overshoot_percent)
        self.assertIsNotNone(metrics.voltage_overshoot_percent)
        self.assertGreater(metrics.voltage_overshoot_percent, 5)

    def test_tek_wbg_turnoff_uses_gate_to_current_windows(self) -> None:
        x = np.linspace(0, 1e-6, 4001)
        gate = 18 * (1 - np.clip((x - 0.38e-6) / 0.04e-6, 0.0, 1.0))
        current = 115 * (1 - np.clip((x - 0.46e-6) / 0.04e-6, 0.0, 1.0))
        voltage = 650 * np.clip((x - 0.455e-6) / 0.04e-6, 0.0, 1.0)

        markers = detect_turnoff_wbg_markers(
            x,
            current,
            voltage,
            gate,
            gate_threshold=16.2,
            current_end_threshold=2.3,
            gate_percent=0.90,
            current_end_percent=0.02,
        )
        metrics = calculate_switching_metrics(
            x,
            voltage,
            "V",
            current,
            "A",
            markers,
            event="Turn-off",
            gate=gate,
            turnoff_gate_threshold=16.2,
            turnoff_current_high_threshold=103.5,
            turnoff_current_low_threshold=11.5,
            timing_source="Tek WBG-DPT (ZIP SET)",
        )

        self.assertEqual(markers.start_signal, "Gate")
        self.assertEqual(markers.end_signal, "Current")
        self.assertEqual(markers.start_rule, "Vgs 90%")
        self.assertEqual(markers.end_rule, "Id 2%")
        self.assertAlmostEqual(metrics.delay_seconds * 1e9, 80, delta=2)
        self.assertAlmostEqual(metrics.transition_seconds * 1e9, 32, delta=2)
        self.assertEqual(metrics.energy_rule, "Vgs 90%→Id 2%")
        self.assertIn("Id90", metrics.timing_rule)

    def test_zip_reference_without_set_uses_fixed_turnon_rules(self) -> None:
        x = np.linspace(0, 1e-6, 4001)
        gate = 18 * np.clip((x - 0.30e-6) / 0.04e-6, 0.0, 1.0)
        current = 20 * np.clip((x - 0.38e-6) / 0.04e-6, 0.0, 1.0)
        voltage = 400 * (1 - np.clip((x - 0.37e-6) / 0.05e-6, 0.0, 1.0))

        markers = detect_wbg_reference_markers(x, current, voltage, gate, "Turn-on")
        metrics = calculate_switching_metrics(
            x,
            voltage,
            "V",
            current,
            "A",
            markers,
            event="Turn-on",
            gate=gate,
            turnon_timing_signal="ID",
            turnon_timing_rule="ZIP 预设: td(on) Vgs10→Id10；tr Id10→Id90",
        )

        self.assertEqual(markers.start_rule, "Vgs 10%")
        self.assertEqual(markers.end_rule, "Vds 2%")
        self.assertEqual(markers.profile, "ZIP 规则参考（截图/CSV，无 SET）")
        self.assertAlmostEqual(metrics.transition_seconds * 1e9, 32.0, delta=2.0)

    def test_gate_timing_after_voltage_edge_is_reported_as_missing(self) -> None:
        x = np.linspace(0, 1e-6, 2000)
        edge = 1 / (1 + np.exp(-(x - 0.45e-6) / 0.018e-6))
        late_gate_edge = 1 / (1 + np.exp(-(x - 0.72e-6) / 0.018e-6))
        current = 100 * (1 - edge)
        voltage = 20 + 380 * edge
        gate = 15 * (1 - late_gate_edge)
        markers = detect_switching_markers(x, current, "Turn-off", voltage=voltage, gate=gate)

        metrics = calculate_switching_metrics(
            x, voltage, "V", current, "A", markers, event="Turn-off", gate=gate
        )

        self.assertIsNone(metrics.delay_seconds)
        self.assertIsNone(metrics.transition_seconds)

    def test_reverse_recovery_reports_keysight_practical_metrics(self) -> None:
        x = np.linspace(0, 1e-6, 3000)
        current = np.interp(
            x,
            [0, 0.30e-6, 0.45e-6, 0.55e-6, 0.75e-6, 1e-6],
            [50, 50, 0, -30, 0, 0],
        )
        voltage = 400 / (1 + np.exp(-(x - 0.48e-6) / 0.02e-6))

        markers = detect_switching_markers(
            x,
            current,
            "Reverse recovery",
            voltage=voltage,
        )
        metrics = calculate_reverse_recovery_metrics(
            x,
            voltage,
            "V",
            current,
            "A",
            markers,
        )

        self.assertEqual(markers.start_rule, "I=0 A")
        self.assertGreater(metrics.energy_joule, 0)
        self.assertGreater(metrics.recovery_seconds, 0)
        self.assertAlmostEqual(metrics.peak_current_ampere, 30, delta=1)
        self.assertGreater(metrics.charge_coulomb, 0)
        self.assertGreater(metrics.di_dt_a_per_s, 0)


if __name__ == "__main__":
    unittest.main()
