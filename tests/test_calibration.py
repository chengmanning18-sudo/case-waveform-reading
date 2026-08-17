from __future__ import annotations

import unittest

from core.calibration import (
    CalibrationError,
    calibrate_adjacent_div,
    calibrate_two_time_points,
    scale_difference_percent,
)


class TimeCalibrationTests(unittest.TestCase):
    def test_adjacent_div_uses_roi_left_as_zero(self) -> None:
        calibration = calibrate_adjacent_div(150, 250, 40, "ns", roi_left_pixel=50)

        self.assertAlmostEqual(calibration.seconds_per_pixel, 0.4e-9)
        self.assertAlmostEqual(calibration.time_at_pixel(50), 0.0)
        self.assertAlmostEqual(calibration.time_at_pixel(250), 80e-9)
        self.assertAlmostEqual(calibration.pixels_per_div(40e-9), 100.0)

    def test_adjacent_div_accepts_reverse_click_order(self) -> None:
        calibration = calibrate_adjacent_div(250, 150, 40, "ns", roi_left_pixel=50)
        self.assertAlmostEqual(calibration.seconds_per_pixel, 0.4e-9)

    def test_two_points_calibrate_scale_and_origin(self) -> None:
        calibration = calibrate_two_time_points(100, 28.40, 600, 28.60, "µs")

        self.assertAlmostEqual(calibration.seconds_per_pixel, 0.4e-9)
        self.assertAlmostEqual(calibration.time_at_pixel(350), 28.50e-6)

    def test_two_points_reject_decreasing_time_axis(self) -> None:
        with self.assertRaises(CalibrationError):
            calibrate_two_time_points(100, 2, 200, 1, "µs")

    def test_points_must_be_far_enough_apart(self) -> None:
        with self.assertRaises(CalibrationError):
            calibrate_two_time_points(100, 1, 105, 2, "ns")

    def test_scale_difference_percent(self) -> None:
        first = calibrate_two_time_points(0, 0, 100, 40, "ns")
        second = calibrate_two_time_points(0, 0, 100, 41, "ns")
        self.assertAlmostEqual(scale_difference_percent(first, second), 2.5)


if __name__ == "__main__":
    unittest.main()
