import unittest

from core.ocr_parser import parse_ocr_lines
from models.ocr_models import OcrTextLine


class ProbeRatioParserTests(unittest.TestCase):
    def test_explicit_probe_ratio_is_detected(self) -> None:
        result = parse_ocr_lines([
            ("CH1 5.00 V/div", 0.98),
            ("Probe attenuation 100X", 0.96),
        ])
        self.assertEqual(result.channels["CH1"].probe_ratio, 100.0)

    def test_inline_channel_ratio_is_detected(self) -> None:
        result = parse_ocr_lines([("Ch 2 50 A/div 10:1", 0.90)])
        self.assertEqual(result.channels["CH2"].probe_ratio, 10.0)

    def test_unicode_multiplication_ratio_is_detected(self) -> None:
        result = parse_ocr_lines([("CH3 Probe 100×", 0.94)])
        self.assertEqual(result.channels["CH3"].probe_ratio, 100.0)

    def test_zoom_is_not_mistaken_for_probe_ratio(self) -> None:
        result = parse_ocr_lines([
            ("CH2 50 A/div", 0.99),
            ("100.00x zoom", 0.99),
        ])
        self.assertIsNone(result.channels["CH2"].probe_ratio)

    def test_bare_ratio_without_channel_or_probe_context_is_ignored(self) -> None:
        result = parse_ocr_lines([("10X", 0.99)])
        self.assertEqual(result.channels, {})

    def test_scale_and_impedance_are_not_ratios(self) -> None:
        result = parse_ocr_lines([("CH3 20 V/div 50 Ohm 1 GHz", 0.95)])
        channel = result.channels["CH3"]
        self.assertEqual(channel.scale_value, 20.0)
        self.assertIsNone(channel.probe_ratio)

    def test_time_per_div(self) -> None:
        result = parse_ocr_lines([("Horizontal 40.00 ns/div", 0.97)])
        self.assertEqual(result.time_per_div_value, 40.0)
        self.assertEqual(result.time_per_div_unit, "ns")

    def test_stacked_channel_cards_are_linked_by_position(self) -> None:
        result = parse_ocr_lines([
            OcrTextLine("Ch 2", 0.99, (10, 0, 50, 20)),
            OcrTextLine("Ch 3", 0.99, (130, 0, 170, 20)),
            OcrTextLine("Math 1", 0.99, (250, 0, 310, 20)),
            OcrTextLine("50 A/div", 0.99, (10, 30, 90, 50)),
            OcrTextLine("20 V/div", 0.99, (130, 30, 210, 50)),
            OcrTextLine("50 kW/div", 0.99, (250, 30, 340, 50)),
            OcrTextLine("Ch1*Ch2", 0.99, (250, 60, 340, 80)),
        ])
        self.assertEqual(result.channels["CH2"].scale_value, 50.0)
        self.assertEqual(result.channels["CH2"].scale_unit, "A")
        self.assertEqual(result.channels["CH3"].scale_value, 20.0)
        self.assertEqual(result.channels["MATH1"].scale_value, 50.0)
        self.assertNotIn("CH1", result.channels)


if __name__ == "__main__":
    unittest.main()
