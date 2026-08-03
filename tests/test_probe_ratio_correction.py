import unittest

from models.channel_setting import ConfirmedChannelSetting


class ProbeRatioCorrectionTests(unittest.TestCase):
    def test_scale_is_unchanged_when_correction_is_off(self) -> None:
        setting = ConfirmedChannelSetting.create(
            channel="CH1",
            scale_per_div=5.0,
            scale_unit="V",
            offset=0.0,
            offset_unit="V",
            probe_ratio=100.0,
            probe_ratio_confirmed=True,
            apply_probe_ratio_correction=False,
        )
        self.assertEqual(setting.scale_per_div, 5.0)
        self.assertEqual(setting.raw_scale_per_div, 5.0)

    def test_scale_is_multiplied_when_correction_is_on(self) -> None:
        setting = ConfirmedChannelSetting.create(
            channel="CH1",
            scale_per_div=5.0,
            scale_unit="V",
            offset=0.0,
            offset_unit="V",
            probe_ratio=100.0,
            probe_ratio_confirmed=True,
            apply_probe_ratio_correction=True,
        )
        self.assertEqual(setting.scale_per_div, 500.0)


if __name__ == "__main__":
    unittest.main()
