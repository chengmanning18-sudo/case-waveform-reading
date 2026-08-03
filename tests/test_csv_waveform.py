from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.csv_waveform import CsvWaveformError, load_scope_csv


class CsvWaveformTests(unittest.TestCase):
    def _write(self, content: str, suffix: str = ".csv") -> Path:
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        handle.close()
        path = Path(handle.name)
        path.write_text(content, encoding="utf-8")
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def test_metadata_header_units_and_channels(self) -> None:
        path = self._write(
            "Model,MSO58\n"
            "Record Length,4\n"
            "Time (s),CH1 (V),CH2 (A)\n"
            "0,1,0.1\n"
            "1e-6,2,0.2\n"
            "2e-6,-1,0.3\n"
            "3e-6,0,0.4\n"
        )
        data = load_scope_csv(path)
        self.assertEqual(data.x_name, "Time")
        self.assertEqual(data.x_unit, "s")
        self.assertEqual(data.sample_count, 4)
        self.assertEqual([channel.name for channel in data.channels], ["CH1", "CH2"])
        self.assertEqual([channel.unit for channel in data.channels], ["V", "A"])
        self.assertEqual(data.metadata["Model"], "MSO58")
        self.assertAlmostEqual(data.channels[0].statistics()["peak_to_peak"], 3.0)

    def test_semicolon_and_decimal_comma(self) -> None:
        path = self._write(
            "Time(s);CH1(V)\n"
            "0,0;1,5\n"
            "0,1;2,5\n"
            "0,2;3,5\n"
        )
        data = load_scope_csv(path)
        np.testing.assert_allclose(data.x, [0.0, 0.1, 0.2])
        np.testing.assert_allclose(data.channels[0].values, [1.5, 2.5, 3.5])

    def test_headerless_numeric_data(self) -> None:
        path = self._write("0,10\n1,20\n2,30\n")
        data = load_scope_csv(path)
        self.assertEqual(data.x_name, "Column 1")
        self.assertEqual(data.channels[0].name, "Column 2")

    def test_keysight_style_unit_row_and_repeated_x_columns(self) -> None:
        path = self._write(
            "x-axis,1,x-axis,2\n"
            "second,Volt,second,Ampere\n"
            "0,1,0,10\n"
            "1e-6,2,1e-6,20\n"
            "2e-6,3,2e-6,30\n"
        )
        data = load_scope_csv(path)
        self.assertEqual(data.x_unit, "s")
        self.assertEqual([channel.name for channel in data.channels], ["1", "2"])
        self.assertEqual([channel.unit for channel in data.channels], ["V", "A"])

    def test_rejects_non_numeric_csv(self) -> None:
        path = self._write("Name,Value\nfoo,bar\n")
        with self.assertRaises(CsvWaveformError):
            load_scope_csv(path)


if __name__ == "__main__":
    unittest.main()
