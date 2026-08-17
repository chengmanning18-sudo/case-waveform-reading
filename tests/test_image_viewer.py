from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from app.image_viewer import ImageViewer


class ImageViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.viewer = ImageViewer()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp_dir.name) / "image.png"
        pixmap = QPixmap(100, 100)
        pixmap.fill()
        self.assertTrue(pixmap.save(str(self.image_path)))
        self.assertTrue(self.viewer.set_image(str(self.image_path)))

    def tearDown(self) -> None:
        self.viewer.close()
        self.temp_dir.cleanup()

    def test_cancel_interaction_emits_kind(self) -> None:
        cancelled = []
        self.viewer.interaction_cancelled.connect(cancelled.append)
        self.viewer.start_roi_selection("ocr")

        self.assertTrue(self.viewer.cancel_interaction())
        self.assertEqual(cancelled, ["ocr"])
        self.assertFalse(self.viewer.cancel_interaction())

    def test_cancelled_recalibration_preserves_previous_markers(self) -> None:
        old_markers = [QPoint(20, 30), QPoint(60, 30)]
        self.viewer._rois["waveform"] = QRect(0, 0, 100, 100)
        self.viewer._time_markers = list(old_markers)

        self.assertTrue(self.viewer.start_time_calibration("two_point"))
        self.assertTrue(self.viewer.cancel_interaction())

        self.assertEqual(self.viewer._time_markers, old_markers)

    def test_cancel_manual_grid_selection_emits_kind(self) -> None:
        cancelled = []
        self.viewer._rois["waveform"] = QRect(0, 0, 100, 100)
        self.viewer.interaction_cancelled.connect(cancelled.append)

        self.assertTrue(self.viewer.start_vertical_grid_calibration())
        self.assertTrue(self.viewer.cancel_interaction())

        self.assertEqual(cancelled, ["grid:vertical"])

    def test_zero_selection_hides_old_calibration_markers(self) -> None:
        self.viewer._rois["waveform"] = QRect(0, 0, 100, 100)
        self.viewer._time_markers = [QPoint(20, 30), QPoint(60, 30)]
        self.viewer._vertical_grid_markers = [QPoint(20, 40), QPoint(20, 80)]

        self.assertTrue(self.viewer.start_zero_level_selection("CH2"))

        self.assertEqual(self.viewer._time_markers, [])
        self.assertEqual(self.viewer._vertical_grid_markers, [])


if __name__ == "__main__":
    unittest.main()
