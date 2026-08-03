from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Waveform Analyzer")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        source_path = Path(sys.argv[1])
        if source_path.suffix.lower() in {".csv", ".txt", ".tsv"}:
            window.load_csv(str(source_path))
        else:
            window.load_image(str(source_path))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
