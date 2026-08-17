from __future__ import annotations

import importlib.util
import platform
import sys
from importlib.metadata import PackageNotFoundError, version


PACKAGES = {
    "PySide6": ("PySide6", "PySide6"),
    "OpenCV": ("cv2", "opencv-contrib-python"),
    "NumPy": ("numpy", "numpy"),
    "PaddlePaddle": ("paddle", "paddlepaddle"),
    "PaddleOCR": ("paddleocr", "paddleocr"),
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"[OK] Python {platform.python_version()}")
    for label, (module, distribution) in PACKAGES.items():
        installed = importlib.util.find_spec(module) is not None
        level = "OK" if installed else "WARNING"
        package_version = ""
        if installed:
            try:
                package_version = f" {version(distribution)}"
            except PackageNotFoundError:
                pass
        print(f"[{level}] {label}{package_version if installed else ' not installed'}")
    print("PaddleOCR 缺失时仍可手动填写 Scale、Offset 和 Probe ratio。")


if __name__ == "__main__":
    main()
