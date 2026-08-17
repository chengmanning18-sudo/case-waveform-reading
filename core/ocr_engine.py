from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from models.ocr_models import OcrTextLine


class OcrUnavailableError(RuntimeError):
    """Raised when the optional PaddleOCR runtime is not installed."""


@dataclass(slots=True)
class OcrRunResult:
    lines: list[OcrTextLine]
    cropped_shape: tuple[int, int]


def _bbox_from_value(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if points.size < 4:
        return None
    if points.ndim == 1:
        x1, y1, x2, y2 = points[:4]
        return float(x1), float(y1), float(x2), float(y2)
    points = points.reshape(-1, 2)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def _collect_lines(node: Any, output: list[OcrTextLine]) -> None:
    """Normalize both PaddleOCR 2.x and 3.x return structures."""

    if node is None:
        return
    if hasattr(node, "json"):
        payload = node.json
        payload = payload() if callable(payload) else payload
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return
        _collect_lines(payload, output)
        return
    if isinstance(node, dict):
        texts = node.get("rec_texts")
        scores = node.get("rec_scores")
        if texts is not None:
            if scores is None:
                scores = [0.0] * len(texts)
            boxes = node.get("rec_boxes")
            if boxes is None:
                boxes = node.get("rec_polys")
            if boxes is None:
                boxes = [None] * len(texts)
            output.extend(
                OcrTextLine(str(text), float(score), _bbox_from_value(box))
                for text, score, box in zip(texts, scores, boxes)
            )
            return
        for value in node.values():
            _collect_lines(value, output)
        return
    if isinstance(node, (list, tuple)):
        # PaddleOCR 2.x: [box, (text, confidence)]
        if (
            len(node) == 2
            and isinstance(node[1], (list, tuple))
            and len(node[1]) >= 2
            and isinstance(node[1][0], str)
            and isinstance(node[1][1], (int, float))
        ):
            output.append(OcrTextLine(node[1][0], float(node[1][1]), _bbox_from_value(node[0])))
            return
        # Some wrappers expose a direct (text, confidence) pair.
        if len(node) >= 2 and isinstance(node[0], str) and isinstance(node[1], (int, float)):
            output.append(OcrTextLine(node[0], float(node[1])))
            return
        for child in node:
            _collect_lines(child, output)
        return
    if isinstance(node, Iterable) and not isinstance(node, (str, bytes, np.ndarray)):
        for child in node:
            _collect_lines(child, output)


class PaddleOcrEngine:
    def __init__(self) -> None:
        # PaddleX's connectivity probe treats the BOS root 404 as an unavailable
        # host even though the official model archive paths are valid. Prefer the
        # official BOS archive directly; models are cached under the current user.
        os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "bos")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OcrUnavailableError(
                "PaddleOCR 未安装。可以继续在通道参数表中手动填写并确认。"
            ) from exc

        try:
            self._reader = PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                enable_mkldnn=False,
            )
        except TypeError:
            # PaddleOCR 2.x compatibility.
            self._reader = PaddleOCR(lang="en", use_angle_cls=True, show_log=False)

    def run(self, image_path: str | Path, roi: tuple[int, int, int, int] | None = None) -> OcrRunResult:
        # imread 在部分 Windows/OpenCV 组合下不能处理中文路径。
        image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图片：{image_path}")

        if roi is not None:
            x, y, width, height = roi
            x = max(0, min(x, image.shape[1] - 1))
            y = max(0, min(y, image.shape[0] - 1))
            width = max(1, min(width, image.shape[1] - x))
            height = max(1, min(height, image.shape[0] - y))
            image = image[y : y + height, x : x + width]

        try:
            raw = self._reader.predict(image)
        except (AttributeError, TypeError):
            try:
                raw = self._reader.ocr(image, cls=True)
            except TypeError:
                raw = self._reader.ocr(image)

        lines: list[OcrTextLine] = []
        _collect_lines(raw, lines)
        return OcrRunResult(lines=lines, cropped_shape=(image.shape[1], image.shape[0]))
