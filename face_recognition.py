"""YuNet face detection and SFace embedding extraction/matching."""

from __future__ import annotations

import os
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

os.environ.setdefault("OPENCV_FORCE_DNN_ENGINE", "4")

import cv2
import numpy as np

from config import MODELS_DIR

YUNET_MODEL = "face_detection_yunet_2026may.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    YUNET_MODEL: (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_detection_yunet/face_detection_yunet_2026may.onnx"
    ),
    SFACE_MODEL: (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}
COSINE_THRESHOLD_DEFAULT = 0.363


class FaceModelError(RuntimeError):
    """Raised for missing, invalid, or unavailable face model files."""


class FaceInputError(ValueError):
    """Raised when the supplied image cannot be used for face recognition."""


@dataclass(frozen=True)
class FaceMatch:
    box: tuple[int, int, int, int]
    student_id: str | None
    similarity: float
    quality_message: str | None = None


def _ensure_model(model_name: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / model_name
    if model_path.is_file() and model_path.stat().st_size > 1024:
        return model_path
    url = MODEL_URLS[model_name]
    temporary_path: Path | None = None
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            with tempfile.NamedTemporaryFile(
                dir=MODELS_DIR, prefix=f".{model_name}.", suffix=".part", delete=False
            ) as output:
                temporary_path = Path(output.name)
                total_bytes = 0
                while chunk := response.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > 150 * 1024 * 1024:
                        raise FaceModelError(f"Downloaded model {model_name} exceeds the size limit.")
                    output.write(chunk)
        if temporary_path.stat().st_size <= 1024:
            raise FaceModelError(f"Downloaded model {model_name} is incomplete.")
        os.replace(temporary_path, model_path)
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        raise FaceModelError(
            f"Face model {model_name} is not available locally and could not be downloaded. "
            f"Check your network connection, or place the OpenCV Zoo model at {model_path}. "
            "No camera image or biometric data is uploaded."
        ) from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return model_path


def _normalize_embedding(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    if values.size != 128 or not np.isfinite(values).all():
        raise FaceInputError("The face model returned an invalid embedding.")
    norm = float(np.linalg.norm(values))
    if norm <= 1e-12:
        raise FaceInputError("The face model returned an empty embedding.")
    return values / norm


def image_quality_issue(image: np.ndarray, face: np.ndarray) -> str | None:
    x, y, width, height = (int(value) for value in face[:4])
    if min(width, height) < 90:
        return "Move closer so the face is at least 90 pixels across."
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi = gray[max(y, 0) : min(y + height, gray.shape[0]), max(x, 0) : min(x + width, gray.shape[1])]
    if roi.size == 0:
        return "The detected face is outside the image."
    if float(cv2.Laplacian(roi, cv2.CV_64F).var()) < 35.0:
        return "The image is blurry. Hold still and try again."
    brightness = float(np.mean(roi))
    if not 35.0 <= brightness <= 225.0:
        return "Improve the lighting on the face and try again."
    return None


class FaceEngine:
    """One local OpenCV YuNet/SFace pipeline, protected for concurrent sessions."""

    def __init__(self) -> None:
        detection_path = _ensure_model(YUNET_MODEL)
        recognition_path = _ensure_model(SFACE_MODEL)
        try:
            self.detector = cv2.FaceDetectorYN.create(
                str(detection_path), "", (320, 320), 0.75, 0.3, 5000
            )
            self.recognizer = cv2.FaceRecognizerSF.create(
                str(recognition_path), "", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
            )
        except cv2.error as exc:
            raise FaceModelError(
                "OpenCV could not load the YuNet/SFace models. Confirm the downloaded model files "
                "are valid and compatible with the installed OpenCV version."
            ) from exc
        self._lock = threading.Lock()

    def _detect(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise FaceInputError("The image must be a color image.")
        height, width = image.shape[:2]
        if width < 100 or height < 100:
            raise FaceInputError("The image is too small to process.")
        self.detector.setInputSize((width, height))
        with self._lock:
            _, faces = self.detector.detect(image)
        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    def extract_one(self, image: np.ndarray) -> np.ndarray:
        """Validate image quality and return a normalized 128-value face embedding."""
        faces = self._detect(image)
        if len(faces) == 0:
            raise FaceInputError("No face was detected. Center one face in the camera and retry.")
        if len(faces) != 1:
            raise FaceInputError("More than one face was detected. Capture one person at a time.")
        issue = image_quality_issue(image, faces[0])
        if issue:
            raise FaceInputError(issue)
        with self._lock:
            aligned = self.recognizer.alignCrop(image, faces[0])
            feature = self.recognizer.feature(aligned)
        return _normalize_embedding(feature)

    def recognize(
        self,
        image: np.ndarray,
        templates: Mapping[str, Sequence[np.ndarray]],
        threshold: float = COSINE_THRESHOLD_DEFAULT,
    ) -> list[FaceMatch]:
        if not 0.2 <= threshold <= 0.8:
            raise ValueError("Recognition threshold must be between 0.20 and 0.80.")
        faces = self._detect(image)
        results: list[FaceMatch] = []
        for face in faces:
            x, y, width, height = (int(value) for value in face[:4])
            issue = image_quality_issue(image, face)
            if issue:
                results.append(FaceMatch((x, y, width, height), None, 0.0, issue))
                continue
            with self._lock:
                aligned = self.recognizer.alignCrop(image, face)
                feature = _normalize_embedding(self.recognizer.feature(aligned))
            best_id: str | None = None
            best_similarity = -1.0
            for student_id, samples in templates.items():
                for sample in samples:
                    similarity = float(np.dot(feature, _normalize_embedding(sample)))
                    if similarity > best_similarity:
                        best_id, best_similarity = student_id, similarity
            if best_similarity < threshold:
                best_id = None
            results.append(FaceMatch((x, y, width, height), best_id, best_similarity))
        return results


class TemporalPresentationGuard:
    """Require consecutive matching frames with visible pixel change.

    This rejects a frozen image stream only; it is deliberately not called a liveness detector.
    """

    def __init__(self, required_frames: int = 3) -> None:
        self.required_frames = required_frames
        self._student_id: str | None = None
        self._count = 0
        self._previous_gray: np.ndarray | None = None

    def observe(
        self, student_id: str | None, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> bool:
        if student_id is None:
            self.reset()
            return False
        x, y, width, height = box
        crop = frame[max(0, y) : max(0, y + height), max(0, x) : max(0, x + width)]
        if crop.size == 0:
            self.reset()
            return False
        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32))
        changed = (
            self._previous_gray is not None
            and float(cv2.absdiff(gray, self._previous_gray).mean()) >= 0.6
        )
        if student_id != self._student_id:
            self._student_id = student_id
            self._count = 1
        elif changed:
            self._count += 1
        self._previous_gray = gray
        return self._count >= self.required_frames

    def reset(self) -> None:
        self._student_id = None
        self._count = 0
        self._previous_gray = None
