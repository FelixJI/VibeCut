"""Optional local face-candidate experiment from verified perspective JPEGs."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vibecut.analysis.cast import FaceSighting, rank_cast
from vibecut.analysis.errors import StructuredOutputError
from vibecut.analysis.validate import parse_json_strict
from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import frac_str, parse_frac


@dataclass(frozen=True)
class _Image:
    source_id: str
    window_id: str
    time: Fraction
    view: ViewSpec
    path: Path
    background: bool


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds the experiment input size limit")
    return data


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{label} must be a non-empty string of at most 128 characters")
    return value


def _time(value):
    if type(value) not in (str, int):
        raise ValueError("cast timestamps must be exact rational strings or integers")
    return parse_frac(value)


def _manifest(path: Path) -> tuple[_Image, ...]:
    try:
        data = parse_json_strict(_read_bounded(path, 1_000_000).decode("utf-8"))
    except (StructuredOutputError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid cast manifest JSON: {exc}") from exc
    windows = {}
    by_source = defaultdict(list)
    root = path.resolve().parent
    try:
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("unsupported cast manifest schema")
        if not isinstance(data["windows"], list) or not 1 <= len(data["windows"]) <= 256:
            raise ValueError("expected 1 to 256 windows")
        for item in data["windows"]:
            source_id = _identifier(item["source_id"], "source ID")
            window_id = _identifier(item["window_id"], "window ID")
            start, end = _time(item["start"]), _time(item["end"])
            if not 0 <= start < end or (source_id, window_id) in windows:
                raise ValueError("invalid or duplicate window")
            windows[source_id, window_id] = (start, end)
            by_source[source_id].append((start, end))
        for spans in by_source.values():
            spans.sort()
            if any(previous[1] > following[0] for previous, following in zip(spans, spans[1:])):
                raise ValueError("cast windows must not overlap within a source")
        if not isinstance(data["images"], list) or len(data["images"]) > 256:
            raise ValueError("expected at most 256 images")
        images = []
        observations = set()
        for item in data["images"]:
            source_id = _identifier(item["source_id"], "source ID")
            window_id = _identifier(item["window_id"], "window ID")
            time = _time(item["time"])
            start, end = windows[source_id, window_id]
            if not start <= time < end:
                raise ValueError("image time must be within its declared half-open window")
            view = ViewSpec.from_json(item["view"])
            if not all(math.isfinite(v) for v in (view.yaw_deg, view.pitch_deg, view.roll_deg)) or (
                abs(view.pitch_deg) >= 89 or not 1 <= view.width <= 1920 or not 1 <= view.height <= 1920
            ):
                raise ValueError("cast view is outside the supported geometry or size")
            key = source_id, time, view.view_id
            if key in observations:
                raise ValueError("each source, display time and view may supply only one image")
            observations.add(key)
            file_value = item["file"]
            if not isinstance(file_value, str) or not file_value.strip():
                raise ValueError("image filename must be non-empty text")
            filename = Path(file_value)
            image_path = (root / filename).resolve()
            if filename.is_absolute() or not image_path.is_relative_to(root):
                raise ValueError("images must have paths relative to the manifest directory")
            background = item.get("background", False)
            if type(background) is not bool:
                raise ValueError("background must be a boolean")
            images.append(_Image(source_id, window_id, time, view, image_path, background))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid cast manifest: {exc}") from exc
    return tuple(images)


def _sightings(images, yunet_path: Path, sface_path: Path):
    # Both dependencies are local optional runtime components.
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ValueError("cast-candidates requires optional OpenCV with FaceDetectorYN and FaceRecognizerSF") from exc
    if not all(hasattr(cv2, name) for name in ("FaceDetectorYN", "FaceRecognizerSF")):
        raise ValueError("installed OpenCV lacks FaceDetectorYN or FaceRecognizerSF")
    if not yunet_path.is_file() or not sface_path.is_file():
        raise ValueError("both model paths must refer to local files")
    target = cv2.dnn.DNN_TARGET_CPU
    backend = cv2.dnn.DNN_BACKEND_OPENCV
    try:
        detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.85, 0.3, 100, backend, target)
        matcher = cv2.FaceRecognizerSF.create(str(sface_path), "", backend, target)
        for item in images:
            image = cv2.imdecode(np.frombuffer(_read_bounded(item.path, 6_000_000), np.uint8), cv2.IMREAD_COLOR)
            width, height = item.view.width, item.view.height
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"{item.path.name}: image size disagrees with the supplied view")
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
            for face_index, face in enumerate(() if faces is None else faces):
                x, y, w, h = (float(value) for value in face[:4])
                if not (w >= 24 and h >= 24 and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
                    continue
                yaw, pitch = item.view.direction_at_px(x + w / 2, y + h / 2)
                features = matcher.feature(matcher.alignCrop(image, face)).reshape(-1)
                yield FaceSighting(item.source_id, item.window_id, item.time, item.view.view_id,
                                   face_index, yaw, pitch, tuple(float(v) for v in features), item.background)
    except cv2.error as exc:
        raise ValueError("OpenCV could not load the local models or process a perspective image") from exc


def _public_evidence(sighting):
    return {
        "source_id": sighting.source_id, "window_id": sighting.window_id,
        "time": frac_str(sighting.time), "view_id": sighting.view_id, "face_index": sighting.face_index,
        "yaw_deg": sighting.yaw, "pitch_deg": sighting.pitch, "background": sighting.background,
    }


def run_cast_experiment(manifest: Path, yunet_path: Path, sface_path: Path, *, same_threshold, different_threshold):
    images = _manifest(manifest)
    face_images = set()

    def detected():
        for sighting in _sightings(images, yunet_path, sface_path):
            face_images.add((sighting.source_id, sighting.time, sighting.view_id))
            yield sighting

    report = rank_cast(detected() if images else (),
                       same_threshold=same_threshold, different_threshold=different_threshold)
    return {
        "schema_version": 1,
        "same_threshold": same_threshold,
        "different_threshold": different_threshold,
        "image_count": len(images),
        "images_with_usable_faces": len(face_images),
        "candidates": [
            {"candidate_id": index, "window_count": candidate.window_count,
             "evidence": [_public_evidence(item) for item in candidate.sightings]}
            for index, candidate in enumerate(report.candidates, 1)
        ],
        "unresolved": [_public_evidence(item) for item in report.unresolved],
    }
