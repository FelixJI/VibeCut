"""Dynamic sequences. v2 keeps the original sampling window, v3 separates shot selection and camera edits."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction

from vibecut.core.contracts import CameraPath, CameraView, ContractError, MediaSource, frac_str, parse_frac

GEOMETRY_REVISION = 1  # absolute Ry(yaw) Rx(pitch) Rz(roll), v360 rorder=ypr


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


_VIEW_FIELDS = {"yaw_deg", "pitch_deg", "roll_deg", "h_fov_deg"}


def _check_tracking(report):
    # A v1 track-subject report is diagnostic only. It must not act as a
    # second home for edit data which would vanish when the plan is saved.
    fields = {"algorithm", "asset_id", "mode", "needs_review", "short_shot", "safe_samples",
              "visible_samples", "unknown_samples", "max_angular_speed_deg_s",
              "max_angular_acceleration_deg_s2", "max_fov_speed_deg_s"}

    def flat(row, allowed):
        return (isinstance(row, dict) and row.keys() <= allowed
                and all(not isinstance(value, (dict, list)) for value in row.values()))

    _check(isinstance(report, dict), "tracking report must be an object")
    extra = {"seed_view", "seed_bbox", "observations"}
    _check(flat({k: v for k, v in report.items() if k not in extra}, fields), "invalid tracking diagnostics")
    if "seed_view" in report:
        _check(flat(report["seed_view"], _VIEW_FIELDS | {"view_id", "width", "height"}), "invalid tracking view")
    if "seed_bbox" in report:
        box = report["seed_bbox"]
        _check(isinstance(box, (list, tuple)) and len(box) == 4
               and all(type(x) in (int, float) for x in box), "invalid tracking box")
    rows = report.get("observations", [])
    _check(isinstance(rows, list) and all(flat(row, {"time", "yaw", "pitch", "confidence", "status"})
                                          for row in rows), "invalid tracking observations")


def _read_camera(data) -> CameraPath:
    required = {"schema_version", "keys"}
    _check(isinstance(data, dict) and required <= data.keys() <= required | {"provenance"}
           and type(data["schema_version"]) is int and isinstance(data["keys"], list),
           "unsupported or incomplete camera path")
    for key in data["keys"]:
        _check(isinstance(key, list) and len(key) == 2, "camera key needs a time and a view")
        view = key[1]
        _check(isinstance(view, dict) and view.keys() == _VIEW_FIELDS
               and all(type(v) in (int, float, str) for v in view.values()), "invalid camera view")
    return CameraPath.from_json(data)


@dataclass(frozen=True)
class BoundCameraPath:
    asset_id: str
    aspect: str
    camera: CameraPath
    cuts: tuple[Fraction, ...] = ()  # right-continuous jumps at existing keys
    geometry_revision: int = GEOMETRY_REVISION
    schema_version: int = 1

    def __post_init__(self):
        _check(type(self.schema_version) is int and self.schema_version in (1, 2), "unsupported bound camera schema")
        _check(type(self.geometry_revision) is int and self.geometry_revision == GEOMETRY_REVISION,
               "stale geometry revision")
        _check(self.aspect in ("16:9", "9:16"), "aspect must be 16:9 or 9:16")
        _check(isinstance(self.asset_id, str) and self.asset_id.strip(), "camera asset ID must be a nonblank string")
        _check(self.camera.provenance == ("user" if self.schema_version == 1 else "derived"), "camera provenance disagrees with bound path version")
        times = [t for t, _ in self.camera.keys]
        _check(all(isinstance(t, Fraction) and t >= 0 for t in times), "camera times must be nonnegative Fractions")
        _check(all(isinstance(t, Fraction) for t in self.cuts), "cut times must be Fractions")
        _check(tuple(sorted(set(self.cuts))) == self.cuts, "cuts must be strictly increasing")
        cut_keys = set(times[1:])
        _check(all(t in cut_keys for t in self.cuts), "cut must name a camera key after the first")
        for _, view in self.camera.keys:
            _check(all(math.isfinite(v) for v in (view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg)), "camera values must be finite")
            _check(-90 <= view.pitch_deg <= 90, "pitch must be in [-90,90]")
            _check(0 < view.h_fov_deg < 180, "horizontal FOV must be in (0,180)")

    def evaluate(self, source_rel: Fraction) -> CameraView:
        """Shared preview/final evaluator; shortest yaw/roll arcs, explicit cuts."""
        keys = self.camera.keys
        _check(keys[0][0] <= source_rel <= keys[-1][0], "camera does not cover requested source time")
        index = bisect_right(keys, source_rel, key=lambda key: key[0])
        if index == len(keys):
            return keys[-1][1]
        ta, a = keys[index - 1]
        tb, b = keys[index]
        cut_index = bisect_left(self.cuts, tb)
        if cut_index < len(self.cuts) and self.cuts[cut_index] == tb:
            return a
        f = float((source_rel - ta) / (tb - ta))
        arc = lambda x, y: x + ((y - x + 180) % 360 - 180) * f
        return CameraView(arc(a.yaw_deg, b.yaw_deg), a.pitch_deg + (b.pitch_deg - a.pitch_deg) * f,
                          arc(a.roll_deg, b.roll_deg), a.h_fov_deg + (b.h_fov_deg - a.h_fov_deg) * f)

    def to_json(self):
        return {"schema_version": self.schema_version, "geometry_revision": self.geometry_revision, "asset_id": self.asset_id,
                "aspect": self.aspect, "camera": self.camera.to_json(), "cuts": [frac_str(t) for t in self.cuts]}

    @classmethod
    def from_json(cls, d):
        required = {"schema_version", "geometry_revision", "asset_id", "aspect", "camera"}
        _check(isinstance(d, dict) and required <= d.keys() <= required | {"cuts"},
               "unsupported or incomplete camera binding")
        cuts = d.get("cuts", [])
        _check(isinstance(cuts, list), "camera cuts must be a list of times")
        return cls(d["asset_id"], d["aspect"], _read_camera(d["camera"]),
                   tuple(parse_frac(t) for t in cuts), d["geometry_revision"], d["schema_version"])


@dataclass(frozen=True)
class SequenceClip:
    source_id: str
    cut_in_rel: Fraction
    cut_out_rel: Fraction
    path: BoundCameraPath
    # Only a cropped shot needs its pre-edit video sampling window. The
    # active cut still defines the audio window, camera times and duration.
    sampling_window: tuple[Fraction, Fraction] | None = None
    # A manual camera can now override an automatic shot without
    # switching the original frame clock or waiving final confirmation.
    redirected_auto: bool = False
    # An endpoint added only for playback must not become a locked key
    # when the user adds another key in a later edit.
    held_edges: tuple[bool, bool] = (False, False)

    @property
    def explicit_keys(self) -> tuple[tuple[Fraction, CameraView], ...]:
        left, right = self.held_edges
        keys = self.path.camera.keys
        return keys[int(left):len(keys) - int(right)]

    @property
    def selected_automatically(self) -> bool:
        return self.redirected_auto or self.path.camera.provenance == "derived"

    @property
    def duration_rel(self):
        return self.cut_out_rel - self.cut_in_rel

    def __post_init__(self):
        _check(isinstance(self.cut_in_rel, Fraction) and isinstance(self.cut_out_rel, Fraction), "clip times must be Fractions")
        _check(0 <= self.cut_in_rel < self.cut_out_rel, "invalid clip window")
        _check(isinstance(self.source_id, str) and self.source_id.strip() and self.path.asset_id == self.source_id,
               "camera asset binding mismatch")
        _check(self.path.camera.keys[0][0] <= self.cut_in_rel and self.path.camera.keys[-1][0] >= self.cut_out_rel,
               "camera must cover entire clip window")
        _check(type(self.redirected_auto) is bool
               and (not self.redirected_auto or self.path.camera.provenance == "user"),
               "a redirected automatic shot needs a manual camera")
        edges = self.held_edges
        _check(isinstance(edges, tuple) and len(edges) == 2 and all(type(v) is bool for v in edges),
               "invalid camera holds")
        if any(edges):
            keys = self.path.camera.keys
            _check(self.path.camera.provenance == "user" and len(keys) > sum(edges),
                   "camera holds require explicit keys on a manual camera")
            if self.sampling_window is not None:
                _check(isinstance(self.sampling_window, tuple) and len(self.sampling_window) == 2,
                       "camera hold needs a valid window")
            start, end = self.sampling_window or (self.cut_in_rel, self.cut_out_rel)
            if edges[0]:
                _check(keys[0] == (start, keys[1][1]) and keys[1][0] not in self.path.cuts,
                       "invalid leading hold")
            if edges[1]:
                _check(keys[-1] == (end, keys[-2][1]) and end not in self.path.cuts,
                       "invalid trailing hold")
        if self.sampling_window is not None:
            bounds = self.sampling_window
            _check(isinstance(bounds, tuple) and len(bounds) == 2 and all(isinstance(t, Fraction) for t in bounds),
                   "sampling window needs two Fraction times")
            _check(self.path.camera.keys[0][0] <= bounds[0] <= self.cut_in_rel
                   and self.cut_out_rel <= bounds[1] <= self.path.camera.keys[-1][0]
                   and bounds != (self.cut_in_rel, self.cut_out_rel),
                   "sampling window must enclose the edited shot within its camera path")

    def to_json(self, *, include_selection=False):
        row = {"source_id": self.source_id, "cut_in_rel": frac_str(self.cut_in_rel),
               "cut_out_rel": frac_str(self.cut_out_rel), "path": self.path.to_json()}
        if self.sampling_window is not None:
            row["sampling_window"] = [frac_str(t) for t in self.sampling_window]
        if include_selection or self.redirected_auto or any(self.held_edges):
            row["selection_origin"] = "derived" if self.selected_automatically else "user"
            row["held_edges"] = list(self.held_edges)
        return row

    @classmethod
    def from_json(cls, d):
        window = None
        if d.get("sampling_window") is not None:
            raw = d["sampling_window"]
            _check(isinstance(raw, list) and len(raw) == 2 and all(isinstance(t, str) for t in raw),
                   "sampling window needs two rational times")
            window = (parse_frac(raw[0]), parse_frac(raw[1]))
        path = BoundCameraPath.from_json(d["path"])
        edges = d.get("held_edges", [False, False])
        _check(isinstance(edges, list), "missing camera holds")
        origin = d.get("selection_origin", path.camera.provenance)
        _check(origin in ("user", "derived") and (origin == "derived" or path.camera.provenance == "user"),
               "invalid shot selection origin")
        return cls(d["source_id"], parse_frac(d["cut_in_rel"]), parse_frac(d["cut_out_rel"]),
                   path, window, origin != path.camera.provenance, tuple(edges))


def sequence_version(clips: tuple[SequenceClip, ...]) -> int:
    if any(c.redirected_auto or any(c.held_edges) for c in clips):
        return 3
    return 2 if any(clip.sampling_window is not None for clip in clips) else 1


@dataclass(frozen=True)
class SequencePlan:
    clips: tuple[SequenceClip, ...]
    project_fps: Fraction
    aspect: str = "16:9"
    audio: bool = True  # silence is inserted for every missing/disabled source track
    schema_version: int = 1

    def __post_init__(self):
        _check(type(self.schema_version) is int and self.schema_version == sequence_version(self.clips),
               "unsupported sequence schema or missing shot edits")
        _check(isinstance(self.audio, bool), "audio must be a boolean")
        _check(bool(self.clips), "sequence needs clips")
        _check(isinstance(self.project_fps, Fraction) and self.project_fps > 0, "sequence fps must be a positive Fraction")
        _check(self.aspect in ("16:9", "9:16"), "unsupported aspect")
        _check(all(c.path.aspect == self.aspect for c in self.clips), "each aspect needs its own bound path")
        _check(all((c.duration_rel * self.project_fps).denominator == 1 for c in self.clips),
               "clip durations must contain whole output frames")
        for clip in self.clips:
            if clip.sampling_window is not None:
                start, end = clip.sampling_window
                _check(((clip.cut_in_rel - start) * self.project_fps).denominator == 1
                       and ((end - clip.cut_out_rel) * self.project_fps).denominator == 1,
                       "shot trims must contain whole output frames")

    @property
    def duration_rel(self):
        return sum((c.duration_rel for c in self.clips), Fraction(0))

    def validate_sources(self, sources: dict[str, MediaSource]):
        for clip in self.clips:
            _check(clip.source_id in sources, "sequence source missing")
            src = sources[clip.source_id]
            _check(not src.vfr and bool(src.video.nb_frames), "source needs verified CFR packet count")
            duration = Fraction(src.video.nb_frames) / src.video.fps
            _check(clip.cut_out_rel <= duration, "clip exceeds source range")
            # A retained output tick may be holding an earlier picture from
            # the original shot, but an empty original window has no picture.
            left, right = clip.sampling_window or (clip.cut_in_rel, clip.cut_out_rel)
            _check(math.ceil(left * src.video.fps) < right * src.video.fps,
                   "no displayed source frame inside the original shot")
            _check(clip.path.camera.keys[-1][0] <= duration, "camera key exceeds source range")

    def to_json(self):
        clips = [c.to_json(include_selection=self.schema_version == 3) for c in self.clips]
        if self.schema_version >= 2:
            # Missing information must not look like a deliberately untrimmed shot.
            for row in clips:
                row.setdefault("sampling_window", None)
        return {"schema_version": self.schema_version, "clips": clips, "project_fps": frac_str(self.project_fps),
                "aspect": self.aspect, "audio": self.audio}

    @classmethod
    def from_json(cls, d):
        _check(isinstance(d, dict) and isinstance(d.get("clips"), list), "sequence clips must be a list")
        required = {"schema_version", "clips", "project_fps", "aspect"}
        fields = {"source_id", "cut_in_rel", "cut_out_rel", "path"}
        if d.get("schema_version") in (2, 3):
            _check(set(d) == required | {"audio"}, "unsupported or incomplete edited sequence")
            fields.add("sampling_window")
            if d["schema_version"] == 3:
                fields.update(("selection_origin", "held_edges"))
        else:
            # v1 allows the optional track-subject report and defaults audio
            # to True. A misplaced or renamed frame edit must not disappear.
            _check(required <= set(d) <= required | {"audio", "tracking"},
                   "unsupported or incomplete legacy sequence")
            if "tracking" in d:
                _check_tracking(d["tracking"])
        _check(all(isinstance(c, dict) and set(c) == fields for c in d["clips"]),
               "unsupported or incomplete sequence shot")
        try:
            return cls(tuple(SequenceClip.from_json(c) for c in d["clips"]), parse_frac(d["project_fps"]),
                       d["aspect"], d.get("audio", True), d["schema_version"])
        except OverflowError as exc:
            raise ContractError("sequence time or camera value out of range") from exc
