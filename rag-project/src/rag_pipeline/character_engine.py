"""Photorealistic face/body character rig extraction & 60fps audio-viseme lip-sync analyzer."""

from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import Delaunay

RIG_VERSION = 3

# MediaPipe 478-point FaceMesh indices grouped by anatomical deformation role
OUTER_LIP_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]
INNER_LIP_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
INNER_LIP_LOWER = [308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]

UPPER_LIP_MESH = [185, 40, 39, 37, 0, 267, 269, 270, 409, 191, 80, 81, 82, 13, 312, 311, 310, 415]
LOWER_LIP_MESH = [146, 91, 181, 84, 17, 314, 405, 321, 375, 95, 88, 178, 87, 14, 317, 402, 318, 324]
PHILTRUM_BRIDGE = [164, 167, 393]
CHIN_BEARD_BRIDGE = [18, 200, 199, 175]
LEFT_CORNER_INDICES = [61, 78]
RIGHT_CORNER_INDICES = [291, 308]

CHIN_JAW_HIGH = [152, 148, 176, 377, 400, 149, 378]
CHIN_JAW_LOW = [150, 379, 136, 365]
CHEEK_LEFT = [50, 205, 207, 187, 212]
CHEEK_RIGHT = [280, 425, 427, 411, 432]

LEFT_EYE_UPPER = [160, 159, 158, 157]
LEFT_EYE_LOWER = [144, 145, 153, 154]
RIGHT_EYE_UPPER = [385, 386, 387, 388]
RIGHT_EYE_LOWER = [374, 373, 380, 381]

LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [336, 296, 334, 293, 300]

HEAD_CONTOUR_ANCHORS = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    33, 133, 362, 263, 1, 2, 98, 327, 168, 6,
]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _detect_landmarks_mediapipe(image_path: Path, model_path: Path) -> np.ndarray | None:
    """Run MediaPipe FaceLandmarker on image_path and return (478, 2) pixel coordinates."""
    if not model_path.is_file():
        return None
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options
    except ImportError:
        return None

    with Image.open(image_path) as pil_img:
        width, height = pil_img.size

    opts = vision.FaceLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        output_face_blendshapes=False,
    )
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        mp_img = mp.Image.create_from_file(str(image_path))
        result = detector.detect(mp_img)
    if not result.face_landmarks:
        return None
    lms = result.face_landmarks[0]
    return np.array([[lm.x * width, lm.y * height] for lm in lms], dtype=np.float32)


def _sample_lip_and_bg_palette(image_path: Path, coords: np.ndarray | None) -> tuple[dict[str, str], str]:
    """Sample lip cavity shades and portrait border background color."""
    try:
        arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        bg_rgb = np.median(np.array([arr[4, 4], arr[4, w - 5], arr[4, w // 2]]), axis=0).astype(int)
        bg_hex = f"#{bg_rgb[0]:02x}{bg_rgb[1]:02x}{bg_rgb[2]:02x}"

        if coords is not None and len(coords) >= 18:
            pts = coords[[13, 14, 17]].astype(int)
            xs = np.clip(pts[:, 0], 0, w - 1)
            ys = np.clip(pts[:, 1], 0, h - 1)
            lip_rgb = arr[ys, xs].mean(axis=0)
            cavity = np.clip(lip_rgb * np.array([0.25, 0.16, 0.16]), 10, 62).astype(int)
            shadow = np.clip(lip_rgb * np.array([0.52, 0.38, 0.38]), 24, 110).astype(int)
            palette = {
                "cavity": f"#{cavity[0]:02x}{cavity[1]:02x}{cavity[2]:02x}",
                "shadow": f"#{shadow[0]:02x}{shadow[1]:02x}{shadow[2]:02x}",
                "teeth": "#ece7de",
            }
        else:
            palette = {"cavity": "#2a1214", "shadow": "#582b2e", "teeth": "#ece7de"}
        return palette, bg_hex
    except Exception:  # noqa: BLE001
        return {"cavity": "#2a1214", "shadow": "#582b2e", "teeth": "#ece7de"}, "#fefefe"


def _add_body_rig_points(
    points: list[list[float]],
    roles: list[dict[str, Any]],
    *,
    cx: float,
    chin_y: float,
    face_w: float,
    width: int,
    height: int,
) -> None:
    """Add neck, collar, shoulder, and torso vertices so upper body moves naturally with speech."""

    def push(px: float, py: float, role: str, weight: float) -> None:
        points.append([
            round(float(np.clip(px, 2.0, width - 2.0)), 2),
            round(float(np.clip(py, 2.0, height - 2.0)), 2),
        ])
        roles.append({"role": role, "weight": weight, "pair": -1})

    neck_y = min(height * 0.86, chin_y + face_w * 0.22)
    collar_y = min(height * 0.90, neck_y + face_w * 0.24)
    shoulder_y = min(height * 0.94, collar_y + face_w * 0.32)
    chest_y = min(height * 0.96, height * 0.84)

    # Neck/collar row
    push(cx - face_w * 0.42, neck_y, "neck", 0.65)
    push(cx, neck_y, "neck", 0.72)
    push(cx + face_w * 0.42, neck_y, "neck", 0.65)

    # Left & Right shoulders + outer trapezius slope
    push(cx - face_w * 1.18, shoulder_y + 10.0, "shoulder_l", 0.92)
    push(cx - face_w * 0.82, collar_y, "shoulder_l", 1.0)
    push(cx - face_w * 0.48, collar_y + 8.0, "torso", 0.8)
    push(cx, collar_y + 12.0, "torso", 0.72)
    push(cx + face_w * 0.48, collar_y + 8.0, "torso", 0.8)
    push(cx + face_w * 0.82, collar_y, "shoulder_r", 1.0)
    push(cx + face_w * 1.18, shoulder_y + 10.0, "shoulder_r", 0.92)

    # Mid-chest breathing anchors
    if chest_y > shoulder_y + 18.0:
        push(cx - face_w * 0.9, chest_y, "torso", 0.62)
        push(cx - face_w * 0.32, chest_y, "torso", 0.72)
        push(cx + face_w * 0.32, chest_y, "torso", 0.72)
        push(cx + face_w * 0.9, chest_y, "torso", 0.62)


def _fallback_portrait_rig(image_path: Path, width: int, height: int) -> dict[str, Any]:
    """Generate a proportional portrait + upper-body rig when FaceLandmarker is unavailable."""
    cx, cy = width * 0.5, height * 0.42
    eye_y = height * 0.31
    eye_dx = width * 0.11
    mouth_y = height * 0.45
    mouth_w = width * 0.065
    face_w = width * 0.44
    chin_y = height * 0.56

    points: list[list[float]] = []
    roles: list[dict[str, Any]] = []

    def add_pt(x: float, y: float, role: str, weight: float = 0.0, pair_idx: int = -1) -> int:
        idx = len(points)
        points.append([round(float(x), 2), round(float(y), 2)])
        roles.append({"role": role, "weight": weight, "pair": pair_idx})
        return idx

    # Frame perimeter anchors
    for fx in (0.0, 0.25, 0.5, 0.75, 1.0):
        for fy in (0.0, 1.0):
            add_pt(fx * width, fy * height, "fixed")
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.0, 1.0):
            add_pt(fx * width, fy * height, "fixed")

    # Head/ear stability pins
    add_pt(cx, height * 0.22, "head_upper", 0.6)
    add_pt(cx, height * 0.38, "head_mid", 0.4)
    add_pt(cx - face_w * 0.55, cy, "head_mid", 0.5)
    add_pt(cx + face_w * 0.55, cy, "head_mid", 0.5)

    lc = add_pt(cx - mouth_w, mouth_y, "corner_l", 1.0)
    rc = add_pt(cx + mouth_w, mouth_y, "corner_r", 1.0)
    ul_idxs = [
        add_pt(cx - mouth_w * 0.5, mouth_y - 3, "upper_lip", 0.75),
        add_pt(cx, mouth_y - 4, "upper_lip", 1.0),
        add_pt(cx + mouth_w * 0.5, mouth_y - 3, "upper_lip", 0.75),
    ]
    ll_idxs = [
        add_pt(cx - mouth_w * 0.5, mouth_y + 4, "lower_lip", 0.8),
        add_pt(cx, mouth_y + 5, "lower_lip", 1.0),
        add_pt(cx + mouth_w * 0.5, mouth_y + 4, "lower_lip", 0.8),
    ]
    inner_u = [lc, *ul_idxs, rc]
    inner_l = [rc, *reversed(ll_idxs), lc]

    jaw_pts = [
        add_pt(cx - mouth_w * 0.8, mouth_y + height * 0.08, "jaw", 0.68),
        add_pt(cx, chin_y, "jaw", 0.85),
        add_pt(cx + mouth_w * 0.8, mouth_y + height * 0.08, "jaw", 0.68),
    ]
    l_brow = [add_pt(cx - eye_dx, eye_y - 16, "brow_l", 0.9)]
    r_brow = [add_pt(cx + eye_dx, eye_y - 16, "brow_r", 0.9)]

    _add_body_rig_points(
        points,
        roles,
        cx=cx,
        chin_y=chin_y,
        face_w=face_w,
        width=width,
        height=height,
    )

    palette, bg_hex = _sample_lip_and_bg_palette(image_path, None)
    tri = Delaunay(np.array(points, dtype=np.float32))
    return {
        "rig_version": RIG_VERSION,
        "width": width,
        "height": height,
        "bg_color": bg_hex,
        "landmark_source": "proportional_fallback",
        "face_center": [round(cx, 2), round(cy, 2)],
        "mouth_center": [round(cx, 2), round(mouth_y, 2)],
        "mouth_width": round(mouth_w * 2.0, 2),
        "lip_thickness": 10.0,
        "points": points,
        "roles": roles,
        "triangles": tri.simplices.tolist(),
        "inner_upper": inner_u,
        "inner_lower": inner_l,
        "outer_lip": [lc, *ul_idxs, rc, *reversed(ll_idxs)],
        "eye_pairs": [],
        "brow_l": l_brow,
        "brow_r": r_brow,
        "jaw_ref": jaw_pts,
        "lip_palette": palette,
    }


def extract_face_rig(image_path: Path, face_model_path: Path) -> dict[str, Any]:
    """Build a Delaunay face + upper-body mesh rig with per-vertex animation roles."""
    with Image.open(image_path) as img:
        width, height = img.size

    coords = _detect_landmarks_mediapipe(image_path, face_model_path)
    if coords is None or len(coords) < 468:
        return _fallback_portrait_rig(image_path, width, height)

    points: list[list[float]] = []
    roles: list[dict[str, Any]] = []
    index_map: dict[int, int] = {}

    def register_mp(mp_idx: int, role: str, weight: float = 0.0, pair_mp_idx: int | None = None) -> int:
        if mp_idx in index_map:
            existing = index_map[mp_idx]
            if roles[existing]["role"] in {"fixed", "head_mid"} and role not in {"fixed", "head_mid"}:
                roles[existing] = {"role": role, "weight": weight, "pair": -1, "_pair_mp": pair_mp_idx}
            return existing
        pt_idx = len(points)
        x, y = coords[mp_idx]
        points.append([round(float(x), 2), round(float(y), 2)])
        roles.append({"role": role, "weight": weight, "pair": -1, "_pair_mp": pair_mp_idx})
        index_map[mp_idx] = pt_idx
        return pt_idx

    # Outer boundary frame stays pinned cleanly to viewport edges
    for fx in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        for fy in (0.0, 1.0):
            points.append([round(fx * width, 2), round(fy * height, 2)])
            roles.append({"role": "fixed", "weight": 0.0, "pair": -1})
    for fy in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
        for fx in (0.0, 1.0):
            points.append([round(fx * width, 2), round(fy * height, 2)])
            roles.append({"role": "fixed", "weight": 0.0, "pair": -1})

    # Head contour & nose stability anchors
    for idx in HEAD_CONTOUR_ANCHORS:
        register_mp(idx, "head_mid", 0.45)

    # Eyes (lower lids anchored to head; upper lids deform downward during natural blinks)
    for u_idx, l_idx in zip(LEFT_EYE_UPPER, LEFT_EYE_LOWER):
        register_mp(l_idx, "head_mid", 0.35)
        register_mp(u_idx, "eye_upper_l", 1.0, pair_mp_idx=l_idx)
    for u_idx, l_idx in zip(RIGHT_EYE_UPPER, RIGHT_EYE_LOWER):
        register_mp(l_idx, "head_mid", 0.35)
        register_mp(u_idx, "eye_upper_r", 1.0, pair_mp_idx=l_idx)

    # Eyebrows
    brow_l_pts = [register_mp(idx, "brow_l", 1.0) for idx in LEFT_BROW]
    brow_r_pts = [register_mp(idx, "brow_r", 1.0) for idx in RIGHT_BROW]

    # Cheeks
    for idx in CHEEK_LEFT:
        register_mp(idx, "cheek_l", 0.75)
    for idx in CHEEK_RIGHT:
        register_mp(idx, "cheek_r", 0.75)

    # Jaw/chin follow-through + beard bridge
    for idx in CHIN_JAW_HIGH:
        register_mp(idx, "jaw", 0.78)
    for idx in CHIN_JAW_LOW:
        register_mp(idx, "jaw", 0.48)
    for idx in CHIN_BEARD_BRIDGE:
        register_mp(idx, "jaw", 0.84)

    # Subtle philtrum follow above upper lip
    for idx in PHILTRUM_BRIDGE:
        register_mp(idx, "philtrum", 0.38)

    # Mouth corners & upper/lower lips
    for idx in LEFT_CORNER_INDICES:
        register_mp(idx, "corner_l", 1.0)
    for idx in RIGHT_CORNER_INDICES:
        register_mp(idx, "corner_r", 1.0)

    mouth_cx = float((coords[61][0] + coords[291][0]) * 0.5)
    mouth_cy = float((coords[13][1] + coords[14][1]) * 0.5)
    mouth_half_w = max(12.0, abs(float(coords[291][0]) - float(coords[61][0])) * 0.5)

    for idx in UPPER_LIP_MESH:
        dist_ratio = 1.0 - min(0.85, abs(float(coords[idx][0]) - mouth_cx) / (mouth_half_w * 1.15))
        register_mp(idx, "upper_lip", round(0.5 + 0.5 * dist_ratio, 3))
    for idx in LOWER_LIP_MESH:
        dist_ratio = 1.0 - min(0.85, abs(float(coords[idx][0]) - mouth_cx) / (mouth_half_w * 1.15))
        register_mp(idx, "lower_lip", round(0.55 + 0.45 * dist_ratio, 3))

    # Cleanly separate aligned inner upper vs inner lower lip pairs vertically (>= 1.8px)
    # so Delaunay triangulation strictly traces outer_upper -> inner_upper -> seam -> inner_lower -> outer_lower
    # without creating cross-lip bridge triangles when the mouth opens.
    aligned_pairs = list(zip(INNER_LIP_UPPER[1:-1], reversed(INNER_LIP_LOWER[1:-1])))
    for up_mp, lo_mp in aligned_pairs:
        if up_mp in index_map and lo_mp in index_map:
            ui = index_map[up_mp]
            li = index_map[lo_mp]
            ux, uy = points[ui]
            lx, ly = points[li]
            if uy > ly - 1.8:
                mid_y = (uy + ly) * 0.5
                points[ui][1] = round(mid_y - 0.9, 2)
                points[li][1] = round(mid_y + 0.9, 2)
            # Align inner-pair X slightly closer only if nearly identical so slit triangles stay clean
            if abs(ux - lx) < 0.05:
                points[li][0] = round(lx + 0.05, 2)

    # Upper-body neck, collar, shoulders & torso mesh
    chin_y = float(coords[152][1])
    face_w = max(80.0, abs(float(coords[454][0]) - float(coords[234][0])))
    _add_body_rig_points(
        points,
        roles,
        cx=mouth_cx,
        chin_y=chin_y,
        face_w=face_w,
        width=width,
        height=height,
    )

    eye_pairs: list[list[int]] = []
    for i, role_obj in enumerate(roles):
        pair_mp = role_obj.pop("_pair_mp", None)
        if pair_mp is not None and pair_mp in index_map:
            pair_pt = index_map[pair_mp]
            role_obj["pair"] = pair_pt
            eye_pairs.append([i, pair_pt])

    pts_arr = np.array(points, dtype=np.float32)
    tri = Delaunay(pts_arr)

    lip_thickness = max(6.0, abs(float(coords[17][1]) - float(coords[0][1])) * 0.45)
    face_center = [
        round(float((coords[168][0] + coords[1][0]) * 0.5), 2),
        round(float((coords[168][1] + coords[1][1]) * 0.5), 2),
    ]
    palette, bg_hex = _sample_lip_and_bg_palette(image_path, coords)

    return {
        "rig_version": RIG_VERSION,
        "width": width,
        "height": height,
        "bg_color": bg_hex,
        "landmark_source": "mediapipe_face_landmarker",
        "face_center": face_center,
        "mouth_center": [round(mouth_cx, 2), round(mouth_cy, 2)],
        "mouth_width": round(mouth_half_w * 2.0, 2),
        "lip_thickness": round(float(lip_thickness), 2),
        "points": points,
        "roles": roles,
        "triangles": tri.simplices.tolist(),
        "inner_upper": [index_map[idx] for idx in INNER_LIP_UPPER],
        "inner_lower": [index_map[idx] for idx in INNER_LIP_LOWER],
        "outer_lip": [index_map[idx] for idx in OUTER_LIP_INDICES],
        "eye_pairs": eye_pairs,
        "brow_l": brow_l_pts,
        "brow_r": brow_r_pts,
        "jaw_ref": [index_map[idx] for idx in CHIN_JAW_HIGH if idx in index_map],
        "lip_palette": palette,
    }


def extract_viseme_timeline_from_wav(
    wav_bytes: bytes,
    *,
    fps: int = 60,
    max_frames: int = 18000,
) -> dict[str, Any]:
    """Compute crisp 60fps spectral viseme + gesture tracks from WAV audio.

    Each frame is: [jawOpen, mouthWide, pucker, fricative, browEmphasis, torsoGesture].
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError):
        return {"fps": fps, "duration_ms": 0, "visemes": []}

    if not raw or framerate <= 0 or sampwidth != 2:
        return {"fps": fps, "duration_ms": 0, "visemes": []}

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if nchannels > 1:
        samples = samples.reshape(-1, nchannels).mean(axis=1)
    samples /= 32768.0

    duration_ms = int(round((len(samples) / framerate) * 1000.0))
    hop = max(1, int(round(framerate / fps)))
    # Compact ~26ms window gives sharper syllable closures & clearer lip articulation
    win_len = max(hop * 2, int(round(framerate * 0.026)))
    window = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / framerate)

    low_mask = (freqs >= 140.0) & (freqs <= 780.0)
    mid_mask = (freqs > 780.0) & (freqs <= 2400.0)
    high_mask = (freqs > 2400.0) & (freqs <= 7500.0)

    rms_vals: list[float] = []
    low_vals: list[float] = []
    mid_vals: list[float] = []
    high_vals: list[float] = []

    total_steps = min(max_frames, max(1, int(math.ceil(len(samples) / hop))))
    for step in range(total_steps):
        center = step * hop
        start = max(0, center - win_len // 2)
        chunk = samples[start : start + win_len]
        if len(chunk) < win_len:
            chunk = np.pad(chunk, (0, win_len - len(chunk)))

        rms = float(np.sqrt(np.mean(chunk * chunk)))
        spec = np.abs(np.fft.rfft(chunk * window))
        low_e = float(np.sqrt(np.mean(spec[low_mask] ** 2))) if np.any(low_mask) else 0.0
        mid_e = float(np.sqrt(np.mean(spec[mid_mask] ** 2))) if np.any(mid_mask) else 0.0
        high_e = float(np.sqrt(np.mean(spec[high_mask] ** 2))) if np.any(high_mask) else 0.0

        rms_vals.append(rms)
        low_vals.append(low_e)
        mid_vals.append(mid_e)
        high_vals.append(high_e)

    rms_arr = np.asarray(rms_vals, dtype=np.float32)
    active = rms_arr[rms_arr > 0.008]
    ref_rms = float(np.percentile(active, 88)) if active.size >= 4 else max(float(rms_arr.max()), 0.05)
    ref_rms = max(ref_rms, 0.022)

    frames: list[list[float]] = []
    prev_jaw = 0.0
    prev_wide = 0.0
    prev_puck = 0.0
    prev_fric = 0.0
    prev_brow = 0.0
    prev_body = 0.0
    prev_norm = 0.0

    for i in range(total_steps):
        raw_norm = rms_arr[i] / ref_rms
        # Crisper valley closure keeps lips parting/closing distinctly per syllable
        gated = 0.0 if raw_norm < 0.085 else min(1.0, (raw_norm - 0.085) / 0.78)

        total_spec = low_vals[i] + mid_vals[i] + high_vals[i] + 1e-6
        low_ratio = low_vals[i] / total_spec
        mid_ratio = mid_vals[i] / total_spec
        high_ratio = high_vals[i] / total_spec

        target_jaw = _clamp01((gated ** 0.65) * (0.82 + 0.52 * low_ratio))
        target_wide = _clamp01(gated * (mid_ratio * 2.25))
        target_puck = _clamp01(gated * max(0.0, (low_ratio - mid_ratio * 0.65) * 1.75))
        target_fric = _clamp01(gated * (high_ratio * 2.8))
        if target_fric > 0.45:
            target_jaw *= 0.65

        onset = max(0.0, gated - prev_norm)
        target_brow = _clamp01(onset * 2.0 + gated * 0.30)
        target_body = _clamp01(0.28 + gated * 0.55 + onset * 0.9) if gated > 0.05 else 0.12

        # Crisp frame-accurate response (JS CharacterAnimator handles 60fps smoothing)
        a_jaw = 0.86 if target_jaw > prev_jaw else 0.72
        prev_jaw = prev_jaw + a_jaw * (target_jaw - prev_jaw)
        prev_wide = prev_wide + 0.72 * (target_wide - prev_wide)
        prev_puck = prev_puck + 0.72 * (target_puck - prev_puck)
        prev_fric = prev_fric + 0.74 * (target_fric - prev_fric)
        prev_brow = prev_brow + 0.25 * (target_brow - prev_brow)
        prev_body = prev_body + 0.09 * (target_body - prev_body)
        prev_norm = gated

        frames.append([
            round(prev_jaw, 3),
            round(prev_wide, 3),
            round(prev_puck, 3),
            round(prev_fric, 3),
            round(prev_brow, 3),
            round(prev_body, 3),
        ])

    return {
        "fps": fps,
        "duration_ms": duration_ms,
        "visemes": frames,
    }


def estimate_visemes_from_text(text: str, duration_ms: int = 3000, fps: int = 60) -> dict[str, Any]:
    """Text-to-viseme fallback envelope when audio codec is compressed MP3."""
    clean = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not clean:
        return {"fps": fps, "duration_ms": 0, "visemes": []}
    total_frames = max(1, int(round((duration_ms / 1000.0) * fps)))
    chars = list(clean)
    frames: list[list[float]] = []
    for f in range(total_frames):
        idx = min(len(chars) - 1, int((f / total_frames) * len(chars)))
        ch = chars[idx]
        if ch in " aeiou":
            if ch == " ":
                frames.append([0.04, 0.05, 0.0, 0.0, 0.1, 0.25])
            elif ch in "ou":
                frames.append([0.74, 0.05, 0.74, 0.05, 0.26, 0.55])
            elif ch in "ei":
                frames.append([0.62, 0.78, 0.05, 0.14, 0.30, 0.6])
            else:
                frames.append([0.90, 0.35, 0.1, 0.05, 0.34, 0.65])
        elif ch in "mbp":
            frames.append([0.0, 0.0, 0.24, 0.0, 0.15, 0.4])
        elif ch in "fvsz":
            frames.append([0.32, 0.38, 0.05, 0.68, 0.2, 0.45])
        elif ch in ".,!?;:":
            frames.append([0.0, 0.0, 0.0, 0.0, 0.05, 0.18])
        else:
            frames.append([0.42, 0.28, 0.16, 0.2, 0.22, 0.48])
    return {"fps": fps, "duration_ms": duration_ms, "visemes": frames}


@dataclass(slots=True)
class CharacterProfile:
    id: str
    name: str
    role: str
    image_filename: str
    default_gender: str = "men"
    default_tone: str = "professional"
    builtin: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_url"] = f"/static/characters/{self.image_filename}"
        return data


class CharacterManager:
    """Manages built-in ('Ramakant') and user-uploaded photo characters + cached rigs."""

    def __init__(
        self,
        *,
        characters_dir: Path | str = "static/characters",
        face_model_path: Path | str = "models/face/face_landmarker.task",
    ) -> None:
        self.characters_dir = Path(characters_dir)
        self.face_model_path = Path(face_model_path)
        self.characters_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._rig_cache: dict[str, dict[str, Any]] = {}
        self._profiles: dict[str, CharacterProfile] = {}
        self._load_catalog()

    def _catalog_path(self) -> Path:
        return self.characters_dir / "characters.json"

    def _load_catalog(self) -> None:
        with self._lock:
            self._profiles.clear()
            if (self.characters_dir / "ramakant.jpg").is_file():
                self._profiles["ramakant"] = CharacterProfile(
                    id="ramakant",
                    name="Ramakant",
                    role="AI Document Advisor · Male Voice",
                    image_filename="ramakant.jpg",
                    default_gender="men",
                    default_tone="professional",
                    builtin=True,
                )
            catalog_file = self._catalog_path()
            if catalog_file.is_file():
                try:
                    raw = json.loads(catalog_file.read_text(encoding="utf-8"))
                    for item in raw:
                        cid = str(item.get("id", "")).strip()
                        img_name = str(item.get("image_filename", "")).strip()
                        if not cid or not (self.characters_dir / img_name).is_file():
                            continue
                        self._profiles[cid] = CharacterProfile(
                            id=cid,
                            name=str(item.get("name") or cid.title()),
                            role=str(item.get("role") or "Custom Portrait Character"),
                            image_filename=img_name,
                            default_gender=str(item.get("default_gender") or "men"),
                            default_tone=str(item.get("default_tone") or "professional"),
                            builtin=bool(item.get("builtin", cid == "ramakant")),
                        )
                except (OSError, json.JSONDecodeError):
                    pass

    def _save_catalog(self) -> None:
        payload = [asdict(p) for p in self._profiles.values()]
        self._catalog_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_characters(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(
                self._profiles.values(),
                key=lambda p: (0 if p.id == "ramakant" else 1, p.name.lower()),
            )
            return [p.to_dict() for p in ordered]

    def get_character(self, char_id: str) -> CharacterProfile | None:
        with self._lock:
            return self._profiles.get(char_id)

    def get_rig(self, char_id: str) -> dict[str, Any]:
        with self._lock:
            if char_id in self._rig_cache:
                return self._rig_cache[char_id]
            profile = self._profiles.get(char_id)
            if profile is None:
                raise KeyError(f"Unknown character '{char_id}'.")

            rig_file = self.characters_dir / f"{char_id}.rig.json"
            image_path = self.characters_dir / profile.image_filename
            if rig_file.is_file():
                try:
                    rig = json.loads(rig_file.read_text(encoding="utf-8"))
                    if rig.get("rig_version") == RIG_VERSION and rig.get("points") and rig.get("triangles"):
                        self._rig_cache[char_id] = rig
                        return rig
                except (OSError, json.JSONDecodeError):
                    pass

            rig = extract_face_rig(image_path, self.face_model_path)
            rig["character"] = profile.to_dict()
            try:
                rig_file.write_text(json.dumps(rig), encoding="utf-8")
            except OSError:
                pass
            self._rig_cache[char_id] = rig
            return rig

    def register_custom_character(
        self,
        *,
        name: str,
        image_bytes: bytes,
        ext: str = ".jpg",
        gender: str = "men",
        tone: str = "professional",
    ) -> dict[str, Any]:
        clean_name = re.sub(r"\s+", " ", (name or "").strip()) or "Custom Avatar"
        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or "avatar"
        if slug == "ramakant":
            slug = "ramakant_custom"

        safe_ext = ext.lower() if ext.lower() in {".jpg", ".jpeg", ".png", ".webp"} else ".png"
        filename = f"{slug}{safe_ext}"
        target = self.characters_dir / filename
        target.write_bytes(image_bytes)

        with self._lock:
            profile = CharacterProfile(
                id=slug,
                name=clean_name,
                role=f"Custom Character · {'Male' if gender == 'men' else 'Female'} Voice",
                image_filename=filename,
                default_gender="men" if gender == "men" else "women",
                default_tone="natural" if tone == "natural" else "professional",
                builtin=False,
            )
            self._profiles[slug] = profile
            self._rig_cache.pop(slug, None)
            rig_file = self.characters_dir / f"{slug}.rig.json"
            if rig_file.is_file():
                rig_file.unlink()
            self._save_catalog()
            rig = self.get_rig(slug)
        return {"character": profile.to_dict(), "rig": rig}
