"""
src/utils/viz.py
================
Visualization for VISTA-J pipeline.

Called by src/pipeline/core.py VistaJFrameProcessor._draw_overlay() with
this exact positional signature:

    draw_risk_overlay(
        frame, tracks_world, voi_per_lane,
        conflict_pairs, pair_ssm, conflict_probs, twin_forecasts,
        self.H, self.config.fps
    )
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1
BOX_THICKNESS = 2
RISK_PANEL_ALPHA = 0.55

CLASS_PALETTE = (
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 0, 128),
    (0, 128, 255),
    (255, 128, 0),
    (0, 255, 128),
    (128, 128, 0),
    (0, 128, 128),
)

# IJD class names matching configs/data_ijd.yaml
DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: "car",
    1: "motorcycle",
    2: "bicycle",
    3: "auto_rickshaw",
    4: "e_rickshaw",
    5: "cycle_rickshaw",
    6: "bus",
    7: "truck",
    8: "tractor_trolley",
    9: "pedestrian",
    10: "tree_occlusion_zone",
    11: "structure_occlusion_zone",
}


def _get(d: Dict, *keys, default=None):
    """Return value for first existing key in dict."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _bbox_center(xyxy) -> Tuple[int, int]:
    x1, y1, x2, y2 = xyxy
    return int((x1 + x2) / 2.0), int((y1 + y2) / 2.0)


def _class_color(class_id: int) -> Tuple[int, int, int]:
    return CLASS_PALETTE[int(class_id) % len(CLASS_PALETTE)]


def _risk_color(probability: float) -> Tuple[int, int, int]:
    p = float(np.clip(probability, 0.0, 1.0))
    if p <= 0.5:
        t = p / 0.5
        return (0, 255, int(255 * t))  # green → yellow
    t = (p - 0.5) / 0.5
    return (0, int(255 * (1.0 - t)), 255)  # yellow → red


def _put_label(
    img,
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    scale: float = FONT_SCALE,
    thickness: int = FONT_THICKNESS,
) -> None:
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - h - 4), (x + w, y + 2), bg_color, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _format_pair_ssm(ssm: Dict) -> str:
    """Build a compact SSM string from a pair features dict."""
    bits = []
    mapping = {
        "ttc": "TTC {:.1f}s",
        "vttc": "vTTC {:.1f}s",
        "pet": "PET {:.1f}s",
        "drac": "DRAC {:.1f}",
        "distance_m": "dist {:.1f}m",
        "proximity": "prox {:.1f}",
    }
    for key, fmt in mapping.items():
        if key in ssm and ssm[key] is not None:
            bits.append(fmt.format(ssm[key]))
    return " [" + " | ".join(bits) + "]" if bits else ""


def draw_risk_overlay(
    frame: np.ndarray,
    tracks_world: List[Dict],
    voi_per_lane: Dict[str, float],
    conflict_pairs: List[Tuple[int, int]],
    pair_ssm: List[Dict],
    conflict_probs: Dict[Tuple[int, int], float],
    twin_forecasts: Dict[Tuple[int, int], float],
    H_matrix: Optional[np.ndarray] = None,
    fps: Optional[float] = None,
    frame_idx: Optional[int] = None,
    class_names: Optional[Dict[int, str]] = None,
    config: Optional[Dict] = None,
) -> np.ndarray:
    """
    Draw risk-aware overlay on a single BGR frame.

    Matches the call site in core.py exactly.
    """
    cfg = {
        "show_boxes": True,
        "show_labels": True,
        "show_conflict_links": True,
        "show_ssm_text": True,
        "show_causal_text": True,
        "show_twin_text": True,
        "show_header": True,
    }
    if config:
        cfg.update(config)

    names = class_names or DEFAULT_CLASS_NAMES
    img = frame.copy()
    h, w = img.shape[:2]

    # ------------------------------------------------------------------
    # Index tracks by ID (defensive field lookups)
    # ------------------------------------------------------------------
    track_center = {}
    track_box = {}
    track_class = {}
    track_conf = {}
    track_ids = []

    for tr in tracks_world:
        tid = _get(tr, "track_id", "id", default=None)
        if tid is None:
            continue
        track_ids.append(tid)

        center = _get(tr, "bbox_cxcy", default=None)
        if center is None:
            bbox = _get(tr, "bbox", "xyxy", default=(0, 0, 0, 0))
            center = _bbox_center(bbox)
        track_center[tid] = (int(center[0]), int(center[1]))

        track_box[tid] = _get(tr, "bbox", "xyxy", default=(0, 0, 0, 0))
        track_class[tid] = _get(tr, "class_id", "cls", default=-1)
        track_conf[tid] = _get(tr, "confidence", "conf", default=None)

    # ------------------------------------------------------------------
    # Per-track max causal risk (for box colouring)
    # ------------------------------------------------------------------
    track_max_risk = {tid: 0.0 for tid in track_ids}
    prob_lookup = {}
    for (a, b), p in conflict_probs.items():
        prob_lookup[(a, b)] = p
        prob_lookup[(b, a)] = p
        if a in track_max_risk:
            track_max_risk[a] = max(track_max_risk[a], float(p))
        if b in track_max_risk:
            track_max_risk[b] = max(track_max_risk[b], float(p))

    # ------------------------------------------------------------------
    # Index pair SSM by (a,b) and (b,a)
    # ------------------------------------------------------------------
    ssm_lookup = {}
    for ps in pair_ssm:
        a = _get(ps, "id1", "id_a", "track_id_1", default=None)
        b = _get(ps, "id2", "id_b", "track_id_2", default=None)
        if a is not None and b is not None:
            ssm_lookup[(a, b)] = ps
            ssm_lookup[(b, a)] = ps

    # ------------------------------------------------------------------
    # 1. Conflict-pair links (drawn first, under boxes)
    # ------------------------------------------------------------------
    if cfg["show_conflict_links"]:
        for a, b in conflict_pairs:
            if a not in track_center or b not in track_center:
                continue
            c1 = track_center[a]
            c2 = track_center[b]
            cv2.line(img, c1, c2, (0, 0, 255), 2, cv2.LINE_AA)

            mid = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2)
            parts = ["CONFLICT"]
            prob = prob_lookup.get((a, b), 0.0)
            parts.append(f"P={prob:.2f}")

            if cfg["show_twin_text"]:
                fc = twin_forecasts.get((a, b)) or twin_forecasts.get((b, a))
                if fc is not None:
                    parts.append(f"Twin={float(fc):.2f}")

            if cfg["show_ssm_text"]:
                ssm = ssm_lookup.get((a, b), {})
                ssm_str = _format_pair_ssm(ssm)
                if ssm_str:
                    parts.append(ssm_str)

            _put_label(img, " | ".join(parts), mid, (0, 0, 255), scale=0.45)

    # ------------------------------------------------------------------
    # 2. Per-track boxes and labels
    # ------------------------------------------------------------------
    for tid in track_ids:
        x1, y1, x2, y2 = (int(v) for v in track_box[tid])
        cid = track_class[tid]
        conf = track_conf[tid]

        risk = track_max_risk.get(tid, 0.0)
        color = _risk_color(risk) if cfg["show_causal_text"] else _class_color(cid)

        if cfg["show_boxes"]:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICKNESS, cv2.LINE_AA)

        if cfg["show_labels"]:
            cname = names.get(int(cid), f"class_{cid}")
            parts = [f"ID {tid}", cname]
            if conf is not None:
                parts.append(f"{float(conf):.2f}")
            label = " | ".join(parts)

            if cfg["show_causal_text"] and risk > 0:
                label += f"  R={risk:.2f}"

            _put_label(img, label, (x1, max(y1 - 8, 18)), color)

    # ------------------------------------------------------------------
    # 3. Header panel
    # ------------------------------------------------------------------
    if cfg["show_header"]:
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.addWeighted(
            overlay, RISK_PANEL_ALPHA, img, 1.0 - RISK_PANEL_ALPHA, 0.0, img
        )

        lines = []
        if frame_idx is not None:
            lines.append(f"Frame: {frame_idx}")
        if fps is not None:
            lines.append(f"FPS: {fps:.1f}")
        if voi_per_lane:
            voi_str = ", ".join(f"{k}:{v:.2f}" for k, v in voi_per_lane.items())
            lines.append(f"VOI: {voi_str}")
        if conflict_probs:
            max_p = max(conflict_probs.values()) if conflict_probs else 0.0
            lines.append(f"Max P(conflict): {max_p:.2f}")
        if twin_forecasts:
            max_t = max(twin_forecasts.values()) if twin_forecasts else 0.0
            lines.append(f"Max Twin Risk: {max_t:.2f}")

        for i, line in enumerate(lines):
            cv2.putText(
                img, line, (12, 18 + i * 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )

    return img


if __name__ == "__main__":
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

    tracks_world = [
        {
            "track_id": 101,
            "bbox": (300, 200, 420, 340),
            "bbox_cxcy": (360, 270),
            "class_id": 3,
            "confidence": 0.94,
            "pos_m": (5.2, 3.1),
        },
        {
            "track_id": 102,
            "xyxy": (700, 250, 810, 390),
            "cls": 6,
            "conf": 0.88,
            "pos_m": (12.4, 4.5),
        },
    ]

    voi_per_lane = {"north": 0.72, "south": 0.41, "east": 0.15, "west": 0.05}
    conflict_pairs = [(101, 102)]
    pair_ssm = [
        {"id1": 101, "id2": 102, "ttc": 2.3, "vttc": 1.9, "pet": 1.1, "drac": 1.8}
    ]
    conflict_probs = {(101, 102): 0.68}
    twin_forecasts = {(101, 102): 0.74}

    out = draw_risk_overlay(
        dummy,
        tracks_world,
        voi_per_lane,
        conflict_pairs,
        pair_ssm,
        conflict_probs,
        twin_forecasts,
        H_matrix=None,
        fps=44.8,
        frame_idx=42,
    )
    cv2.imwrite("viz_demo.png", out)
    print("Wrote viz_demo.png")
