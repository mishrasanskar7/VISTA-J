"""
VISTA-J SSM Feature Extraction Module

Builds the 8-dimensional feature matrix per vehicle pair for STGT input:
[TTC, vTTC, DRAC, VOI, speed1, speed2, class1, class2]

Integrates VOICalculator + vTTC functions → used by VistaJFrameProcessor.
Matches: ByteTrack (supervision) output, PipelineConfig homography, VOI per lane.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass

from .voi import VOICalculator
from .vttc import compute_ttc, compute_vttc, compute_drac, compute_pet

try:
    from src.utils.geometry import px_to_meters  # Shared utility
except ImportError:
    from utils.geometry import px_to_meters  # Shared utility


@dataclass
class TrackState:
    """Per-track state maintained by frame processor."""

    track_id: int
    class_id: int
    pos_m: Tuple[float, float]
    vel_m: Tuple[float, float] = (0.0, 0.0)
    history_m: List[Tuple[float, float]] = None
    voi: float = 0.0

    def __post_init__(self):
        if self.history_m is None:
            self.history_m = []


class SSMFeatureExtractor:
    """
    Extracts pairwise SSM features for all vehicle pairs within conflict radius.

    Pipeline (per frame):
    1. VistaJFrameProcessor calls update_tracks() with:
       - ByteTrack tracks (dicts with track_id, bbox, bbox_cxcy, class_id, confidence, confirmed)
       - Occlusion polygons (from detector classes 10, 11)
       - H_matrix from PipelineConfig
    2. For each track pair within conflict_radius_m (15m):
       - Compute TTC, vTTC (VOI-adjusted), DRAC
       - Compute PET/DPET from trajectory histories
       - Package into 8-dim feature vector
    3. Return feature matrix (N_pairs × 8) + pair IDs for STGT
    """

    def __init__(
        self,
        voi_calculator: VOICalculator,
        conflict_radius_m: float = 15.0,
        fps: int = 30,
    ):
        self.voi_calc = voi_calculator
        self.conflict_radius_m = conflict_radius_m
        self.fps = fps
        self.tracks: Dict[int, TrackState] = {}

    def update_tracks(
        self,
        tracks: List[
            Dict
        ],  # ByteTrack output: list of dicts with track_id, bbox, bbox_cxcy, class_id, confidence, confirmed
        occlusion_polys: List,  # Shapely polygons in world meters (from detector classes 10, 11)
        H_matrix: np.ndarray,  # Homography: pixel → world meters (from PipelineConfig)
    ) -> Dict[int, TrackState]:
        """
        Update internal track states from ByteTrack + homography + VOI.

        Called once per frame by VistaJFrameProcessor.
        """
        new_states = {}

        for tr in tracks:
            if not tr.get("confirmed", True):
                continue

            tid = tr["track_id"]
            # ByteTrack output has bbox_cxcy (center) and bbox (xyxy)
            cx, cy = tr.get("bbox_cxcy", (0, 0))
            pos_m = px_to_meters((cx, cy), H_matrix)
            cls_id = tr.get("class_id", -1)

            # Velocity from position history
            if tid in self.tracks:
                prev = self.tracks[tid]
                vel_m = (
                    (pos_m[0] - prev.pos_m[0]) * self.fps,
                    (pos_m[1] - prev.pos_m[1]) * self.fps,
                )
                history = prev.history_m + [pos_m]
                if len(history) > 30:
                    history = history[-30:]
            else:
                vel_m = (0.0, 0.0)
                history = [pos_m]

            # Assign to nearest approach lane & compute VOI
            lane_name = self.voi_calc.nearest_lane_for_position(pos_m)
            voi_val = (
                self.voi_calc.compute_voi(lane_name, occlusion_polys)
                if lane_name
                else 0.0
            )

            new_states[tid] = TrackState(
                track_id=tid,
                class_id=cls_id,
                pos_m=pos_m,
                vel_m=vel_m,
                history_m=history,
                voi=voi_val,
            )

        self.tracks = new_states
        return self.tracks

    def build_conflict_pairs(self) -> List[Tuple[int, int]]:
        """Find all track pairs within conflict_radius_m (15m default)."""
        ids = list(self.tracks.keys())
        pairs = []

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = self.tracks[ids[i]], self.tracks[ids[j]]
                dist = np.linalg.norm(np.array(a.pos_m) - np.array(b.pos_m))
                if dist < self.conflict_radius_m:
                    pairs.append((ids[i], ids[j]))

        return pairs

    def extract_pair_features(self, id1: int, id2: int) -> Dict:
        """Extract 8-dim feature vector for a track pair (+ extra for debugging)."""
        t1, t2 = self.tracks[id1], self.tracks[id2]

        # Current state SSMs
        ttc = compute_ttc(t1.pos_m, t1.vel_m, t2.pos_m, t2.vel_m)
        avg_voi = (t1.voi + t2.voi) / 2.0
        vttc = compute_vttc(ttc, avg_voi)
        drac = compute_drac(t1.pos_m, t1.vel_m, t2.pos_m, t2.vel_m)
        speed1 = float(np.linalg.norm(t1.vel_m))
        speed2 = float(np.linalg.norm(t2.vel_m))

        # PET/DPET from trajectory histories
        conflict_point = (
            (t1.pos_m[0] + t2.pos_m[0]) / 2,
            (t1.pos_m[1] + t2.pos_m[1]) / 2,
        )
        pet = compute_pet(t1.history_m, t2.history_m, conflict_point)

        return {
            "TTC": ttc if ttc != np.inf else 999.0,
            "vTTC": vttc if vttc != np.inf else 999.0,
            "DRAC": drac,
            "VOI": avg_voi,
            "speed1": speed1,
            "speed2": speed2,
            "class1": t1.class_id,
            "class2": t2.class_id,
            "PET": pet if pet != np.inf else 999.0,
            "is_conflict": ttc != np.inf and ttc < 1.25,
        }

    def frame_feature_matrix(self) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Build 8-dim feature matrix for current frame.

        Returns
        -------
        features : (N_pairs, 8) float32
            Columns: [TTC, vTTC, DRAC, VOI, speed1, speed2, class1, class2]
        pairs : List[(track_id1, track_id2)]
            Corresponding track ID pairs
        """
        pairs = self.build_conflict_pairs()

        if not pairs:
            return np.zeros((0, 8), dtype=np.float32), []

        feats = []
        for id1, id2 in pairs:
            f = self.extract_pair_features(id1, id2)
            feats.append(
                [
                    f["TTC"],
                    f["vTTC"],
                    f["DRAC"],
                    f["VOI"],
                    f["speed1"],
                    f["speed2"],
                    f["class1"],
                    f["class2"],
                ]
            )

        return np.array(feats, dtype=np.float32), pairs


if __name__ == "__main__":
    print("SSMFeatureExtractor module ready")
    print("Import in vista_j_frame_processor.py as:")
    print("  from src.risk_model.ssm import SSMFeatureExtractor, TrackState")
