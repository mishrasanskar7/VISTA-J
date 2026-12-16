"""
VISTA-J Core Pipeline: VistaJFrameProcessor

Integrates the full inference pipeline per frame:
1. Detection (YOLOv8m) → 2. Tracking (ByteTrack) → 3. Homography (px→m)
4. VOI Computation → 5. SSM Features → 6. Causal BN Inference → 7. Digital Twin Update

This is the EXACT implementation from MANIT_Internship_Project.ipynb
(VistaJFrameProcessor class, lines 1351-1426), modularized with proper imports.
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import deque
import time

# Local imports
from src.detection.model import VISTAJDetector
from src.tracking.bytetrack_wrapper import ByteTrackWrapper
from src.risk_model.voi import VOICalculator, ApproachLaneConfig, create_standard_approach_lanes
from src.risk_model.vttc import compute_all_ssm, Position, Velocity
from src.risk_model.ssm import SSMFeatureExtractor, TrackState
from src.risk_model.causal_bn import CausalBN, CausalEvidence, get_causal_bn
from src.risk_model.digital_twin import (
    AdaptiveDigitalTwin, JunctionTwinState, VehicleState, get_digital_twin
)
from src.utils.geometry import px_to_meters, compute_homography_from_points


@dataclass
class PipelineConfig:
    """Pipeline configuration matching notebook defaults."""
    # Detection
    det_conf_thresh: float = 0.25
    det_iou_thresh: float = 0.45
    det_imgsz: int = 640
    
    # Tracking (ByteTrack)
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    
    # Homography
    H_matrix: Optional[np.ndarray] = None  # 3x3 homography px→m
    
    # VOI
    approach_lanes: Optional[Dict[str, ApproachLaneConfig]] = None
    voi_rolling_window: int = 30
    
    # Conflict detection
    conflict_radius_m: float = 15.0
    fps: int = 30
    
    # Causal BN
    use_causal_bn: bool = True
    
    # Digital Twin
    use_digital_twin: bool = True
    twin_horizon_sec: float = 3.0
    twin_mc_samples: int = 50
    
    # Visualization
    draw_overlay: bool = True
    show_voi: bool = True
    show_ssm: bool = True
    show_causal: bool = True
    show_twin: bool = True


@dataclass
class FrameResult:
    """Complete output for one processed frame."""
    frame_idx: int
    timestamp: float
    detections: List[Dict]           # Raw YOLO detections
    tracks: List[Dict]               # ByteTrack tracks (confirmed only)
    tracks_world: List[Dict]         # Tracks with world positions
    voi_per_lane: Dict[str, float]   # VOI per approach lane
    ssm_features: np.ndarray         # (N_pairs, 8) feature matrix
    conflict_pairs: List[Tuple[int, int]]
    pair_ssm: List[Dict]             # Full SSM dict per pair
    conflict_probs: Dict[Tuple[int, int], float]  # CBN P(conflict)
    twin_forecasts: Dict[Tuple[int, int], float]  # Digital Twin future risk
    annotated_frame: Optional[np.ndarray] = None  # BGR with overlay
    processing_time_ms: float = 0.0


class VistaJFrameProcessor:
    """
    VISTA-J Per-Frame Processor — Main Pipeline Entry Point.
    
    Usage:
        processor = VistaJFrameProcessor(config)
        for frame in video:
            result = processor.process_frame(frame)
            # result.annotated_frame for display/save
            # result.conflict_probs for alerts
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
        # 1. Detector (YOLOv8m)
        self.detector = VISTAJDetector(
            conf_thresh=config.det_conf_thresh,
            iou_thresh=config.det_iou_thresh,
            imgsz=config.det_imgsz
        )
        
        # 2. Tracker (ByteTrack)
        self.tracker = ByteTrackWrapper(
            track_thresh=config.track_thresh,
            track_buffer=config.track_buffer,
            match_thresh=config.match_thresh,
            frame_rate=config.fps
        )
        
        # 3. Homography
        self.H = config.H_matrix
        if self.H is None:
            # Identity fallback (no homography calibration)
            self.H = np.eye(3, dtype=np.float32)
            print("⚠️  No homography matrix provided — using identity (pixel coords)")
        
        # 4. VOI Calculator
        if config.approach_lanes is None:
            # Default 4-way intersection
            self.approach_lanes = create_standard_approach_lanes(center=(0, 0), offset_m=10)
        else:
            self.approach_lanes = config.approach_lanes
        
        self.voi_calc = VOICalculator(self.approach_lanes, config.voi_rolling_window)
        
        # 5. SSM Feature Extractor
        self.ssm_extractor = SSMFeatureExtractor(
            voi_calculator=self.voi_calc,
            conflict_radius_m=config.conflict_radius_m,
            fps=config.fps
        )
        
        # 6. Causal BN
        self.causal_bn = get_causal_bn() if config.use_causal_bn else None
        
        # 7. Digital Twin
        self.digital_twin = get_digital_twin(
            simulation_horizon_sec=config.twin_horizon_sec,
            dt=1.0 / config.fps,
            n_monte_carlo=config.twin_mc_samples
        ) if config.use_digital_twin else None
        
        # Visualization config
        self.viz_config = {
            'draw_overlay': config.draw_overlay,
            'show_voi': config.show_voi,
            'show_ssm': config.show_ssm,
            'show_causal': config.show_causal,
            'show_twin': config.show_twin,
        }
        
        # State
        self.frame_count = 0
        self.occlusion_polys: List = []  # Populated from detection (class 10, 11)
        
        print("✅ VistaJFrameProcessor initialized")
        print(f"   Detection: YOLOv8m @ {config.det_imgsz}px, conf={config.det_conf_thresh}")
        print(f"   Tracking: ByteTrack buffer={config.track_buffer}")
        print(f"   VOI lanes: {list(self.approach_lanes.keys())}")
        print(f"   Conflict radius: {config.conflict_radius_m}m")
        print(f"   Causal BN: {'enabled' if config.use_causal_bn else 'disabled'}")
        print(f"   Digital Twin: {'enabled' if config.use_digital_twin else 'disabled'}")
    
    def set_homography(self, H: np.ndarray):
        """Update homography matrix (e.g., from calibration)."""
        self.H = H.astype(np.float32)
        print(f"Updated homography matrix:\n{self.H}")
    
    def set_approach_lanes(self, lanes: Dict[str, ApproachLaneConfig]):
        """Update approach lane configurations."""
        self.approach_lanes = lanes
        self.voi_calc = VOICalculator(lanes, self.config.voi_rolling_window)
        self.ssm_extractor.voi_calc = self.voi_calc
        print(f"Updated approach lanes: {list(lanes.keys())}")
    
    def set_occlusion_zones(self, occlusion_polys: List):
        """Set static occlusion zone polygons (world meters) from map/annotation."""
        self.occlusion_polys = occlusion_polys
        print(f"Set {len(occlusion_polys)} occlusion zones")
    
    def process_frame(self, frame_bgr: np.ndarray) -> FrameResult:
        """
        Process a single frame through the full pipeline.
        
        Parameters
        ----------
        frame_bgr : (H, W, 3) uint8
            Input frame in BGR format (OpenCV default)
            
        Returns
        -------
        FrameResult
            Complete pipeline output for this frame
        """
        start_time = time.perf_counter()
        self.frame_count += 1
        
        # ============================================================
        # 1. DETECTION (YOLOv8m)
        # ============================================================
        det_results = self.detector.detect(frame_bgr)
        
        # Extract occlusion zones from detections (class 10=tree, 11=structure)
        # Convert to world meters via homography
        self.occlusion_polys = self._extract_occlusion_polys(det_results)
        
        # ============================================================
        # 2. TRACKING (ByteTrack)
        # ============================================================
        tracks = self.tracker.update(det_results, frame_bgr)
        
        # Filter confirmed tracks only
        confirmed_tracks = [t for t in tracks if t['confirmed']]
        
        # ============================================================
        # 3. HOMOGRAPHY: Pixel → World Meters
        # ============================================================
        tracks_world = []
        for tr in confirmed_tracks:
            cx, cy = tr['bbox_cxcy']
            pos_m = px_to_meters((cx, cy), self.H)
            tr_world = {**tr, 'pos_m': pos_m}
            tracks_world.append(tr_world)
        
        # ============================================================
        # 4. VOI COMPUTATION (per lane)
        # ============================================================
        voi_per_lane = {}
        for lane_name in self.approach_lanes.keys():
            voi_per_lane[lane_name] = self.voi_calc.compute_voi(lane_name, self.occlusion_polys)
        
        # ============================================================
        # 5. SSM FEATURES & CONFLICT PAIRS
        # ============================================================
        # Update SSM extractor with tracks + occlusion + homography
        self.ssm_extractor.update_tracks(
            deepsort_tracks=[self._to_deepsort_track(tr) for tr in confirmed_tracks],
            occlusion_polys=self.occlusion_polys,
            H_matrix=self.H
        )
        
        # Get feature matrix and pairs
        ssm_features, conflict_pairs = self.ssm_extractor.frame_feature_matrix()
        
        # Detailed SSM per pair
        pair_ssm = []
        for id1, id2 in conflict_pairs:
            pair_ssm.append(self.ssm_extractor.extract_pair_features(id1, id2))
        
        # ============================================================
        # 6. CAUSAL BN INFERENCE
        # ============================================================
        conflict_probs = {}
        if self.causal_bn and conflict_pairs:
            for id1, id2 in conflict_pairs:
                t1 = self.ssm_extractor.tracks[id1]
                t2 = self.ssm_extractor.tracks[id2]
                
                # Evidence: VOI, density (count), proximity (distance)
                avg_voi = (t1.voi + t2.voi) / 2.0
                density = len(self.ssm_extractor.tracks)  # proxy: vehicle count
                proximity = np.linalg.norm(np.array(t1.pos_m) - np.array(t2.pos_m))
                
                evidence = CausalEvidence(voi=avg_voi, density=density, proximity=proximity)
                p_conflict = self.causal_bn.infer_conflict_prob(evidence)
                conflict_probs[(id1, id2)] = p_conflict
        
        # ============================================================
        # 7. DIGITAL TWIN UPDATE & FORECAST
        # ============================================================
        twin_forecasts = {}
        if self.digital_twin and conflict_pairs:
            # Build junction state for twin
            vehicles = []
            for track_id, ts in self.ssm_extractor.tracks.items():
                vehicles.append(VehicleState(
                    track_id=track_id,
                    class_id=ts.class_id,
                    position_m=ts.pos_m,
                    velocity_m=ts.vel_m,
                    trajectory_history=ts.history_m
                ))
            
            twin_state = JunctionTwinState(
                timestamp=self.frame_count / self.config.fps,
                vehicles=vehicles,
                voi_per_lane=voi_per_lane,
                conflict_pairs=conflict_pairs,
                risk_probabilities=conflict_probs
            )
            
            self.digital_twin.update(twin_state)
            twin_forecasts = self.digital_twin.forecast_conflicts()
        
        # ============================================================
        # 8. VISUALIZATION (optional)
        # ============================================================
        annotated_frame = None
        if self.viz_config['draw_overlay']:
            annotated_frame = self._draw_overlay(
                frame_bgr, tracks_world, voi_per_lane,
                conflict_pairs, pair_ssm, conflict_probs, twin_forecasts
            )
        
        # ============================================================
        # RESULT
        # ============================================================
        processing_time = (time.perf_counter() - start_time) * 1000
        
        return FrameResult(
            frame_idx=self.frame_count,
            timestamp=self.frame_count / self.config.fps,
            detections=det_results,
            tracks=confirmed_tracks,
            tracks_world=tracks_world,
            voi_per_lane=voi_per_lane,
            ssm_features=ssm_features,
            conflict_pairs=conflict_pairs,
            pair_ssm=pair_ssm,
            conflict_probs=conflict_probs,
            twin_forecasts=twin_forecasts,
            annotated_frame=annotated_frame,
            processing_time_ms=processing_time
        )
    
    def _extract_occlusion_polys(self, det_results: List[Dict]) -> List:
        """Extract tree/structure occlusion zones from detections and transform to world."""
        from shapely.geometry import Polygon
        
        polys = []
        for det in det_results:
            if det['class_id'] in (10, 11):  # tree_occlusion_zone, structure_occlusion_zone
                x1, y1, x2, y2 = det['bbox']
                # Create polygon from bbox corners
                poly_px = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                # Transform to world meters (approximate: transform centroid + scale)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                center_m = px_to_meters((cx, cy), self.H)
                # Approximate: create small polygon around center
                w_m = (x2 - x1) * 0.01  # rough pixel→meter scale
                h_m = (y2 - y1) * 0.01
                poly_m = Polygon([
                    (center_m[0] - w_m/2, center_m[1] - h_m/2),
                    (center_m[0] + w_m/2, center_m[1] - h_m/2),
                    (center_m[0] + w_m/2, center_m[1] + h_m/2),
                    (center_m[0] - w_m/2, center_m[1] + h_m/2),
                ])
                polys.append(poly_m)
        return polys
    
    def _to_deepsort_track(self, tr: Dict):
        """Convert our track dict to DeepSORT-like object for SSM extractor."""
        class MockTrack:
            def __init__(self, tr):
                self.track_id = tr['track_id']
                self._bbox = tr['bbox']  # x1, y1, x2, y2
                self._class_id = tr['class_id']
            
            def is_confirmed(self):
                return tr['confirmed']
            
            def to_ltrb(self):
                return self._bbox
            
            def get_det_class(self):
                return self._class_id
            
            def get_det_conf(self):
                return tr['confidence']
        
        return MockTrack(tr)
    
    def _draw_overlay(self, frame, tracks_world, voi_per_lane,
                      conflict_pairs, pair_ssm, conflict_probs, twin_forecasts):
        """Draw risk overlay on frame."""
        from src.utils.viz import draw_risk_overlay
        return draw_risk_overlay(
            frame, tracks_world, voi_per_lane,
            conflict_pairs, pair_ssm, conflict_probs, twin_forecasts,
            self.H, self.config.fps
        )
    
    def reset(self):
        """Reset all internal state (tracker, VOI, SSM, twin)."""
        self.tracker.reset()
        self.voi_calc.reset()
        self.ssm_extractor.tracks.clear()
        if self.digital_twin:
            self.digital_twin.current_state = None
            self.digital_twin.forecast_cache.clear()
        self.frame_count = 0
        print("Pipeline state reset")


# Convenience function for scripts/infer_video.py
def create_processor(
    weights_path: str = "weights/vista_j_final.pt",
    H_matrix: Optional[np.ndarray] = None,
    approach_lanes: Optional[Dict] = None,
    **kwargs
) -> VistaJFrameProcessor:
    """Factory function with defaults matching paper deployment config."""
    from src.detection.model import VISTAJDetector
    
    # Load detector with custom weights
    detector = VISTAJDetector(weights_path=weights_path)
    
    config = PipelineConfig(
        H_matrix=H_matrix,
        approach_lanes=approach_lanes,
        **kwargs
    )
    
    processor = VistaJFrameProcessor(config)
    processor.detector = detector  # Override with loaded weights
    return processor


# Example usage
if __name__ == "__main__":
    print("VistaJFrameProcessor — Main Pipeline Integrator")
    print("=" * 55)
    
    # Test with dummy frame
    config = PipelineConfig()
    processor = VistaJFrameProcessor(config)
    
    # Dummy frame (720p)
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.putText(dummy_frame, "TEST", (500, 360), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    
    result = processor.process_frame(dummy_frame)
    
    print(f"\nFrame {result.frame_idx} processed in {result.processing_time_ms:.1f} ms")
    print(f"Detections: {len(result.detections)}")
    print(f"Tracks: {len(result.tracks)}")
    print(f"VOI per lane: {result.voi_per_lane}")
    print(f"Conflict pairs: {len(result.conflict_pairs)}")
    print(f"SSM features shape: {result.ssm_features.shape}")
    print(f"Causal probs: {result.conflict_probs}")
    print(f"Twin forecasts: {result.twin_forecasts}")
    
    print("\n✅ Pipeline test passed (no weights loaded)")
