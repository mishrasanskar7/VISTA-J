#!/usr/bin/env python3
"""
tests/test_pipeline.py
======================
Unit tests for VISTA-J pipeline core components.

Tests:
- VistaJFrameProcessor initialization
- Detection → Tracking → Homography → VOI → SSM → Causal BN flow
- FrameResult structure validation
- VOI computation accuracy
- Causal BN inference
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import torch
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.core import VistaJFrameProcessor, PipelineConfig, FrameResult
from detection.model import VISTAJDetector
from tracking.bytetrack_wrapper import ByteTrackWrapper
from risk_model.voi import (
    VOICalculator,
    ApproachLaneConfig,
    create_standard_approach_lanes,
)
from risk_model.vttc import compute_ttc, compute_vttc, compute_drac, compute_pet
from risk_model.ssm import SSMFeatureExtractor, TrackState
from risk_model.causal_bn import CausalBN, CausalEvidence, get_causal_bn
from risk_model.digital_twin import get_digital_twin, JunctionTwinState, VehicleState
from utils.geometry import px_to_meters, create_visibility_cone_polygon
from utils.viz import draw_risk_overlay
from utils.io import video_info, create_video_writer


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture(scope="session")
def device():
    """Get compute device."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def pipeline_config():
    """Default pipeline config for testing."""
    return PipelineConfig(
        det_conf_thresh=0.25,
        det_iou_thresh=0.45,
        det_imgsz=640,
        track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        conflict_radius_m=15.0,
        fps=30,
        use_causal_bn=True,
        use_digital_twin=True,
    )


@pytest.fixture
def voi_calculator():
    """Fresh VOI calculator with standard 4-way intersection per test."""
    lanes = create_standard_approach_lanes(center=(0, 0), offset_m=10)
    return VOICalculator(lanes, rolling_window=30)


@pytest.fixture(scope="session")
def causal_bn():
    """Causal BN instance."""
    from risk_model.causal_bn import get_causal_bn

    return get_causal_bn()


@pytest.fixture
def dummy_frame():
    """Create a dummy BGR frame for testing."""
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def dummy_tracks():
    """Create mock track data matching ByteTrack output format."""
    return [
        {
            "track_id": 1,
            "bbox": np.array([100.0, 100.0, 200.0, 200.0]),
            "bbox_cxcy": (150.0, 150.0),
            "class_id": 3,  # auto_rickshaw
            "confidence": 0.95,
            "confirmed": True,
        },
        {
            "track_id": 2,
            "bbox": np.array([300.0, 200.0, 400.0, 300.0]),
            "bbox_cxcy": (350.0, 250.0),
            "class_id": 6,  # bus
            "confidence": 0.88,
            "confirmed": True,
        },
    ]


@pytest.fixture
def homography_matrix():
    """Identity homography for testing (pixel = meter)."""
    return np.eye(3, dtype=np.float32)


# ============================================================
# Test Classes
# ============================================================


class TestPipelineConfig:
    """Test PipelineConfig dataclass."""

    def test_default_values(self):
        cfg = PipelineConfig()
        assert cfg.det_conf_thresh == 0.25
        assert cfg.det_iou_thresh == 0.45
        assert cfg.det_imgsz == 640
        assert cfg.track_thresh == 0.5
        assert cfg.track_buffer == 30
        assert cfg.match_thresh == 0.8
        assert cfg.conflict_radius_m == 15.0
        assert cfg.fps == 30
        assert cfg.use_causal_bn is True
        assert cfg.use_digital_twin is True

    def test_custom_values(self):
        cfg = PipelineConfig(det_conf_thresh=0.3, track_buffer=50, fps=25)
        assert cfg.det_conf_thresh == 0.3
        assert cfg.track_buffer == 50
        assert cfg.fps == 25


class TestVistaJFrameProcessor:
    """Test VistaJFrameProcessor initialization and processing."""

    def test_initialization(self, pipeline_config):
        """Test processor initializes without error."""
        processor = VistaJFrameProcessor(pipeline_config)
        assert processor is not None
        assert processor.config == pipeline_config
        assert processor.detector is not None
        assert processor.tracker is not None
        assert processor.voi_calc is not None
        assert processor.causal_bn is not None
        assert processor.digital_twin is not None
        assert processor.frame_count == 0

    def test_process_frame_returns_frame_result(self, pipeline_config, dummy_frame):
        """Test process_frame returns FrameResult with all fields."""
        processor = VistaJFrameProcessor(pipeline_config)

        result = processor.process_frame(dummy_frame)

        assert isinstance(result, FrameResult)
        assert hasattr(result, "frame_idx")
        assert hasattr(result, "timestamp")
        assert hasattr(result, "detections")
        assert hasattr(result, "tracks")
        assert hasattr(result, "tracks_world")
        assert hasattr(result, "voi_per_lane")
        assert hasattr(result, "ssm_features")
        assert hasattr(result, "conflict_pairs")
        assert hasattr(result, "pair_ssm")
        assert hasattr(result, "conflict_probs")
        assert hasattr(result, "twin_forecasts")
        assert hasattr(result, "annotated_frame")
        assert hasattr(result, "processing_time_ms")

        # Check types
        assert isinstance(result.frame_idx, int)
        assert isinstance(result.detections, list)
        assert isinstance(result.tracks, list)
        assert isinstance(result.voi_per_lane, dict)
        assert isinstance(result.conflict_pairs, list)
        assert isinstance(result.conflict_probs, dict)

    def test_frame_idx_increments(self, pipeline_config, dummy_frame):
        """Test frame_idx increments on each call."""
        processor = VistaJFrameProcessor(pipeline_config)

        r1 = processor.process_frame(dummy_frame)
        r2 = processor.process_frame(dummy_frame)
        r3 = processor.process_frame(dummy_frame)

        assert r1.frame_idx == 1
        assert r2.frame_idx == 2
        assert r3.frame_idx == 3

    def test_reset(self, pipeline_config, dummy_frame):
        """Test reset clears internal state."""
        processor = VistaJFrameProcessor(pipeline_config)
        processor.process_frame(dummy_frame)
        assert processor.frame_count == 1

        processor.reset()
        assert processor.frame_count == 0
        assert (
            len(processor.tracker._tracker.tracks) == 0
            if processor.tracker._tracker
            else True
        )


class TestByteTrackWrapper:
    """Test ByteTrackWrapper output format matches core.py expectations."""

    def test_update_returns_correct_format(self, dummy_frame):
        """Test update returns tracks with all required fields."""
        tracker = ByteTrackWrapper(
            track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=30
        )

        # Mock detections from detector
        detections = [
            {
                "xyxy": np.array([100.0, 100.0, 200.0, 200.0]),
                "conf": 0.9,
                "cls": 3,
                "cls_name": "auto_rickshaw",
            },
            {
                "xyxy": np.array([300.0, 200.0, 400.0, 300.0]),
                "conf": 0.85,
                "cls": 6,
                "cls_name": "bus",
            },
        ]

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracks = tracker.update(detections, frame)

        assert isinstance(tracks, list)
        assert len(tracks) == 2

        for tr in tracks:
            # Check all required fields for core.py
            assert "track_id" in tr
            assert "bbox" in tr
            assert "bbox_cxcy" in tr
            assert "class_id" in tr
            assert "confidence" in tr
            assert "conf" in tr
            assert "cls" in tr
            assert "cls_name" in tr
            assert "track_id" in tr
            assert "confirmed" in tr
            assert tr["confirmed"] is True

            # Check types
            assert isinstance(tr["track_id"], int)
            assert isinstance(tr["bbox"], np.ndarray)
            assert isinstance(tr["bbox_cxcy"], tuple)
            assert len(tr["bbox_cxcy"]) == 2


class TestVOICalculator:
    """Test VOI calculator against known values."""

    def test_compute_voi_zero_no_occlusion(self, voi_calculator):
        """VOI should be 0 with no occlusion polygons."""
        voi = voi_calculator.compute_voi("north", [])
        assert voi == 0.0

    def test_compute_voi_partial_occlusion(self, voi_calculator):
        """VOI > 0 with partial occlusion."""
        from shapely.geometry import Polygon

        # Tree occlusion inside south-facing cone (y=10 down to y=-10)
        tree_occlusion = Polygon([(-2, -5), (2, -5), (2, 5), (-2, 5)])
        voi = voi_calculator.compute_voi("north", [tree_occlusion])

        assert 0.0 < voi < 1.0

    def test_compute_voi_full_occlusion(self, voi_calculator):
        """VOI = 1.0 when cone fully occluded."""
        from shapely.geometry import Polygon

        # Large occlusion covering entire cone
        large_occlusion = Polygon([(-100, -100), (100, -100), (100, 100), (-100, 100)])
        voi = voi_calculator.compute_voi("north", [large_occlusion])

        assert voi == 1.0

    def test_rolling_average(self, voi_calculator):
        """Test rolling average over multiple frames."""
        from shapely.geometry import Polygon

        occlusion = Polygon([(-2, -5), (2, -5), (2, 5), (-2, 5)])

        # First frame
        voi1 = voi_calculator.compute_voi("north", [occlusion])
        # Second frame (same occlusion)
        voi2 = voi_calculator.compute_voi("north", [occlusion])

        # Should be smoothed (rolling average of 30 frames, but only 2 frames so far)
        assert voi2 == voi1  # Same occlusion, same VOI

    def test_nearest_lane(self, voi_calculator):
        """Test nearest lane assignment."""
        lane = voi_calculator.nearest_lane_for_position((0, 5))
        assert lane in ["north", "south", "east", "west"]


class TestVTTCCalculation:
    """Test vTTC and related SSM calculations."""

    def test_compute_ttc_head_on(self):
        """TTC for head-on collision course."""
        pos1, vel1 = (0.0, 0.0), (5.0, 0.0)
        pos2, vel2 = (15.0, 0.0), (-3.0, 0.0)

        ttc = compute_ttc(pos1, vel1, pos2, vel2)
        assert abs(ttc - 1.875) < 0.01  # 15m / (5+3) m/s = 1.875s

    def test_compute_ttc_diverging(self):
        """TTC = inf for diverging vehicles."""
        pos1, vel1 = (0.0, 0.0), (3.0, 0.0)
        pos2, vel2 = (15.0, 0.0), (5.0, 0.0)  # Front vehicle moving faster east

        ttc = compute_ttc(pos1, vel1, pos2, vel2)
        assert ttc == float("inf")

    def test_compute_vttc_formula(self):
        """vTTC = TTC * (1 - VOI) per paper Eq 2."""
        ttc = 2.0
        voi = 0.6
        vttc = compute_vttc(ttc, voi)
        assert abs(vttc - 0.8) < 0.001  # 2.0 * (1 - 0.6) = 0.8

    def test_compute_vttc_inf_ttc(self):
        """vTTC = inf when TTC = inf."""
        vttc = compute_vttc(float("inf"), 0.5)
        assert vttc == float("inf")

    def test_compute_drac(self):
        """DRAC = relative_speed / TTC."""
        pos1, vel1 = (0.0, 0.0), (5.0, 0.0)
        pos2, vel2 = (15.0, 0.0), (-3.0, 0.0)

        drac = compute_drac((0, 0), (5, 0), (15, 0), (-3, 0))
        # relative_speed = 8 m/s, TTC = 1.875s, DRAC = 8/1.875 = 4.267
        assert abs(drac - 4.267) < 0.01

    def test_compute_pet_overlap(self):
        """PET negative when trajectories overlap."""
        traj1 = [(i * 0.5, 0) for i in range(20)]
        traj2 = [(10 - i * 0.5, 0) for i in range(20)]
        conflict_pt = (5.0, 0.0)

        pet = compute_pet(traj1, traj2, conflict_pt, radius_m=2.0, dt=1 / 30)
        assert pet < 0  # Negative = overlap


class TestCausalBN:
    """Test Causal Bayesian Network inference."""

    def test_infer_conflict_prob_worst_case(self, causal_bn):
        """Worst case: VOI>0.4, density>60, proximity<120px → P=0.99."""
        evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
        p = causal_bn.infer_conflict_prob(evidence)
        assert abs(p - 0.99) < 0.02

    def test_infer_conflict_prob_best_case(self, causal_bn):
        """Best case: VOI<0.4, density<60, proximity>120 → P=0.05."""
        evidence = CausalEvidence(voi=0.1, density=30, proximity=200)
        p = causal_bn.infer_conflict_prob(evidence)
        assert abs(p - 0.05) < 0.02

    def test_discretization_thresholds(self):
        """Test evidence discretization matches paper thresholds."""
        from risk_model.causal_bn import VOI_THRESH, DENSITY_THRESH, PROXIMITY_THRESH

        assert VOI_THRESH == 0.40
        assert DENSITY_THRESH == 60
        assert PROXIMITY_THRESH == 120

    def test_cpt_matches_paper_table_xi(self, causal_bn):
        """Verify CPT matches Paper Table XI exactly."""
        # V=1, D=1, P=1 → P(Danger)=0.99
        evidence = CausalEvidence(voi=0.5, density=70, proximity=100)
        p = causal_bn.infer_conflict_prob(evidence)
        assert abs(p - 0.99) < 0.02

    def test_counterfactual_voi_reduction(self, causal_bn):
        """Counterfactual: reducing VOI should reduce risk."""
        evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
        p_factual = causal_bn.infer_conflict_prob(evidence)
        p_cf = causal_bn.counterfactual(evidence, {"VOI": 0})

        assert p_cf < p_factual  # Reducing VOI should reduce risk


class TestDigitalTwin:
    """Test Adaptive Digital Twin interface."""

    def test_initialization(self):
        twin = get_digital_twin(simulation_horizon_sec=3.0, n_monte_carlo=50)
        assert twin is not None
        assert twin.simulation_horizon_sec == 3.0
        assert twin.n_monte_carlo == 50

    def test_update_and_forecast(self):
        twin = get_digital_twin(n_monte_carlo=10)

        vehicles = [
            VehicleState(
                1,
                0,
                (0, 0),
                (5, 0),
                trajectory_history=[(i * 0.5, 0) for i in range(10)],
            ),
            VehicleState(
                2,
                1,
                (15, 0),
                (-3, 0),
                trajectory_history=[(15 - i * 0.5, 0) for i in range(10)],
            ),
        ]

        state = JunctionTwinState(
            timestamp=0.0,
            vehicles=vehicles,
            voi_per_lane={"north": 0.3, "south": 0.1},
            conflict_pairs=[(1, 2)],
            risk_probabilities={(1, 2): 0.85},
        )

        twin.update(state)
        forecasts = twin.forecast_conflicts()

        assert isinstance(forecasts, dict)
        assert (1, 2) in forecasts
        assert 0.0 <= forecasts[(1, 2)] <= 1.0

    def test_dashboard_data(self):
        twin = get_digital_twin()

        vehicles = [VehicleState(1, 0, (0, 0), (5, 0))]
        state = JunctionTwinState(
            timestamp=0.0,
            vehicles=vehicles,
            voi_per_lane={"north": 0.3},
            conflict_pairs=[],
            risk_probabilities={},
        )

        twin.update(state)
        dashboard = twin.get_dashboard_data()

        assert "timestamp" in dashboard
        assert "vehicle_count" in dashboard
        assert "risk_level" in dashboard
        assert dashboard["vehicle_count"] == 1


class TestGeometryUtils:
    """Test geometry utilities."""

    def test_px_to_meters_identity(self):
        """Identity homography: 100px = 1m."""
        H = np.array([[0.01, 0, 0], [0, 0.01, 0], [0, 0, 1]], dtype=np.float32)
        m = px_to_meters((100, 200), H)
        assert abs(m[0] - 1.0) < 1e-6
        assert abs(m[1] - 2.0) < 1e-6

    def test_visibility_cone(self):
        """Test cone creation."""
        cone = create_visibility_cone_polygon((0, 0), 90, 60, 20)
        assert cone.area > 0
        assert len(list(cone.exterior.coords)) == 4  # Triangle + closing point

    def test_homography_roundtrip(self):
        """Homography round-trip: pixel → meter → pixel."""
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]

        from utils.geometry import compute_homography_from_points

        H, mask = compute_homography_from_points(src, dst)

        for s, d in zip(src, dst):
            d_proj = px_to_meters(s, H)
            assert abs(d_proj[0] - d[0]) < 0.1
            assert abs(d_proj[1] - d[1]) < 0.1


class TestVizDrawRiskOverlay:
    """Test visualization output."""

    def test_draw_risk_overlay_runs(self):
        """Test draw_risk_overlay runs without error."""
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

        tracks_world = [
            {
                "track_id": 101,
                "bbox": (300, 200, 420, 340),
                "bbox_cxcy": (360, 270),
                "class_id": 3,
                "confidence": 0.94,
            }
        ]

        voi_per_lane = {"north": 0.72}
        conflict_pairs = []
        pair_ssm = []
        conflict_probs = {}
        twin_forecasts = {}

        out = draw_risk_overlay(
            dummy,
            tracks_world,
            voi_per_lane,
            conflict_pairs,
            [],
            conflict_probs,
            {},
            H_matrix=None,
            fps=30,
            frame_idx=1,
        )

        assert out.shape == (720, 1280, 3)
        assert not np.array_equal(out, np.zeros_like(dummy))  # Something drawn


class TestVideoIO:
    """Test video I/O utilities."""

    def test_video_info(self, tmp_path):
        """Test video_info extracts correct metadata."""
        # Create a dummy video
        import cv2

        video_path = tmp_path / "test.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
        for _ in range(10):
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
        writer.release()

        import cv2

        cap = cv2.VideoCapture(str(video_path))
        info = video_info(cap)

        assert info["width"] == 640
        assert info["height"] == 480
        assert info["fps"] == 30.0
        assert info["frame_count"] == 10
        cap.release()

    def test_ensure_dir(self, tmp_path):
        """Test ensure_dir creates directories."""
        from utils.io import ensure_dir

        new_dir = tmp_path / "new" / "nested" / "dir"
        p = ensure_dir(str(new_dir))
        assert p.exists()
        assert p.is_dir()


# ============================================================
# Integration Test
# ============================================================


class TestFullPipelineIntegration:
    """End-to-end integration test."""

    def test_process_dummy_frame_end_to_end(self, pipeline_config, dummy_frame):
        """Test full pipeline processes a frame without errors."""
        processor = VistaJFrameProcessor(pipeline_config)

        result = processor.process_frame(dummy_frame)

        # Verify all FrameResult fields populated
        assert result.frame_idx == 1
        assert isinstance(result.detections, list)
        assert isinstance(result.tracks, list)
        assert isinstance(result.tracks_world, list)
        assert isinstance(result.voi_per_lane, dict)
        assert isinstance(result.conflict_pairs, list)
        assert isinstance(result.pair_ssm, list)
        assert isinstance(result.conflict_probs, dict)
        assert isinstance(result.twin_forecasts, dict)
        assert result.annotated_frame is not None
        assert result.annotated_frame.shape == dummy_frame.shape
        assert result.processing_time_ms > 0


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
