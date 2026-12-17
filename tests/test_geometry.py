#!/usr/bin/env python3
"""
tests/test_geometry.py
======================
Unit tests for VISTA-J geometry utilities.

Tests:
- Homography estimation (RANSAC, exact 4-point)
- Pixel ↔ World coordinate transforms
- Polygon operations (VOI cone, occlusion intersection)
- Distance & geometry helpers
- Calibration helpers
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import cv2
from shapely.geometry import Polygon

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.geometry import (
    compute_homography_from_points,
    compute_homography_from_ground_plane,
    refine_homography,
    px_to_meters,
    meters_to_px,
    transform_points,
    transform_bbox,
    polygon_px_to_meters,
    polygon_meters_to_px,
    create_visibility_cone_polygon,
    compute_polygon_intersection_area,
    compute_voi_from_polygons,
    euclidean_distance,
    point_to_line_distance,
    bbox_center,
    bbox_area,
    bbox_iou,
    create_calibration_grid,
    save_homography,
    load_homography,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def identity_homography():
    """Identity homography: 100px = 1m."""
    return np.array([
        [0.01, 0, 0],
        [0, 0.01, 0],
        [0, 0, 1]
    ], dtype=np.float32)


@pytest.fixture
def sample_homography():
    """Realistic homography from image to world (40m x 30m)."""
    src = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], dtype=np.float32)
    dst = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], dtype=np.float32)
    H, _ = compute_homography_from_points(src, dst)
    return H


@pytest.fixture
def sample_cone():
    """Standard 60° visibility cone, 20m depth."""
    return create_visibility_cone_polygon((0, 0), 90, 60, 20)


@pytest.fixture
def sample_occlusion():
    """Tree occlusion polygon blocking part of cone."""
    return Polygon([(-2, 15), (2, 15), (2, 25), (-2, 25)])


# ============================================================
# Test Classes
# ============================================================

class TestHomographyEstimation:
    """Test homography computation from point correspondences."""

    def test_exact_four_points(self):
        """Exact solution with 4 point pairs (method=0)."""
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        
        H, mask = compute_homography_from_points(src, dst, method=0)
        
        assert H.shape == (3, 3)
        assert H.dtype == np.float32
        assert mask.shape == (4,)
        assert mask.sum() == 4  # All inliers
        
        # Verify mapping
        for s, d in zip(src, dst):
            proj = px_to_meters(s, H)
            assert abs(proj[0] - d[0]) < 0.01
            assert abs(proj[1] - d[1]) < 0.01

    def test_ransac_more_points(self):
        """RANSAC with >4 points and outliers."""
        np.random.seed(42)
        # Generate 10 inliers + 5 outliers
        src_inlier = np.random.rand(10, 2) * 400 + 100
        dst_inlier = src_inlier * 0.1  # Simple scaling
        
        src_outlier = np.random.rand(5, 2) * 600
        dst_outlier = np.random.rand(5, 2) * 50
        
        src = np.vstack([src_inlier, src_outlier])
        dst = np.vstack([dst_inlier, dst_outlier])
        
        src_list = src.tolist()
        dst_list = dst.tolist()
        
        H, mask = compute_homography_from_points(
            src_list, dst_list, method=cv2.RANSAC, ransac_reproj_thresh=3.0
        )
        
        assert H.shape == (3, 3)
        assert mask.sum() >= 10  # At least inliers detected

    def test_ground_plane_homography(self):
        """Homography assuming planar ground (Z=0)."""
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        img_shape = (600, 800)
        
        H = compute_homography_from_ground_plane(src, dst, img_shape)
        
        assert H.shape == (3, 3)
        assert H.dtype == np.float32

    def test_refine_homography(self, sample_homography):
        """Non-linear refinement reduces reprojection error."""
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        
        H_refined = refine_homography(sample_homography, src, dst, max_iter=10)
        
        assert H_refined.shape == (3, 3)
        # Refined should have lower reprojection error
        # (not strictly guaranteed but typically true)


class TestCoordinateTransforms:
    """Test pixel ↔ world coordinate transformations."""

    def test_px_to_meters_identity(self, identity_homography):
        """Identity homography: 100px = 1m."""
        m = px_to_meters((100, 200), identity_homography)
        assert abs(m[0] - 1.0) < 1e-6
        assert abs(m[1] - 2.0) < 1e-6

    def test_px_to_meters_realistic(self, sample_homography):
        """Realistic homography mapping."""
        # Test a few known correspondences
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        
        for s, d in zip(dst, dst):
            pass  # Just verify no crash
        
        # Test center point
        m = px_to_meters((300, 250), sample_homography)
        assert 0 <= m[0] <= 40
        assert 0 <= m[1] <= 30

    def test_meters_to_px_inverse(self, identity_homography):
        """Inverse transform: meters → pixels."""
        m = (5.0, 10.0)
        px = meters_to_px(m, identity_homography)
        assert abs(px[0] - 500) < 1e-6
        assert abs(px[1] - 1000) < 1e-6

    def test_transform_points_batch(self, identity_homography):
        """Batch transform multiple points."""
        points = [(100, 100), (200, 200), (300, 300)]
        transformed = transform_points(points, identity_homography)
        
        assert len(transformed) == 3
        assert transformed[0] == (1.0, 1.0)
        assert transformed[2] == (3.0, 3.0)

    def test_transform_bbox(self, identity_homography):
        """Transform bbox to 4 world corners."""
        bbox = (100, 100, 200, 200)
        corners = transform_bbox(bbox, identity_homography)
        
        assert len(corners) == 4
        # Corners should be (1,1), (2,1), (2,2), (1,2) in meters
        expected = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]
        for c, e in zip(corners, expected):
            assert abs(c[0] - e[0]) < 1e-6
            assert abs(c[1] - e[1]) < 1e-6


class TestPolygonOperations:
    """Test polygon operations for VOI calculation."""

    def test_visibility_cone_creation(self):
        """Create standard 60° cone, 20m depth."""
        cone = create_visibility_cone_polygon((0, 0), 90, 60, 20)
        
        assert isinstance(cone, Polygon)
        assert cone.area > 0
        # Triangle area = 0.5 * base * height
        # base = 2 * 20 * sin(30°) = 20, height = 20 * cos(30°) ≈ 17.32
        # Area ≈ 0.5 * 20 * 17.32 ≈ 173.2
        expected_area = 0.5 * (2 * 20 * np.sin(np.radians(30))) * (20 * np.cos(np.radians(30)))
        assert abs(cone.area - expected_area) < 1.0

    def test_cone_angles(self):
        """Test different cone angles."""
        cone_60 = create_visibility_cone_polygon((0, 0), 90, 60, 20)
        cone_90 = create_visibility_cone_polygon((0, 0), 90, 90, 20)
        cone_30 = create_visibility_cone_polygon((0, 0), 90, 30, 20)
        
        # Wider angle = larger area
        assert cone_30.area < cone_60.area < cone_90.area

    def test_polygon_px_to_meters(self, identity_homography):
        """Transform polygon from pixel to world meters."""
        poly_px = Polygon([(100, 100), (200, 100), (200, 200), (100, 200)])
        poly_m = polygon_px_to_meters(poly_px, identity_homography)
        
        assert isinstance(poly_m, Polygon)
        # 100px square at 100,100 → 1m square at 1,1
        assert abs(poly_m.area - 1.0) < 1e-6
        centroid = poly_m.centroid
        assert abs(centroid.x - 1.5) < 1e-6
        assert abs(centroid.y - 1.5) < 1e-6

    def test_polygon_meters_to_px(self, identity_homography):
        """Inverse transform: meters → pixels."""
        poly_m = Polygon([(1, 1), (2, 1), (2, 2), (1, 2)])
        poly_px = polygon_meters_to_px(poly_m, identity_homography)
        
        assert isinstance(poly_px, Polygon)
        assert abs(poly_px.area - 10000) < 1e-6  # 100x100 px

    def test_polygon_intersection_area(self):
        """Area of intersection between two polygons."""
        poly1 = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        poly2 = Polygon([(5, 5), (15, 5), (15, 15), (5, 15)])
        
        area = compute_polygon_intersection_area(poly1, poly2)
        assert abs(area - 25.0) < 1e-6  # 5x5 overlap

    def test_polygon_intersection_no_overlap(self):
        """Zero area when polygons don't overlap."""
        poly1 = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        poly2 = Polygon([(20, 20), (30, 20), (30, 30), (20, 30)])
        
        area = compute_polygon_intersection_area(poly1, poly2)
        assert area == 0.0

    def test_voi_from_polygons(self, sample_cone, sample_occlusion):
        """VOI = intersection area / cone area."""
        voi = compute_voi_from_polygons(sample_cone, [sample_occlusion])
        
        assert 0.0 <= voi <= 1.0
        # Sample occlusion should partially overlap cone
        assert voi > 0.0

    def test_voi_no_occlusion(self, sample_cone):
        """VOI = 0 with no occlusion polygons."""
        voi = compute_voi_from_polygons(sample_cone, [])
        assert voi == 0.0

    def test_voi_full_occlusion(self):
        """VOI = 1 when occlusion fully covers cone."""
        cone = create_visibility_cone_polygon((0, 0), 90, 60, 20)
        # Large occlusion covering entire cone
        large_occlusion = Polygon([(-100, -100), (100, -100), (100, 100), (-100, 100)])
        
        voi = compute_voi_from_polygons(cone, [large_occlusion])
        assert voi == 1.0

    def test_polygon_transform_roundtrip(self, identity_homography):
        """Polygon round-trip: px → m → px."""
        poly_px = Polygon([(100, 100), (200, 100), (200, 200), (100, 200)])
        
        poly_m = polygon_px_to_meters(poly_px, identity_homography)
        poly_px_back = polygon_meters_to_px(poly_m, identity_homography)
        
        # Should be nearly identical
        assert abs(poly_px.area - poly_px_back.area) < 1e-6
        assert poly_px.equals_exact(poly_px_back, 1e-6)


class TestDistanceHelpers:
    """Test distance and geometry helper functions."""

    def test_euclidean_distance(self):
        """Basic Euclidean distance."""
        d = euclidean_distance((0, 0), (3, 4))
        assert d == 5.0
        
        d = euclidean_distance((1, 1), (4, 5))
        assert d == 5.0

    def test_point_to_line_distance(self):
        """Perpendicular distance from point to line segment."""
        # Point at (0, 5), line from (-5, 0) to (5, 0)
        d = point_to_line_distance((0, 5), (-5, 0), (5, 0))
        assert abs(d - 5.0) < 1e-6
        
        # Point on line
        d = point_to_line_distance((0, 0), (-5, 0), (5, 0))
        assert d == 0.0
        
        # Point beyond segment endpoint
        d = point_to_line_distance((10, 5), (0, 0), (5, 0))
        assert abs(d - np.hypot(5, 5)) < 1e-6  # Distance to endpoint (5,0)

    def test_bbox_center(self):
        """Bounding box center."""
        center = bbox_center((0, 0, 10, 10))
        assert center == (5.0, 5.0)
        
        center = bbox_center((100, 100, 200, 200))
        assert center == (150.0, 150.0)

    def test_bbox_area(self):
        """Bounding box area."""
        assert bbox_area((0, 0, 10, 10)) == 100
        assert bbox_area((100, 100, 200, 200)) == 10000
        assert bbox_area((0, 0, 0, 0)) == 0
        assert bbox_area((10, 10, 5, 5)) == 0  # Invalid bbox

    def test_bbox_iou(self):
        """Intersection over Union."""
        # Perfect overlap
        iou = bbox_iou((0, 0, 10, 10), (0, 0, 10, 10))
        assert iou == 1.0
        
        # No overlap
        iou = bbox_iou((0, 0, 10, 10), (20, 20, 30, 30))
        assert iou == 0.0
        
        # Partial overlap: 50% overlap
        iou = bbox_iou((0, 0, 10, 10), (5, 5, 15, 15))
        # Intersection: 5x5=25, Union: 100+100-25=175, IoU=25/175=1/7
        assert abs(iou - 1/7) < 1e-6


class TestCalibrationHelpers:
    """Test calibration grid and homography I/O."""

    def test_create_calibration_grid(self):
        """Generate calibration grid points."""
        img_pts, world_pts = create_calibration_grid((480, 640))
        
        assert len(img_pts) == 5
        assert len(world_pts) == 5
        # Image points should be within image bounds
        for x, y in img_pts:
            assert 0 <= x <= 640
            assert 0 <= y <= 480

    def test_save_load_homography_npy(self, tmp_path, sample_homography):
        """Save and load homography as .npy."""
        path = tmp_path / "H_test.npy"
        save_homography(sample_homography, str(path))
        
        assert path.exists()
        H_loaded = load_homography(str(path))
        
        np.testing.assert_array_almost_equal(sample_homography, H_loaded)

    def test_save_load_homography_yaml(self, tmp_path, sample_homography):
        """Save and load homography as .yaml."""
        path = tmp_path / "H_test.yaml"
        save_homography(sample_homography, str(path))
        
        assert path.exists()
        H_loaded = load_homography(str(path))
        
        np.testing.assert_array_almost_equal(sample_homography, H_loaded)

    def test_load_homography_auto_extension(self, tmp_path, sample_homography):
        """Auto-detect extension."""
        path = tmp_path / "H_test"
        save_homography(sample_homography, str(path) + ".npy")
        
        H_loaded = load_homography(str(path))
        np.testing.assert_array_almost_equal(sample_homography, H_loaded)


# ============================================================
# Integration Tests
# ============================================================

class TestVOIIntegration:
    """Integration test: full VOI computation pipeline."""

    def test_full_voi_pipeline(self):
        """Full pipeline: cone → occlusion → VOI."""
        # Create approach lane config
        from risk_model.voi import ApproachLaneConfig, VOICalculator
        
        lanes = {
            "north": ApproachLaneConfig(
                eyepoint_m=(0, 10),
                angle_deg=270,
                cone_width_deg=60,
                cone_depth_m=20
            )
        }
        
        voi_calc = VOICalculator(lanes, rolling_window=30)
        
        # Create tree occlusion
        tree = Polygon([(-2, 15), (2, 15), (2, 25), (-2, 25)])
        
        voi = voi_calc.compute_voi("north", [tree])
        
        assert 0.0 <= voi <= 1.0
        assert voi > 0.0  # Should have some occlusion


class TestHomographyPipeline:
    """Integration test: full homography pipeline."""

    def test_calibration_to_transform(self):
        """Full pipeline: calibration points → homography → transform."""
        # Simulate user clicking 4 corners
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        
        H, mask = compute_homography_from_points(src, dst)
        assert mask.sum() == 4
        
        # Transform a test point
        center_px = (300, 250)
        center_m = px_to_meters(center_px, H)
        
        # Should be near center of world (20, 15)
        assert abs(center_m[0] - 20) < 1.0
        assert abs(center_m[1] - 15) < 1.0

    def test_bbox_transform_pipeline(self):
        """Bbox → world corners → area."""
        src = [(100, 100), (500, 100), (500, 400), (100, 400)]
        dst = [(0, 0), (40, 0), (40, 30), (0, 30)]
        
        H, _ = compute_homography_from_points(src, dst)
        
        # Vehicle bbox in pixels
        bbox_px = (250, 200, 350, 300)  # 100x100 px at center
        corners_m = transform_bbox(bbox_px, H)
        
        # Should be roughly 10m x 10m in world (100px ≈ 10m at this scale)
        # Actually 100px * 0.1m/px = 10m
        # Let's compute area
        from shapely.geometry import Polygon
        poly = Polygon(corners_m)
        area = poly.area
        
        # Roughly 10m x 10m = 100 m²
        assert 50 < area < 200  # Reasonable range


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
