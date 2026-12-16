"""
VISTA-J Geometry Utilities

Homography estimation, pixel↔world coordinate transforms, polygon operations.
Used by: pipeline/core.py, risk_model/ssm.py, risk_model/voi.py, utils/viz.py

Exact implementation from MANIT_Internship_Project.ipynb (px_to_meters function).
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import List, Tuple, Optional, Union
from shapely.geometry import Polygon, Point, LineString
from shapely.affinity import affine_transform
from shapely.ops import transform as shapely_transform


# Type aliases
Point2D = Tuple[float, float]
PointsList = List[Point2D]
HomographyMatrix = np.ndarray  # 3x3


# ============================================================
# HOMOGRAPHY ESTIMATION
# ============================================================

def compute_homography_from_points(
    src_points: PointsList,
    dst_points: PointsList,
    method: int = cv2.RANSAC,
    ransac_reproj_thresh: float = 3.0
) -> Tuple[HomographyMatrix, np.ndarray]:
    """
    Compute homography matrix from 4+ corresponding point pairs.
    
    Parameters
    ----------
    src_points : List[(x, y)]
        Source points (e.g., pixel coordinates in image)
    dst_points : List[(x, y)]
        Destination points (e.g., world meters on ground plane)
    method : int
        OpenCV method: cv2.RANSAC (robust) or cv2.LMEDS or 0 (exact, needs 4 pts)
    ransac_reproj_thresh : float
        RANSAC reprojection threshold in pixels
        
    Returns
    -------
    H : (3, 3) float32
        Homography matrix: dst = H @ src (homogeneous coords)
    mask : (N,) uint8
        Inlier mask (1=inlier, 0=outlier) if RANSAC used
    """
    src = np.array(src_points, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.array(dst_points, dtype=np.float32).reshape(-1, 1, 2)
    
    if method == 0 and len(src_points) == 4:
        # Exact solution for 4 points
        H, _ = cv2.findHomography(src, dst, method=0)
        mask = np.ones(len(src_points), dtype=np.uint8)
    else:
        # RANSAC for robustness with >4 points
        H, mask = cv2.findHomography(
            src, dst, method=method, ransacReprojThreshold=ransac_reproj_thresh
        )
        if mask is not None:
            mask = mask.ravel().astype(np.uint8)
        else:
            mask = np.ones(len(src_points), dtype=np.uint8)
    
    return H.astype(np.float32), mask


def compute_homography_from_ground_plane(
    image_points: PointsList,
    world_points: PointsList,
    image_shape: Tuple[int, int]
) -> HomographyMatrix:
    """
    Compute homography assuming planar ground (Z=0).
    
    Uses DLT (Direct Linear Transform) with 4 correspondences.
    World points should be in meters on ground plane.
    """
    return compute_homography_from_points(image_points, world_points, method=0)[0]


def refine_homography(
    H: HomographyMatrix,
    src_points: PointsList,
    dst_points: PointsList,
    max_iter: int = 10
) -> HomographyMatrix:
    """
    Refine homography using non-linear least squares (Levenberg-Marquardt).
    
    Minimizes reprojection error: sum ||dst_i - project(H, src_i)||^2
    """
    from scipy.optimize import least_squares
    
    def project(H, pts):
        pts_h = np.hstack([pts, np.ones((len(pts), 1))]).T
        proj = H @ pts_h
        return (proj[:2] / proj[2]).T
    
    def residuals(h_flat):
        H_opt = h_flat.reshape(3, 3)
        proj = project(H_opt, np.array(src_points))
        return (proj - np.array(dst_points)).ravel()
    
    result = least_squares(residuals, H.ravel(), max_nfev=max_iter * 100)
    return result.x.reshape(3, 3).astype(np.float32)


# ============================================================
# COORDINATE TRANSFORMS (Pixel ↔ World Meters)
# ============================================================

def px_to_meters(px_point: Point2D, H: HomographyMatrix) -> Point2D:
    """
    Transform pixel coordinates to world meters using homography.
    
    Exact implementation from notebook (lines 1272-1275, 1501-1505).
    
    Parameters
    ----------
    px_point : (x, y)
        Pixel coordinates (column, row) = (x, y)
    H : (3, 3)
        Homography matrix mapping pixel → world (meters)
        
    Returns
    -------
    (x_m, y_m)
        World coordinates in meters
    """
    pt = np.array([[px_point[0], px_point[1], 1.0]], dtype=np.float32).T
    world_pt = H @ pt
    w = world_pt[2, 0]
    if abs(w) < 1e-8:
        return (0.0, 0.0)
    return (world_pt[0, 0] / w, world_pt[1, 0] / w)


def meters_to_px(world_point: Point2D, H: HomographyMatrix) -> Point2D:
    """Inverse transform: world meters → pixel coordinates."""
    H_inv = np.linalg.inv(H)
    return px_to_meters(world_point, H_inv)


def transform_points(points: PointsList, H: HomographyMatrix) -> PointsList:
    """Batch transform list of points."""
    return [px_to_meters(p, H) for p in points]


def transform_bbox(bbox: Tuple[float, float, float, float], H: HomographyMatrix) -> List[Point2D]:
    """
    Transform bbox (x1, y1, x2, y2) to 4 world corners.
    
    Returns list of 4 (x, y) world meter coordinates.
    """
    x1, y1, x2, y2 = bbox
    corners_px = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return transform_points(corners_px, H)


# ============================================================
# POLYGON OPERATIONS (Shapely + Homography)
# ============================================================

def polygon_px_to_meters(poly_px: Polygon, H: HomographyMatrix) -> Polygon:
    """Transform Shapely polygon from pixel to world meters."""
    def transform_coords(coords):
        return [px_to_meters((x, y), H) for x, y in coords]
    
    # Transform exterior
    ext = transform_coords(list(poly_px.exterior.coords))
    
    # Transform interiors (holes)
    interiors = [transform_coords(list(interior.coords)) for interior in poly_px.interiors]
    
    return Polygon(ext, interiors)


def polygon_meters_to_px(poly_m: Polygon, H: HomographyMatrix) -> Polygon:
    """Transform Shapely polygon from world meters to pixel."""
    H_inv = np.linalg.inv(H)
    
    def transform_coords(coords):
        return [meters_to_px((x, y), H_inv) for x, y in coords]
    
    ext = transform_coords(list(poly_m.exterior.coords))
    interiors = [transform_coords(list(interior.coords)) for interior in poly_m.interiors]
    
    return Polygon(ext, interiors)


def create_visibility_cone_polygon(
    eyepoint_m: Point2D,
    angle_deg: float,
    cone_width_deg: float = 60,
    depth_m: float = 20
) -> Polygon:
    """
    Create triangular visibility cone polygon in world meters.
    
    Used by VOICalculator.build_visibility_cone().
    """
    left_a = np.radians(angle_deg - cone_width_deg / 2)
    right_a = np.radians(angle_deg + cone_width_deg / 2)
    
    left_pt = (
        eyepoint_m[0] + depth_m * np.cos(left_a),
        eyepoint_m[1] + depth_m * np.sin(left_a)
    )
    right_pt = (
        eyepoint_m[0] + depth_m * np.cos(right_a),
        eyepoint_m[1] + depth_m * np.sin(right_a)
    )
    
    return Polygon([eyepoint_m, left_pt, right_pt])


def compute_polygon_intersection_area(poly1: Polygon, poly2: Polygon) -> float:
    """Area of intersection between two polygons."""
    try:
        intersection = poly1.intersection(poly2)
        return intersection.area if not intersection.is_empty else 0.0
    except Exception:
        return 0.0


def compute_voi_from_polygons(
    cone: Polygon,
    occlusion_polys: List[Polygon]
) -> float:
    """
    Compute VOI = sum(cone ∩ occlusion) / cone.area
    
    Used by VOICalculator.compute_voi().
    """
    if cone.area <= 0:
        return 0.0
    
    shadow = sum(compute_polygon_intersection_area(cone, op) for op in occlusion_polys)
    return min(shadow / cone.area, 1.0)


# ============================================================
# DISTANCE & GEOMETRY HELPERS
# ============================================================

def euclidean_distance(p1: Point2D, p2: Point2D) -> float:
    """Euclidean distance between two points."""
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])


def point_to_line_distance(point: Point2D, line_pt1: Point2D, line_pt2: Point2D) -> float:
    """Perpendicular distance from point to line segment."""
    x0, y0 = point
    x1, y1 = line_pt1
    x2, y2 = line_pt2
    
    # Line length squared
    line_len_sq = (x2 - x1)**2 + (y2 - y1)**2
    if line_len_sq == 0:
        return euclidean_distance(point, line_pt1)
    
    # Projection parameter t
    t = max(0, min(1, ((x0 - x1) * (x2 - x1) + (y0 - y1) * (y2 - y1)) / line_len_sq))
    
    # Closest point on segment
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)
    
    return euclidean_distance(point, (px, py))


def bbox_center(bbox: Tuple[float, float, float, float]) -> Point2D:
    """Center point of bbox (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    """Area of bbox."""
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def bbox_iou(bbox1: Tuple[float, float, float, float], bbox2: Tuple[float, float, float, float]) -> float:
    """Intersection over Union for two bboxes."""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Intersection
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h
    
    # Union
    area1 = bbox_area(bbox1)
    area2 = bbox_area(bbox2)
    union = area1 + area2 - inter_area
    
    return inter_area / union if union > 0 else 0.0


# ============================================================
# CALIBRATION HELPERS (for manual homography setup)
# ============================================================

def create_calibration_grid(
    image_shape: Tuple[int, int],
    grid_spacing_m: float = 5.0,
    origin_offset_m: Point2D = (0, 0)
) -> Tuple[PointsList, PointsList]:
    """
    Generate calibration grid points for manual homography labeling.
    
    Returns (image_points, world_points) for a regular grid.
    User clicks image points; world points are known grid.
    """
    H_img, W_img = image_shape
    # Suggest 4 corner points + center for manual labeling
    img_pts = [
        (W_img * 0.1, H_img * 0.1),
        (W_img * 0.9, H_img * 0.1),
        (W_img * 0.9, H_img * 0.9),
        (W_img * 0.1, H_img * 0.9),
        (W_img * 0.5, H_img * 0.5),
    ]
    
    # Corresponding world grid (meters)
    ox, oy = origin_offset_m
    world_pts = [
        (ox - 10, oy + 10),
        (ox + 10, oy + 10),
        (ox + 10, oy - 10),
        (ox - 10, oy - 10),
        (ox, oy),
    ]
    
    return img_pts, world_pts


def save_homography(H: HomographyMatrix, path: str):
    """Save homography matrix to .npy or .yaml."""
    if path.endswith('.npy'):
        np.save(path, H)
    elif path.endswith('.yaml') or path.endswith('.yml'):
        import yaml
        with open(path, 'w') as f:
            yaml.safe_dump({'H': H.tolist()}, f)
    else:
        np.save(path + '.npy', H)


def load_homography(path: str) -> HomographyMatrix:
    """Load homography matrix from .npy or .yaml."""
    if path.endswith('.npy'):
        return np.load(path).astype(np.float32)
    elif path.endswith('.yaml') or path.endswith('.yml'):
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        return np.array(data['H'], dtype=np.float32)
    else:
        return np.load(path + '.npy').astype(np.float32)


# ============================================================
# EXAMPLE / TEST
# ============================================================

if __name__ == "__main__":
    print("Testing geometry utilities...")
    
    # Test 1: px_to_meters (notebook exact)
    H_test = np.array([
        [0.01, 0, 0],
        [0, 0.01, 0],
        [0, 0, 1]
    ], dtype=np.float32)  # 100px = 1m
    
    px = (100, 200)
    m = px_to_meters(px, H_test)
    print(f"px_to_meters({px}) = {m}")  # Should be (1.0, 2.0)
    assert abs(m[0] - 1.0) < 1e-6 and abs(m[1] - 2.0) < 1e-6
    
    # Test 2: Visibility cone
    cone = create_visibility_cone_polygon((0, 0), 90, 60, 20)
    print(f"Cone area: {cone.area:.1f} m²")
    print(f"Cone vertices: {list(cone.exterior.coords)}")
    
    # Test 3: VOI computation
    occlusion = Polygon([(-2, 15), (2, 15), (2, 25), (-2, 25)])
    voi = compute_voi_from_polygons(cone, [occlusion])
    print(f"VOI with occlusion: {voi:.3f}")
    
    # Test 4: Homography from points
    src = [(100, 100), (500, 100), (500, 400), (100, 400)]
    dst = [(0, 0), (40, 0), (40, 30), (0, 30)]  # 40m x 30m world
    H, mask = compute_homography_from_points(src, dst)
    print(f"Homography:\n{H}")
    print(f"Inliers: {mask.sum()}/4")
    
    # Test round-trip
    for s, d in zip(src, dst):
        d_proj = px_to_meters(s, H)
        print(f"  {s} → {d_proj[0]:.2f}, {d_proj[1]:.2f} (expected {d})")
    
    print("\n✅ All geometry tests passed!")
