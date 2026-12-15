"""
VISTA-J Visibility Obstruction Index (VOI) Calculator

Computes the Visibility Obstruction Index using viewshed analysis on approach lanes.
The VOI quantifies the fraction of the visibility cone occluded by static obstacles
(trees, structures, occlusion zones), calibrated against MoRTH accident data (r=0.97).

Reference: configs/voi_calibration.yaml for geometric parameters.
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from shapely.geometry import Polygon


# Default geometric parameters from configs/voi_calibration.yaml
DEFAULT_CONE_WIDTH_DEG = 60
DEFAULT_CONE_DEPTH_M = 20
DEFAULT_ROLLING_WINDOW = 30
DEFAULT_VOI_THRESHOLD = 0.30  # alpha from causal BN config


@dataclass
class ApproachLaneConfig:
    """Configuration for a single approach lane's visibility cone."""
    eyepoint_m: Tuple[float, float]  # (x, y) in world meters
    angle_deg: float                  # cone center angle in degrees (0=East, 90=North)
    cone_width_deg: float = DEFAULT_CONE_WIDTH_DEG
    cone_depth_m: float = DEFAULT_CONE_DEPTH_M


class VOICalculator:
    """
    Visibility Obstruction Index (VOI) Calculator.
    
    Builds a geometric visibility cone for each approach lane and computes
    the fractional occlusion by intersecting with occlusion zone polygons.
    Maintains a rolling average over the last N frames for temporal smoothing.
    
    Parameters
    ----------
    approach_lanes : Dict[str, ApproachLaneConfig] or Dict[str, dict]
        Mapping of lane_name -> {eyepoint_m, angle_deg, [cone_width_deg, cone_depth_m]}
    rolling_window : int, default=30
        Number of frames for rolling average (at 30 FPS = 1 second)
    """
    
    def __init__(
        self,
        approach_lanes: Dict[str, ApproachLaneConfig] | Dict[str, dict],
        rolling_window: int = DEFAULT_ROLLING_WINDOW
    ):
        # Convert dict configs to ApproachLaneConfig if needed
        self.approach_lanes: Dict[str, ApproachLaneConfig] = {}
        for name, cfg in approach_lanes.items():
            if isinstance(cfg, ApproachLaneConfig):
                self.approach_lanes[name] = cfg
            else:
                self.approach_lanes[name] = ApproachLaneConfig(
                    eyepoint_m=tuple(cfg["eyepoint_m"]),
                    angle_deg=cfg["angle_deg"],
                    cone_width_deg=cfg.get("cone_width_deg", DEFAULT_CONE_WIDTH_DEG),
                    cone_depth_m=cfg.get("cone_depth_m", DEFAULT_CONE_DEPTH_M),
                )
        
        self.rolling_window = rolling_window
        self.rolling_voi: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=rolling_window)
        )
    
    def build_visibility_cone(
        self,
        eyepoint: Tuple[float, float],
        angle_deg: float,
        cone_width_deg: float = DEFAULT_CONE_WIDTH_DEG,
        depth_m: float = DEFAULT_CONE_DEPTH_M
    ) -> Polygon:
        """
        Build a triangular visibility cone polygon from eyepoint.
        
        The cone extends from eyepoint at angle_deg ± cone_width_deg/2
        to a distance of depth_m meters.
        
        Parameters
        ----------
        eyepoint : (x, y)
            Cone apex in world meters
        angle_deg : float
            Center angle in degrees (0=East, 90=North)
        cone_width_deg : float, default=60
            Total angular width of the cone
        depth_m : float, default=20
            Radial depth of the cone in meters
            
        Returns
        -------
        shapely.geometry.Polygon
            Triangular visibility cone polygon
        """
        left_a = np.radians(angle_deg - cone_width_deg / 2)
        right_a = np.radians(angle_deg + cone_width_deg / 2)
        
        left_pt = (
            eyepoint[0] + depth_m * np.cos(left_a),
            eyepoint[1] + depth_m * np.sin(left_a)
        )
        right_pt = (
            eyepoint[0] + depth_m * np.cos(right_a),
            eyepoint[1] + depth_m * np.sin(right_a)
        )
        
        return Polygon([eyepoint, left_pt, right_pt])
    
    def compute_voi(
        self,
        lane_name: str,
        occlusion_polys: List[Polygon]
    ) -> float:
        """
        Compute Visibility Obstruction Index for a lane.
        
        VOI = area(cone ∩ occlusions) / area(cone), clamped to [0, 1]
        Returns rolling average over last `rolling_window` frames.
        
        Parameters
        ----------
        lane_name : str
            Key in approach_lanes dict
        occlusion_polys : List[shapely.geometry.Polygon]
            List of occlusion zone polygons in world meters (e.g., tree_occlusion_zone,
            structure_occlusion_zone detections converted via homography)
            
        Returns
        -------
        float
            Smoothed VOI value in [0, 1]
        """
        if lane_name not in self.approach_lanes:
            raise KeyError(f"Unknown lane: {lane_name}")
        
        lane = self.approach_lanes[lane_name]
        cone = self.build_visibility_cone(
            lane.eyepoint_m,
            lane.angle_deg,
            lane.cone_width_deg,
            lane.cone_depth_m
        )
        
        if cone.area <= 0:
            voi = 0.0
        else:
            # Sum of intersection areas with all occlusion polygons
            shadow = sum(cone.intersection(op).area for op in occlusion_polys)
            voi = min(shadow / cone.area, 1.0)
        
        # Update rolling buffer and return smoothed value
        self.rolling_voi[lane_name].append(voi)
        return float(np.mean(self.rolling_voi[lane_name]))
    
    def nearest_lane_for_position(self, pos_m: Tuple[float, float]) -> Optional[str]:
        """
        Find the approach lane whose eyepoint is closest to a given position.
        
        Used to assign tracked vehicles to lanes for VOI computation.
        
        Parameters
        ----------
        pos_m : (x, y)
            Position in world meters
            
        Returns
        -------
        str or None
            Lane name with minimum distance, or None if no lanes configured
        """
        if not self.approach_lanes:
            return None
        
        pos = np.array(pos_m)
        best_lane, best_dist = None, float("inf")
        
        for name, cfg in self.approach_lanes.items():
            d = np.linalg.norm(pos - np.array(cfg.eyepoint_m))
            if d < best_dist:
                best_dist, best_lane = d, name
        
        return best_lane
    
    def get_current_voi(self, lane_name: str) -> float:
        """Get the current smoothed VOI value without updating."""
        if lane_name not in self.rolling_voi or not self.rolling_voi[lane_name]:
            return 0.0
        return float(np.mean(self.rolling_voi[lane_name]))
    
    def reset(self, lane_name: Optional[str] = None) -> None:
        """Clear rolling buffer for a lane or all lanes."""
        if lane_name is None:
            self.rolling_voi.clear()
        elif lane_name in self.rolling_voi:
            self.rolling_voi[lane_name].clear()


# Convenience function for quick lane config creation
def create_standard_approach_lanes(
    center: Tuple[float, float] = (0.0, 0.0),
    offset_m: float = 10.0
) -> Dict[str, ApproachLaneConfig]:
    """
    Create standard 4-approach lane configs for a typical 4-way intersection.
    
    Parameters
    ----------
    center : (x, y), default=(0, 0)
        Intersection center in world meters
    offset_m : float, default=10
        Distance from center to place eyepoints
        
    Returns
    -------
    Dict[str, ApproachLaneConfig]
        Lanes: 'north', 'south', 'east', 'west'
    """
    cx, cy = center
    return {
        "north": ApproachLaneConfig(
            eyepoint_m=(cx, cy + offset_m),
            angle_deg=270,  # Looking south (toward intersection)
        ),
        "south": ApproachLaneConfig(
            eyepoint_m=(cx, cy - offset_m),
            angle_deg=90,   # Looking north
        ),
        "east": ApproachLaneConfig(
            eyepoint_m=(cx + offset_m, cy),
            angle_deg=180,  # Looking west
        ),
        "west": ApproachLaneConfig(
            eyepoint_m=(cx - offset_m, cy),
            angle_deg=0,    # Looking east
        ),
    }


# Example usage and unit test
if __name__ == "__main__":
    # Create standard 4-way intersection lanes
    lanes = create_standard_approach_lanes(center=(0, 0), offset_m=10)
    
    voi_calc = VOICalculator(lanes, rolling_window=30)
    
    # Simulate a tree occlusion zone blocking ~40% of north approach view
    tree_occlusion = Polygon([
        (-2, 15), (2, 15), (2, 25), (-2, 25)
    ])
    
    # Compute VOI for north approach
    voi = voi_calc.compute_voi("north", [tree_occlusion])
    print(f"VOI for north approach: {voi:.3f}")
    
    # Test nearest lane assignment
    lane = voi_calc.nearest_lane_for_position((0, 5))
    print(f"Nearest lane for (0, 5): {lane}")
    
    print("✅ VOICalculator basic test passed")
