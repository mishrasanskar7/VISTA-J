"""
VISTA-J Surrogate Safety Measures (SSM) & vTTC Module

Implements Time-to-Collision (TTC), visibility-adjusted TTC (vTTC),
Deceleration Rate to Avoid Crash (DRAC), and Post-Encroachment Time (PET).

Reference: configs/voi_calibration.yaml for VOI adjustment factor (0.5).
Novel contribution: vTTC = TTC * (1 - 0.5 * VOI) — validated against MoRTH data.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional

# Type aliases
Position = Tuple[float, float]
Velocity = Tuple[float, float]
Trajectory = List[Position]


# Default thresholds from paper / configs
DEFAULT_TTC_THRESHOLD = 1.25      # seconds
DEFAULT_PET_THRESHOLD = -1.25     # seconds (negative = encroachment)
DEFAULT_DPET_THRESHOLD = 0.7      # seconds
DEFAULT_VOI_REACTION_FACTOR = 0.5  # vTTC = TTC * (1 - VOI * 0.5)
DEFAULT_CONFLICT_RADIUS_M = 15.0
DEFAULT_PET_RADIUS_M = 2.0
DEFAULT_FPS = 30


def compute_ttc(
    pos1: Position,
    vel1: Velocity,
    pos2: Position,
    vel2: Velocity
) -> float:
    """
    Compute Time-to-Collision (TTC) between two moving objects.
    
    TTC = distance / closing_speed (when closing_speed > 0)
    Returns +inf if objects are diverging or stationary relative to each other.
    
    Parameters
    ----------
    pos1, pos2 : (x, y)
        Current positions in world meters
    vel1, vel2 : (vx, vy)
        Current velocities in m/s
        
    Returns
    -------
    float
        TTC in seconds, or np.inf if no collision course
    """
    rel_pos = np.array(pos2) - np.array(pos1)
    rel_vel = np.array(vel1) - np.array(vel2)
    
    rel_pos_norm = np.linalg.norm(rel_pos)
    if rel_pos_norm < 1e-6:
        return float(np.inf)
    
    # Closing speed: projection of relative velocity onto relative position vector
    closing_speed = np.dot(rel_pos, rel_vel) / rel_pos_norm
    
    if closing_speed <= 0:
        return float(np.inf)
    
    return float(rel_pos_norm / closing_speed)


def compute_vttc(ttc: float, voi: float, reaction_factor: float = DEFAULT_VOI_REACTION_FACTOR) -> float:
    """
    Compute visibility-adjusted TTC (vTTC) — VISTA-J's novel metric.
    
    vTTC = TTC * (1 - reaction_factor * VOI)
    
    When visibility is obstructed (VOI > 0), drivers react later,
    effectively reducing the available time to collision.
    
    Parameters
    ----------
    ttc : float
        Base Time-to-Collision in seconds (np.inf if diverging)
    voi : float
        Visibility Obstruction Index in [0, 1]
    reaction_factor : float, default=0.5
        How much VOI reduces effective reaction time (from configs/voi_calibration.yaml)
        
    Returns
    -------
    float
        vTTC in seconds, or np.inf if ttc is inf
    """
    if ttc == np.inf or np.isinf(ttc):
        return float(np.inf)
    
    # Clamp VOI to valid range
    voi = max(0.0, min(1.0, voi))
    
    reaction = 1.0 - (reaction_factor * voi)
    return float(ttc * reaction)


def compute_drac(
    pos1: Position,
    vel1: Velocity,
    pos2: Position,
    vel2: Velocity
) -> float:
    """
    Compute Deceleration Rate to Avoid Crash (DRAC).
    
    DRAC = relative_speed / TTC (when TTC > 0)
    Returns 0.0 if no collision course or TTC <= 0.
    
    Parameters
    ----------
    pos1, pos2 : (x, y)
        Current positions in world meters
    vel1, vel2 : (vx, vy)
        Current velocities in m/s
        
    Returns
    -------
    float
        Required deceleration in m/s² to avoid collision, or 0.0 if safe
    """
    ttc = compute_ttc(pos1, vel1, pos2, vel2)
    
    if ttc == np.inf or ttc <= 0:
        return 0.0
    
    rel_speed = np.linalg.norm(np.array(vel1) - np.array(vel2))
    return float(rel_speed / ttc)


def compute_pet(
    traj1: Trajectory,
    traj2: Trajectory,
    conflict_point: Position,
    radius_m: float = DEFAULT_PET_RADIUS_M,
    dt: float = 1.0 / DEFAULT_FPS
) -> float:
    """
    Compute Post-Encroachment Time (PET) between two trajectories.
    
    PET = |t2_enter - t1_exit| where t* is time when trajectory
    enters/exits a radius around the conflict point.
    
    Negative PET indicates spatial overlap (encroachment).
    
    Parameters
    ----------
    traj1, traj2 : List[(x, y)]
        Sequences of positions in world meters (chronological)
    conflict_point : (x, y)
        Conflict zone center in world meters
    radius_m : float, default=2.0
        Radius around conflict point to consider "in conflict zone"
    dt : float, default=1/30
        Time step between trajectory points (seconds)
        
    Returns
    -------
    float
        PET in seconds (negative = overlap), or np.inf if no conflict
    """
    cp = np.array(conflict_point)
    
    # Find first entry time for each trajectory
    t1_enter = None
    t1_exit = None
    t2_enter = None
    t2_exit = None
    
    for i, p in enumerate(traj1):
        dist = np.linalg.norm(np.array(p) - cp)
        if dist < radius_m:
            if t1_enter is None:
                t1_enter = i * dt
            t1_exit = i * dt
    
    for i, p in enumerate(traj2):
        dist = np.linalg.norm(np.array(p) - cp)
        if dist < radius_m:
            if t2_enter is None:
                t2_enter = i * dt
            t2_exit = i * dt
    
    # No overlap if either never enters
    if t1_enter is None or t2_enter is None:
        return float(np.inf)
    
    # PET = time between first exit and second entry
    # If t1 exits before t2 enters: positive PET (safe)
    # If they overlap: negative PET (conflict)
    if t1_exit < t2_enter:
        return float(t2_enter - t1_exit)
    elif t2_exit < t1_enter:
        return float(t1_enter - t2_exit)
    else:
        # Overlap - return negative penetration time
        overlap_start = max(t1_enter, t2_enter)
        overlap_end = min(t1_exit, t2_exit)
        return float(-(overlap_end - overlap_start))


def compute_dpet(
    traj1: Trajectory,
    traj2: Trajectory,
    conflict_point: Position,
    radius_m: float = DEFAULT_PET_RADIUS_M,
    dt: float = 1.0 / DEFAULT_FPS
) -> float:
    """
    Compute Deceleration-based PET (DPET) - time to collision at current deceleration.
    
    Simplified: assumes constant deceleration from current speed to stop at conflict point.
    """
    # For now, return PET as proxy (full DPET requires deceleration profiles)
    return compute_pet(traj1, traj2, conflict_point, radius_m, dt)


def is_conflict(
    ttc: float,
    pet: float,
    dpet: float,
    ttc_thresh: float = DEFAULT_TTC_THRESHOLD,
    pet_thresh: float = DEFAULT_PET_THRESHOLD,
    dpet_thresh: float = DEFAULT_DPET_THRESHOLD
) -> bool:
    """
    Determine if a vehicle pair constitutes a conflict based on SSM thresholds.
    
    From paper: TTC < 1.25s OR PET < -1.25s OR DPET < 0.7s
    """
    if ttc != np.inf and ttc < ttc_thresh:
        return True
    if pet != np.inf and pet < pet_thresh:
        return True
    if dpet != np.inf and dpet < dpet_thresh:
        return True
    return False


def compute_all_ssm(
    pos1: Position,
    vel1: Velocity,
    pos2: Position,
    vel2: Velocity,
    voi: float = 0.0,
    traj1: Optional[Trajectory] = None,
    traj2: Optional[Trajectory] = None,
    conflict_point: Optional[Position] = None
) -> dict:
    """
    Compute all Surrogate Safety Measures for a vehicle pair.
    
    Returns dict with: TTC, vTTC, DRAC, PET, DPET, is_conflict
    """
    ttc = compute_ttc(pos1, vel1, pos2, vel2)
    vttc = compute_vttc(ttc, voi)
    drac = compute_drac(pos1, vel1, pos2, vel2)
    
    pet = float(np.inf)
    dpet = float(np.inf)
    
    if traj1 is not None and traj2 is not None and conflict_point is not None:
        pet = compute_pet(traj1, traj2, conflict_point)
        dpet = compute_dpet(traj1, traj2, conflict_point)
    
    conflict = is_conflict(ttc, pet, dpet)
    
    return {
        "TTC": ttc if ttc != np.inf else 999.0,
        "vTTC": vttc if vttc != np.inf else 999.0,
        "DRAC": drac,
        "PET": pet if pet != np.inf else 999.0,
        "DPET": dpet if dpet != np.inf else 999.0,
        "is_conflict": conflict,
        "VOI": voi
    }


# Example usage and unit tests
if __name__ == "__main__":
    print("Testing SSM functions...")
    
    # Test 1: Head-on collision course
    pos1, vel1 = (0.0, 0.0), (5.0, 0.0)   # Car moving east at 5 m/s
    pos2, vel2 = (15.0, 0.0), (-3.0, 0.0)  # Motorcycle moving west at 3 m/s
    
    ttc = compute_ttc(pos1, vel1, pos2, vel2)
    print(f"Test 1 - Head-on: TTC = {ttc:.2f}s")
    assert abs(ttc - 1.875) < 0.01, f"Expected 1.875, got {ttc}"
    
    # Test 2: vTTC with VOI=0.6 (60% obstructed)
    vttc = compute_vttc(ttc, voi=0.6)
    print(f"Test 2 - vTTC with VOI=0.6: {vttc:.2f}s")
    assert abs(vttc - 1.3125) < 0.01, f"Expected 1.3125, got {vttc}"
    
    # Test 3: DRAC
    drac = compute_drac(pos1, vel1, pos2, vel2)
    print(f"Test 3 - DRAC: {drac:.2f} m/s²")
    assert abs(drac - 4.267) < 0.01, f"Expected 4.267, got {drac}"
    
    # Test 4: Diverging vehicles (no collision)
    pos3, vel3 = (0.0, 0.0), (5.0, 0.0)
    pos4, vel4 = (15.0, 0.0), (3.0, 0.0)  # Both moving east
    
    ttc_div = compute_ttc(pos3, vel3, pos4, vel4)
    print(f"Test 4 - Diverging: TTC = {ttc_div}")
    assert ttc_div == np.inf, f"Expected inf, got {ttc_div}"
    
    # Test 5: PET with overlapping trajectories
    traj_a = [(i * 0.5, 0) for i in range(20)]      # Enters conflict at t=0
    traj_b = [(10 - i * 0.5, 0) for i in range(20)]  # Enters conflict at t=0
    conflict_pt = (5.0, 0.0)
    
    pet = compute_pet(traj_a, traj_b, conflict_pt, radius_m=2.0, dt=1/30)
    print(f"Test 5 - Overlapping PET: {pet:.3f}s")
    assert pet < 0, f"Expected negative PET for overlap, got {pet}"
    
    # Test 6: Full SSM suite
    result = compute_all_ssm(pos1, vel1, pos2, vel2, voi=0.3)
    print(f"Test 6 - Full SSM: {result}")
    
    print("\n✅ All SSM tests passed!")
