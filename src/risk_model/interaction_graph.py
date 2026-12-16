"""
VISTA-J Spatial Interaction Graph
Paper Section VII-C: Spatial Interaction Graph for Conflict Analysis

Graph G = (V, E) where:
- V: tracked vehicles (nodes)
- E: active conflict interactions (edges) with risk score as weight
- Edge added if adjusted risk > 0.6
- Edge weight = adjusted risk score
- Visualization: green (low) → yellow (moderate) → red (critical)
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass, field
import numpy as np
import networkx as nx


@dataclass
class GraphEdge:
    """Edge in the spatial interaction graph."""
    u: int              # track_id of vehicle 1
    v: int              # track_id of vehicle 2
    weight: float       # adjusted risk score [0, 1]
    u_pos: Tuple[float, float]   # vehicle 1 position (x, y) in meters
    v_pos: Tuple[float, float]   # vehicle 2 position (x, y) in meters
    ttc: float = float('inf')    # TTC in seconds
    vttc: float = float('inf')   # vTTC in seconds
    voi: float = 0.0             # average VOI of the pair


class SpatialInteractionGraph:
    """
    Spatial Interaction Graph for real-time conflict visualization.
    
    Paper Section VII-C:
    - Nodes: tracked vehicles (ByteTrack IDs)
    - Edges: active conflicts (adjusted risk > 0.6)
    - Edge weight = adjusted risk score
    - Visualization: green → yellow → red based on risk
    - Active Conflict Edges count: up to 23 in dense traffic
    
    Used by VistaJFrameProcessor for dashboard visualization.
    """
    
    # Risk thresholds from paper
    RISK_THRESHOLD = 0.6          # Minimum adjusted risk to add edge
    CONFLICT_RADIUS_M = 15.0      # Max distance for conflict (meters)
    
    # Color mapping for visualization
    COLOR_LOW = (0, 255, 0)       # Green
    COLOR_MED = (0, 255, 255)     # Yellow
    COLOR_HIGH = (0, 0, 255)      # Red
    
    def __init__(self, risk_threshold: float = 0.6, conflict_radius_m: float = 15.0):
        self.risk_threshold = risk_threshold
        self.conflict_radius_m = conflict_radius_m
        self.graph = nx.Graph()
    
    def build(
        self,
        tracks: Dict[int, Dict],           # track_id -> {track_id, pos_m, voi, class_id, ...}
        ssms: Dict[Tuple[int, int], Dict], # (id1, id2) -> {TTC, vTTC, DRAC, VOI, adjusted_risk, ...}
    ) -> nx.Graph:
        """
        Build interaction graph from current frame tracks and pairwise SSMs.
        
        Parameters
        ----------
        tracks : Dict[track_id, Dict]
            Vehicle states with keys: track_id, pos_m (x,y), voi, class_id, etc.
        ssms : Dict[(id1, id2), Dict]
            Pairwise SSM features with keys: adjusted_risk, TTC, vTTC, DRAC, VOI, etc.
            
        Returns
        -------
        networkx.Graph
            Undirected graph with vehicles as nodes and conflicts as weighted edges
        """
        self.graph.clear()
        
        # Add nodes (vehicles)
        for tid, track in tracks.items():
            self.graph.add_node(
                tid,
                pos=track.get("pos_m", (0, 0)),
                voi=track.get("voi", 0.0),
                class_id=track.get("class_id", -1),
            )
        
        # Add edges for conflict pairs
        for (id1, id2), ssm in ssms.items():
            if id1 not in tracks or id2 not in tracks:
                continue
            
            adjusted_risk = ssm.get("adjusted_risk", 0.0)
            
            # Only add edge if risk exceeds threshold
            if adjusted_risk < self.risk_threshold:
                continue
            
            # Distance check (redundant if SSM already filtered by 15m)
            pos1 = tracks[id1].get("pos_m", (0, 0))
            pos2 = tracks[id2].get("pos_m", (0, 0))
            dist = np.linalg.norm(np.array(pos1) - np.array(pos2))
            if dist > self.conflict_radius_m:
                continue
            
            # Get SSM values for edge attributes
            ttc = ssm.get("TTC", float('inf'))
            vttc = ssm.get("vTTC", float('inf'))
            voi = ssm.get("VOI", 0.0)
            drac = ssm.get("DRAC", 0.0)
            pet = ssm.get("PET", float('inf'))
            
            # Add edge with all relevant attributes
            self.graph.add_edge(
                id1, id2,
                weight=adjusted_risk,
                ttc=ttc,
                vttc=vttc,
                voi=voi,
                drac=drac,
                pet=pet,
                distance=np.linalg.norm(np.array(pos1) - np.array(pos2)),
            )
        
        return self.graph
    
    def get_edge_color(self, weight: float) -> Tuple[int, int, int]:
        """Get BGR color for edge based on risk weight."""
        if weight < 0.4:
            return self.COLOR_LOW      # Green
        elif weight < 0.7:
            return self.COLOR_MED      # Yellow
        else:
            return self.COLOR_HIGH     # Red
    
    def get_active_conflict_count(self) -> int:
        """Return number of active conflict edges (Active Conflict Edges count)."""
        return self.graph.number_of_edges()
    
    def get_max_risk(self) -> float:
        """Return maximum edge weight in graph."""
        if self.graph.number_of_edges() == 0:
            return 0.0
        return max(d['weight'] for _, _, d in self.graph.edges(data=True))
    
    def get_conflict_pairs(self) -> List[Tuple[int, int]]:
        """Return list of (track_id1, track_id2) conflict pairs."""
        return list(self.graph.edges())
    
    def get_node_positions(self) -> Dict[int, Tuple[float, float]]:
        """Return {track_id: (x, y)} for all nodes."""
        return {n: data['pos'] for n, data in self.graph.nodes(data=True)}
    
    def get_edge_attributes(self, u: int, v: int) -> Dict:
        """Get all attributes for a specific edge."""
        return self.graph.get_edge_data(u, v, {})
    
    def clear(self):
        """Clear the graph."""
        self.graph.clear()


def create_interaction_graph_from_frame(
    frame_result: "FrameResult",  # From pipeline.core.FrameResult
    risk_threshold: float = 0.6
) -> SpatialInteractionGraph:
    """
    Convenience function to build graph from VistaJFrameProcessor output.
    
    Uses FrameResult fields:
    - tracks_world: vehicle states with pos_m, voi, class_id
    - pair_ssm: list of SSM dicts with adjusted_risk, TTC, vTTC, etc.
    - conflict_pairs: list of (id1, id2) tuples
    """
    graph_builder = SpatialInteractionGraph(risk_threshold=risk_threshold)
    
    # Build tracks dict from frame_result.tracks_world
    tracks = {}
    for tr in frame_result.tracks_world:
        tid = tr.get("track_id")
        if tid is not None:
            tracks[tid] = tr
    
    # Build ssms dict from pair_ssm
    ssms = {}
    for ssm in frame_result.pair_ssm:
        id1 = ssm.get("id1")
        id2 = ssm.get("id2")
        if id1 is not None and id2 is not None:
            ssms[(id1, id2)] = ssm
    
    return graph_builder.build(tracks, ssms)


def draw_interaction_graph(
    frame: np.ndarray,
    graph: SpatialInteractionGraph,
    tracks: Dict[int, Dict],
    H: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Draw interaction graph on frame (for dashboard visualization).
    
    Draws:
    - Nodes: vehicle positions (circles with track IDs)
    - Edges: colored lines between conflicting vehicles (green→yellow→red)
    - Edge labels: risk weight
    """
    import cv2
    from utils.geometry import meters_to_px
    
    img = frame.copy()
    
    # Draw edges first (behind nodes)
    for u, v, data in graph.graph.edges(data=True):
        u_pos = tracks[u].get("pos_m", (0, 0))
        v_pos = tracks[v].get("pos_m", (0, 0))
        
        if H is not None:
            u_px = meters_to_px(u_pos, H)
            v_px = meters_to_px(v_pos, H)
        else:
            # Assume already in pixel coords if no H
            u_px = (int(u_pos[0]), int(u_pos[1]))
            v_px = (int(v_pos[0]), int(v_pos[1]))
        
        weight = data.get("weight", 0.0)
        color = graph.get_edge_color(weight)
        
        cv2.line(img, u_px, v_px, color, 2, cv2.LINE_AA)
        
        # Draw risk label at midpoint
        mid = ((u_px[0] + v_px[0]) // 2, (u_px[1] + v_px[1]) // 2)
        cv2.putText(img, f"{weight:.2f}", mid, 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    
    # Draw nodes
    for tid, track in tracks.items():
        pos = track.get("pos_m", (0, 0))
        if H is not None:
            px = meters_to_px(pos, H)
        else:
            px = (int(pos[0]), int(pos[1]))
        
        cv2.circle(img, px, 6, (255, 255, 255), -1)
        cv2.circle(img, px, 4, (0, 0, 255), -1)
        cv2.putText(img, f"ID{tid}", (px[0]+8, px[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return img


if __name__ == "__main__":
    print("SpatialInteractionGraph module ready")
    print("Paper reference: Section VII-C (Spatial Interaction Graph)")
    print("Usage:")
    print("  from src.risk_model.interaction_graph import SpatialInteractionGraph")
    print("  graph = SpatialInteractionGraph()")
    print("  G = graph.build(tracks, ssms)")
    print(f"  Active conflicts: {graph.get_active_conflict_count()}")
