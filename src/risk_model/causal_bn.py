"""
VISTA-J Causal Bayesian Network for Explainable Conflict Attribution

Implements the CBN from the paper with VariableElimination inference.
Structure: VOI → Conflict ← Density, Proximity → Conflict
CPT from Paper Table XI (Section VIII-D) + configs/causal_bn_cpt.yaml

Key result: P(Conflict | VOI>0.4, Density>60, Proximity<120px) = 0.99
"""

from __future__ import annotations

from typing import Dict, Optional
from dataclasses import dataclass

import numpy as np
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


# Node names (match configs/causal_bn_cpt.yaml)
VOI_NODE = "VOI"
DENSITY_NODE = "Density"
PROXIMITY_NODE = "Proximity"
CONFLICT_NODE = "Conflict"


# Discretization thresholds from paper / causal_bn_cpt.yaml
VOI_THRESH = 0.40  # High VOI > 0.4
DENSITY_THRESH = 60  # High density > 60 vehicles/km² (or count proxy)
PROXIMITY_THRESH = 120  # Close proximity < 120 px (or meters proxy)


@dataclass
class CausalEvidence:
    """Observed evidence for CBN inference."""

    voi: float  # Continuous VOI in [0, 1]
    density: float  # Vehicle count or density
    proximity: float  # Min pairwise distance (px or m)

    def to_discrete(self) -> Dict[str, int]:
        """Convert continuous observations to CBN states (0=Low, 1=High)."""
        return {
            VOI_NODE: 1 if self.voi > VOI_THRESH else 0,
            DENSITY_NODE: 1 if self.density > DENSITY_THRESH else 0,
            PROXIMITY_NODE: 1 if self.proximity < PROXIMITY_THRESH else 0,
        }


class CausalBN:
    """
    Causal Bayesian Network for conflict probability inference.

    Graph: VOI → Conflict ← Density
           Proximity → Conflict

    CPT from Paper Table XI (Section VIII-D):
    P(Conflict=1 | VOI, Density, Proximity) =
        0.05 if V=0,D=0,P=0
        0.60 if V=0,D=0,P=1
        0.50 if V=0,D=1,P=0
        0.80 if V=0,D=1,P=1
        0.60 if V=1,D=0,P=0
        0.90 if V=1,D=0,P=1
        0.80 if V=1,D=1,P=0
        0.99 if V=1,D=1,P=1
    """

    def __init__(self):
        self.model = self._build_model()
        self.infer = VariableElimination(self.model)

    def _build_model(self) -> BayesianNetwork:
        # Structure: three parents → Conflict
        model = BayesianNetwork(
            [
                (VOI_NODE, CONFLICT_NODE),
                (DENSITY_NODE, CONFLICT_NODE),
                (PROXIMITY_NODE, CONFLICT_NODE),
            ]
        )

        # Prior CPDs (marginals) from Paper Section VIII-C
        # P(V=1) = 0.30, P(D=1) = 0.40, P(P=1) = 0.20
        cpd_voi = TabularCPD(VOI_NODE, 2, [[0.70], [0.30]])  # P(VOI): [P(V=0), P(V=1)]
        cpd_density = TabularCPD(
            DENSITY_NODE, 2, [[0.60], [0.40]]
        )  # P(Density): [P(D=0), P(D=1)]
        cpd_prox = TabularCPD(
            PROXIMITY_NODE, 2, [[0.80], [0.20]]
        )  # P(Proximity): [P(P=0), P(P=1)]

        # Conflict CPT: P(Conflict | VOI, Density, Proximity)
        # Evidence order: VOI, Density, Proximity (matching BayesianNetwork edges)
        # 8 combinations: [V=0,D=0,P=0], [V=0,D=0,P=1], [V=0,D=1,P=0], [V=0,D=1,P=1],
        #                 [V=1,D=0,P=0], [V=1,D=0,P=1], [V=1,D=1,P=0], [V=1,D=1,P=1]
        # Values: [P(Conflict=0), P(Conflict=1)] for each combo
        conflict_values = np.array(
            [
                [0.95, 0.05],  # V=0, D=0, P=0
                [0.40, 0.60],  # V=0, D=0, P=1
                [0.50, 0.50],  # V=0, D=1, P=0
                [0.20, 0.80],  # V=0, D=1, P=1
                [0.40, 0.60],  # V=1, D=0, P=0
                [0.10, 0.90],  # V=1, D=0, P=1
                [0.20, 0.80],  # V=1, D=1, P=0
                [0.01, 0.99],  # V=1, D=1, P=1
            ]
        ).T  # pgmpy expects shape (2, 8) = [P(C=0), P(C=1)] for each evidence combo

        cpd_conflict = TabularCPD(
            CONFLICT_NODE,
            2,
            conflict_values,
            evidence=[VOI_NODE, DENSITY_NODE, PROXIMITY_NODE],
            evidence_card=[2, 2, 2],
        )

        model = BayesianNetwork(
            [
                (VOI_NODE, CONFLICT_NODE),
                (DENSITY_NODE, CONFLICT_NODE),
                (PROXIMITY_NODE, CONFLICT_NODE),
            ]
        )

        model.add_cpds(cpd_voi, cpd_density, cpd_prox, cpd_conflict)
        model.check_model()
        return model

    def infer_conflict_prob(self, evidence: CausalEvidence) -> float:
        """
        Compute P(Conflict=1 | evidence).

        Returns
        -------
        float
            Posterior probability of conflict in [0, 1]
        """
        discrete = evidence.to_discrete()
        result = self.infer.query(
            variables=[CONFLICT_NODE], evidence=discrete, show_progress=False
        )
        # result.values = [P(Conflict=0), P(Conflict=1)]
        return float(result.values[1])

    def infer_all(self, evidence: CausalEvidence) -> Dict[str, float]:
        """Return full posterior distribution for all nodes."""
        discrete = evidence.to_discrete()
        posteriors = {k: float(v) for k, v in discrete.items()}

        all_nodes = [VOI_NODE, DENSITY_NODE, PROXIMITY_NODE, CONFLICT_NODE]
        query_vars = [node for node in all_nodes if node not in discrete]

        if query_vars:
            result = self.infer.query(
                variables=query_vars,
                evidence=discrete,
                show_progress=False,
            )
            if len(query_vars) == 1:
                posteriors[query_vars[0]] = float(result.values[1])
            else:
                for node in query_vars:
                    node_res = self.infer.query(
                        variables=[node],
                        evidence=discrete,
                        show_progress=False,
                    )
                    posteriors[node] = float(node_res.values[1])

        return posteriors

    def counterfactual(
        self, evidence: CausalEvidence, intervention: Dict[str, int]
    ) -> float:
        """
        Counterfactual query: P(Conflict=1 | evidence, do(intervention)).

        Example: intervention = {VOI_NODE: 0} → "what if occlusion removed?"

        Note: This is an approximation using do-calculus via evidence override.
        True counterfactuals require a Structural Causal Model (SCM).
        """
        discrete = evidence.to_discrete()
        discrete.update(intervention)  # Override with intervention

        result = self.infer.query(
            variables=[CONFLICT_NODE], evidence=discrete, show_progress=False
        )
        return float(result.values[1])

    def explain_conflict(self, evidence: CausalEvidence) -> Dict:
        """
        Generate human-readable explanation for conflict probability.

        Returns dict with probability, key factors, and counterfactuals.
        """
        p_conflict = self.infer_conflict_prob(evidence)
        discrete = evidence.to_discrete()

        # Counterfactual: what if VOI lowered?
        p_cf_voi = self.counterfactual(evidence, {VOI_NODE: 0})
        voi_effect = p_conflict - p_cf_voi

        # Counterfactual: what if density lowered?
        p_cf_dens = self.counterfactual(evidence, {DENSITY_NODE: 0})
        dens_effect = p_conflict - p_cf_dens

        # Counterfactual: what if proximity increased?
        p_cf_prox = self.counterfactual(evidence, {PROXIMITY_NODE: 0})
        prox_effect = p_conflict - p_cf_prox

        factors = []
        if discrete[VOI_NODE] == 1:
            factors.append(
                f"High VOI ({evidence.voi:.2f} > {VOI_THRESH}) → +{voi_effect:.2f} risk"
            )
        if discrete[DENSITY_NODE] == 1:
            factors.append(
                f"High density ({evidence.density:.0f} > {DENSITY_THRESH}) → +{dens_effect:.2f} risk"
            )
        if discrete[PROXIMITY_NODE] == 1:
            factors.append(
                f"Close proximity ({evidence.proximity:.0f} < {PROXIMITY_THRESH}) → +{prox_effect:.2f} risk"
            )

        return {
            "conflict_probability": p_conflict,
            "risk_level": "HIGH"
            if p_conflict > 0.7
            else "MEDIUM"
            if p_conflict > 0.3
            else "LOW",
            "contributing_factors": factors,
            "counterfactuals": {
                "if_voi_reduced": p_cf_voi,
                "if_density_reduced": p_cf_dens,
                "if_proximity_increased": p_cf_prox,
            },
            "recommendation": self._recommendation(
                p_conflict, voi_effect, dens_effect, prox_effect
            ),
        }

    def _recommendation(
        self, p: float, voi_eff: float, dens_eff: float, prox_eff: float
    ) -> str:
        if p < 0.3:
            return "Monitor — no immediate action needed"
        elif p < 0.7:
            max_eff = max(voi_eff, dens_eff, prox_eff)
            if max_eff == voi_eff:
                return "Clear vegetation / remove occlusion zones"
            elif max_eff == dens_eff:
                return "Implement traffic calming / flow control"
            else:
                return "Add turning lanes / increase separation"
        else:
            return "URGENT: Multi-intervention needed (occlusion + flow + geometry)"


# Singleton instance for pipeline
_causal_bn_instance: Optional[CausalBN] = None


def get_causal_bn() -> CausalBN:
    """Get or create singleton CausalBN instance."""
    global _causal_bn_instance
    if _causal_bn_instance is None:
        _causal_bn_instance = CausalBN()
    return _causal_bn_instance


# Example usage
if __name__ == "__main__":
    bn = get_causal_bn()

    # Test case from paper: high VOI, high density, close proximity
    evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
    result = bn.explain_conflict(evidence)

    print(f"Conflict P: {result['conflict_probability']:.3f}")
    print(f"Risk: {result['risk_level']}")
    print(f"Factors: {result['contributing_factors']}")
    print(f"Counterfactuals: {result['counterfactuals']}")
    print(f"Recommendation: {result['recommendation']}")

    # Verify key paper claim: P(conflict | VOI>0.4, density>60, proximity<120) = 0.99
    assert abs(result["conflict_probability"] - 0.99) < 0.02
    print("\n✅ CausalBN matches paper claim (P=0.99)")
