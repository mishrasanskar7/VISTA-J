#!/usr/bin/env python3
"""
tests/test_causal_bn.py
=======================
Unit tests for VISTA-J Causal Bayesian Network.

Tests:
- CBN structure (VOI → Conflict ← Density, Proximity → Conflict)
- CPT matches Paper Table XI exactly
- Prior marginals match Paper Section VIII-C
- VariableElimination inference
- Discretization thresholds (VOI>0.4, Density>60, Proximity<120px)
- Counterfactual queries (do-calculus approximation)
- Explanation generation
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_model.causal_bn import (
    CausalBN,
    CausalEvidence,
    get_causal_bn,
    VOI_NODE,
    DENSITY_NODE,
    PROXIMITY_NODE,
    CONFLICT_NODE,
    VOI_THRESH,
    DENSITY_THRESH,
    PROXIMITY_THRESH,
)

from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="session")
def causal_bn():
    """Causal BN singleton instance."""
    return get_causal_bn()


@pytest.fixture
def evidence_factory():
    """Factory for creating CausalEvidence objects."""
    def _make(voi=0.0, density=0.0, proximity=0.0):
        return CausalEvidence(voi=voi, density=density, proximity=proximity)
    return _make


# ============================================================
# Test Classes
# ============================================================

class TestCausalBNStructure:
    """Test CBN graph structure."""

    def test_graph_structure(self, causal_bn):
        """Verify graph has correct edges: V→C, D→C, P→C."""
        model = causal_bn.model
        
        # Check nodes
        assert set(model.nodes()) == {VOI_NODE, DENSITY_NODE, PROXIMITY_NODE, CONFLICT_NODE}
        
        # Check edges (parents → child)
        edges = set(model.edges())
        expected_edges = {
            (VOI_NODE, CONFLICT_NODE),
            (DENSITY_NODE, CONFLICT_NODE),
            (PROXIMITY_NODE, CONFLICT_NODE),
        }
        assert edges == expected_edges
        
        # Verify it's a DAG
        assert model.check_model() is None  # No exception = valid

    def test_node_names_match_config(self, causal_bn):
        """Node names match configs/causal_bn_cpt.yaml."""
        assert VOI_NODE == "VOI"
        assert DENSITY_NODE == "Density"
        assert PROXIMITY_NODE == "Proximity"
        assert CONFLICT_NODE == "Conflict"


class TestDiscretizationThresholds:
    """Test continuous → discrete conversion thresholds."""

    def test_voi_threshold(self):
        """VOI > 0.4 → V=1 (Obstructed)."""
        assert VOI_THRESH == 0.40
        
        # Test boundary
        evidence_low = CausalEvidence(voi=0.39, density=0, proximity=0)
        evidence_high = CausalEvidence(voi=0.41, density=0, proximity=0)
        
        assert evidence_low.to_discrete()[VOI_NODE] == 0
        assert evidence_high.to_discrete()[VOI_NODE] == 1

    def test_density_threshold(self):
        """Density > 60 → D=1 (High)."""
        assert DENSITY_THRESH == 60
        
        evidence_low = CausalEvidence(voi=0, density=59, proximity=0)
        evidence_high = CausalEvidence(voi=0, density=61, proximity=0)
        
        assert evidence_low.to_discrete()[DENSITY_NODE] == 0
        assert evidence_high.to_discrete()[DENSITY_NODE] == 1

    def test_proximity_threshold(self):
        """Proximity < 120px → P=1 (Dangerous)."""
        assert PROXIMITY_THRESH == 120
        
        evidence_far = CausalEvidence(voi=0, density=0, proximity=121)
        evidence_close = CausalEvidence(voi=0, density=0, proximity=119)
        
        assert evidence_far.to_discrete()[PROXIMITY_NODE] == 0
        assert evidence_close.to_discrete()[PROXIMITY_NODE] == 1


class TestPriorMarginals:
    """Test prior marginal distributions match Paper Section VIII-C."""

    def test_prior_voi(self, causal_bn):
        """P(V=1) = 0.30 per paper Section VIII-C."""
        cpd = causal_bn.model.get_cpds(VOI_NODE)
        # cpd.values = [P(V=0), P(V=1)]
        p_v1 = cpd.values[1]
        assert abs(p_v1 - 0.30) < 1e-6, f"Expected 0.30, got {p_v1}"

    def test_prior_density(self, causal_bn):
        """P(D=1) = 0.40 per paper Section VIII-C."""
        cpd = causal_bn.model.get_cpds(DENSITY_NODE)
        p_d1 = cpd.values[1]
        assert abs(p_d1 - 0.40) < 1e-6, f"Expected 0.40, got {p_d1}"

    def test_prior_proximity(self, causal_bn):
        """P(P=1) = 0.20 per paper Section VIII-C."""
        cpd = causal_bn.model.get_cpds(PROXIMITY_NODE)
        p_p1 = cpd.values[1]
        assert abs(p_p1 - 0.20) < 1e-6, f"Expected 0.20, got {p_p1}"


class TestCPTMatchesPaperTableXI:
    """Test CPT matches Paper Table XI exactly."""

    def test_cpt_shape(self, causal_bn):
        """CPT should have shape (2, 8) for Conflict node."""
        cpd = causal_bn.model.get_cpds(CONFLICT_NODE)
        assert cpd.variable == CONFLICT_NODE
        assert cpd.variable_card == 2
        assert list(cpd.evidence) == [VOI_NODE, DENSITY_NODE, PROXIMITY_NODE]
        assert list(cpd.evidence_card) == [2, 2, 2]
        assert cpd.values.shape == (2, 8)

    def test_cpt_values_match_paper_table_xi(self, causal_bn):
        """CPT values match Paper Table XI exactly.
        
        Paper Table XI: P(Risk=Danger | V, D, P)
        Evidence order: VOI, Density, Proximity (each 0/1)
        8 combinations in order: 000, 001, 010, 011, 100, 101, 110, 111
        """
        cpd = causal_bn.model.get_cpds(CONFLICT_NODE)
        # cpd.values shape: (2, 8) = [P(C=0|...), P(C=1|...)]
        p_danger = cpd.values[1]  # P(Conflict=1 | ...)
        
        # Paper Table XI values: P(Danger | V, D, P)
        expected = np.array([
            0.05,  # V=0, D=0, P=0
            0.60,  # V=0, D=0, P=1
            0.50,  # V=0, D=1, P=0
            0.80,  # V=0, D=1, P=1
            0.60,  # V=1, D=0, P=0
            0.90,  # V=1, D=0, P=1
            0.80,  # V=1, D=1, P=0
            0.99,  # V=1, D=1, P=1 (worst case)
        ])
        
        np.testing.assert_array_almost_equal(p_danger, expected, decimal=2)

    def test_cpt_specific_entries(self, causal_bn):
        """Test specific CPT entries by name."""
        cpd = causal_bn.model.get_cpds(CONFLICT_NODE)
        p_danger = cpd.values[1]
        
        # Row indices: evidence combos in order [V, D, P]
        # 0: 000, 1: 001, 2: 010, 3: 011, 4: 100, 5: 101, 6: 110, 7: 111
        
        # Safest: V=0, D=0, P=0
        assert abs(p_danger[0] - 0.05) < 1e-6
        
        # High proximity only: V=0, D=0, P=1
        assert abs(p_danger[1] - 0.60) < 1e-6
        
        # High density only: V=0, D=1, P=0
        assert abs(p_danger[2] - 0.50) < 1e-6
        
        # High density + high proximity: V=0, D=1, P=1
        assert abs(p_danger[3] - 0.80) < 1e-6
        
        # High VOI only: V=1, D=0, P=0
        assert abs(p_danger[4] - 0.60) < 1e-6
        
        # High VOI + high proximity: V=1, D=0, P=1
        assert abs(p_danger[5] - 0.90) < 1e-6
        
        # High VOI + high density: V=1, D=1, P=0
        assert abs(p_danger[6] - 0.80) < 1e-6
        
        # Worst case: V=1, D=1, P=1
        assert abs(p_danger[7] - 0.99) < 1e-6


class TestInference:
    """Test VariableElimination inference."""

    def test_infer_conflict_prob_worst_case(self, causal_bn):
        """Worst case: VOI>0.4, density>60, proximity<120px → P=0.99."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
        p = causal_bn.infer_conflict_prob(evidence)
        
        assert abs(p - 0.99) < 0.02, f"Expected ~0.99, got {p}"

    def test_infer_conflict_prob_best_case(self, causal_bn):
        """Best case: VOI<0.4, density<60, proximity>120px → P=0.05."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.1, density=30, proximity=200)
        p = causal_bn.infer_conflict_prob(evidence)
        
        assert abs(p - 0.05) < 0.02, f"Expected ~0.05, got {p}"

    def test_infer_conflict_prob_mid_cases(self, causal_bn):
        """Test intermediate cases match CPT."""
        from risk_model.causal_bn import CausalEvidence
        
        # V=0, D=1, P=0 → P(Danger)=0.50
        evidence = CausalEvidence(voi=0.1, density=70, proximity=200)
        p = causal_bn.infer_conflict_prob(evidence)
        assert abs(p - 0.50) < 0.02
        
        # V=1, D=0, P=0 → P(Danger)=0.60
        evidence = CausalEvidence(voi=0.5, density=30, proximity=200)
        p = causal_bn.infer_conflict_prob(evidence)
        assert abs(p - 0.60) < 0.02

    def test_infer_all_nodes(self, causal_bn):
        """Test infer_all returns posteriors for all nodes."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.5, density=70, proximity=80)
        result = causal_bn.infer_all(evidence)
        
        assert set(result.keys()) == {VOI_NODE, DENSITY_NODE, PROXIMITY_NODE, CONFLICT_NODE}
        # Probabilities should sum to 1 for each node
        for node, probs in result.items():
            if isinstance(probs, dict):
                assert abs(sum(probs.values()) - 1.0) < 1e-6


class TestCounterfactualQueries:
    """Test counterfactual (do-calculus) queries."""

    def test_counterfactual_voi_reduction(self, causal_bn):
        """Counterfactual: reducing VOI should reduce conflict probability."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
        p_factual = causal_bn.infer_conflict_prob(evidence)
        p_cf = causal_bn.counterfactual(evidence, {VOI_NODE: 0})
        
        assert p_cf < p_factual, f"Counterfactual ({p_cf}) should be < factual ({p_factual})"

    def test_counterfactual_density_reduction(self, causal_bn):
        """Counterfactual: reducing density should reduce risk."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.5, density=80, proximity=50)
        p_factual = causal_bn.infer_conflict_prob(evidence)
        p_cf = causal_bn.counterfactual(evidence, {DENSITY_NODE: 0})
        
        assert p_cf < p_factual

    def test_counterfactual_proximity_increase(self, causal_bn):
        """Counterfactual: increasing proximity (safer) should reduce risk."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.5, density=70, proximity=50)
        p_factual = causal_bn.infer_conflict_prob(evidence)
        p_cf = causal_bn.counterfactual(evidence, {PROXIMITY_NODE: 0})
        
        assert p_cf < p_factual

    def test_counterfactual_multiple_interventions(self, causal_bn):
        """Multiple simultaneous interventions."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.6, density=80, proximity=50)
        p_factual = causal_bn.infer_conflict_prob(evidence)
        p_cf = causal_bn.counterfactual(evidence, {
            VOI_NODE: 0,
            DENSITY_NODE: 0,
            PROXIMITY_NODE: 0
        })
        
        # All low risk factors → should be near base rate (0.05)
        assert p_cf < p_factual
        assert abs(p_cf - 0.05) < 0.1


class TestExplanationGeneration:
    """Test human-readable explanation generation."""

    def test_explain_conflict_worst_case(self, causal_bn):
        """Explanation for worst-case scenario."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.65, density=85, proximity=80)
        result = causal_bn.explain_conflict(evidence)
        
        assert "conflict_probability" in result
        assert result["conflict_probability"] > 0.9
        assert result["risk_level"] == "HIGH"
        assert len(result["contributing_factors"]) == 3
        assert "counterfactuals" in result
        assert "recommendation" in result
        
        # Check factors mention all three risk factors
        factors_text = " ".join(result["contributing_factors"])
        assert "VOI" in factors_text
        assert "density" in factors_text.lower()
        assert "proximity" in factors_text.lower()

    def test_explain_conflict_best_case(self, causal_bn):
        """Explanation for best-case scenario."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.1, density=30, proximity=200)
        result = causal_bn.explain_conflict(evidence)
        
        assert result["conflict_probability"] < 0.1
        assert result["risk_level"] == "LOW"
        assert len(result["contributing_factors"]) == 0

    def test_explain_conflict_mixed(self, causal_bn):
        """Explanation for mixed risk factors."""
        from risk_model.causal_bn import CausalEvidence
        
        # High VOI, low density, high proximity
        evidence = CausalEvidence(voi=0.6, density=30, proximity=80)
        result = causal_bn.explain_conflict(evidence)
        
        assert 0.3 < result["conflict_probability"] < 0.7
        assert result["risk_level"] == "MEDIUM"
        assert len(result["contributing_factors"]) == 2  # VOI + proximity


class TestSingletonPattern:
    """Test singleton pattern for pipeline integration."""

    def test_singleton_returns_same_instance(self):
        """get_causal_bn() should return same instance."""
        bn1 = get_causal_bn()
        bn2 = get_causal_bn()
        assert bn1 is bn2

    def test_model_reusability(self, causal_bn):
        """Model can be used for multiple inferences."""
        from risk_model.causal_bn import CausalEvidence
        
        # Run multiple inferences
        for i in range(10):
            evidence = CausalEvidence(voi=0.3, density=40, proximity=150)
            p = causal_bn.infer_conflict_prob(evidence)
            assert 0 <= p <= 1


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_boundary_voi_exactly_threshold(self):
        """VOI exactly at 0.40 threshold."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0.40, density=0, proximity=0)
        discrete = evidence.to_discrete()
        assert discrete[VOI_NODE] == 0  # Not > 0.4

        evidence = CausalEvidence(voi=0.400001, density=0, proximity=0)
        discrete = evidence.to_discrete()
        assert discrete[VOI_NODE] == 1  # > 0.4

    def test_boundary_density_exactly_threshold(self):
        """Density exactly at 60 threshold."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0, density=60, proximity=0)
        discrete = evidence.to_discrete()
        assert discrete[DENSITY_NODE] == 0  # Not > 60

        evidence = CausalEvidence(voi=0, density=61, proximity=0)
        discrete = evidence.to_discrete()
        assert discrete[DENSITY_NODE] == 1

    def test_boundary_proximity_exactly_threshold(self):
        """Proximity exactly at 120px threshold."""
        from risk_model.causal_bn import CausalEvidence
        
        evidence = CausalEvidence(voi=0, density=0, proximity=120)
        discrete = evidence.to_discrete()
        assert discrete[PROXIMITY_NODE] == 0  # Not < 120

        evidence = CausalEvidence(voi=0, density=0, proximity=119.999)
        discrete = evidence.to_discrete()
        assert discrete[PROXIMITY_NODE] == 1

    def test_extreme_values(self):
        """Very high/low values handled correctly."""
        from risk_model.causal_bn import CausalEvidence, get_causal_bn
        
        bn = get_causal_bn()
        
        # Extreme high risk
        evidence = CausalEvidence(voi=1.0, density=1000, proximity=0)
        p = bn.infer_conflict_prob(evidence)
        assert 0.99 <= p <= 1.0
        
        # Extreme low risk
        evidence = CausalEvidence(voi=0.0, density=0, proximity=1000)
        p = bn.infer_conflict_prob(evidence)
        assert 0.0 <= p <= 0.1


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
