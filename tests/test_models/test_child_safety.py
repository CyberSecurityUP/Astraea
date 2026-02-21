"""Tests for the child safety triage policy engine."""

from astraea.models.child_safety.policy import (
    AGE_THRESHOLD_CONSERVATIVE,
    AGE_THRESHOLD_ESCALATE,
    NSFW_THRESHOLD_CRITICAL,
    NSFW_THRESHOLD_HIGH,
    NSFW_THRESHOLD_LOW,
    UNCERTAINTY_THRESHOLD,
    TriageDecision,
    evaluate_child_safety,
)


class TestTriageDecision:
    def test_dataclass_fields(self):
        d = TriageDecision(
            risk_level="clear",
            policy_applied="test",
            requires_human_review=False,
            nsfw_score=0.1,
            age_estimate=30.0,
            age_confidence=0.9,
            reasoning="ok",
        )
        assert d.risk_level == "clear"
        assert d.requires_human_review is False


class TestEvaluateChildSafety:
    """Test all 5 rules of the conservative policy engine."""

    # Rule 1: Critical NSFW → escalate regardless of age
    def test_rule1_critical_nsfw_escalates(self):
        result = evaluate_child_safety(nsfw_score=0.95, age_estimate=40.0, age_confidence=0.9)
        assert result.risk_level == "escalate"
        assert result.policy_applied == "nsfw_critical"
        assert result.requires_human_review is True

    def test_rule1_critical_nsfw_no_age(self):
        result = evaluate_child_safety(nsfw_score=0.92, age_estimate=None, age_confidence=None)
        assert result.risk_level == "escalate"

    # Rule 2: High NSFW + young age → escalate
    def test_rule2_high_nsfw_young_age(self):
        result = evaluate_child_safety(nsfw_score=0.75, age_estimate=20.0, age_confidence=0.8)
        assert result.risk_level == "escalate"
        assert result.policy_applied == "nsfw_high_age_young"

    def test_rule2_high_nsfw_old_age_no_escalate(self):
        result = evaluate_child_safety(nsfw_score=0.75, age_estimate=35.0, age_confidence=0.9)
        # Age >= AGE_THRESHOLD_ESCALATE, so Rule 2 should not fire
        assert result.risk_level != "escalate" or result.policy_applied != "nsfw_high_age_young"

    # Rule 3: Moderate NSFW + conservative age threshold → review
    def test_rule3_moderate_nsfw_young_age(self):
        result = evaluate_child_safety(nsfw_score=0.4, age_estimate=20.0, age_confidence=0.8)
        assert result.risk_level == "review"
        assert result.policy_applied == "nsfw_moderate_age_conservative"

    # Rule 4: High uncertainty → review
    def test_rule4_high_uncertainty(self):
        result = evaluate_child_safety(
            nsfw_score=0.1, age_estimate=35.0, age_confidence=0.9,
            uncertainty=0.5,
        )
        assert result.risk_level == "review"
        assert result.policy_applied == "high_uncertainty_failsafe"

    # Rule 5: Low age confidence + moderate NSFW → review
    def test_rule5_low_age_confidence(self):
        result = evaluate_child_safety(
            nsfw_score=0.35, age_estimate=22.0, age_confidence=0.3,
        )
        # Rule 3 would also fire here (NSFW >= 0.3 AND age < 25), so it triggers first
        assert result.requires_human_review is True

    # Default: Clear
    def test_default_clear(self):
        result = evaluate_child_safety(nsfw_score=0.1, age_estimate=40.0, age_confidence=0.9)
        assert result.risk_level == "clear"
        assert result.requires_human_review is False
        assert result.policy_applied == "below_thresholds"

    def test_clear_with_no_age(self):
        result = evaluate_child_safety(nsfw_score=0.1, age_estimate=None, age_confidence=None)
        assert result.risk_level == "clear"

    # Conservative design validation
    def test_conservative_thresholds_are_low(self):
        """Ensure thresholds are set conservatively (low bars for flagging)."""
        assert NSFW_THRESHOLD_LOW <= 0.3
        assert AGE_THRESHOLD_CONSERVATIVE >= 25
        assert AGE_THRESHOLD_ESCALATE >= 30

    def test_all_review_cases_require_human(self):
        """All review/escalate decisions require human review."""
        test_cases = [
            (0.95, 40.0, 0.9, None),   # Rule 1
            (0.75, 20.0, 0.8, None),   # Rule 2
            (0.4, 20.0, 0.8, None),    # Rule 3
            (0.1, 35.0, 0.9, 0.5),     # Rule 4
        ]
        for nsfw, age, age_conf, unc in test_cases:
            result = evaluate_child_safety(nsfw, age, age_conf, unc)
            assert result.requires_human_review is True, (
                f"Case nsfw={nsfw}, age={age} should require human review"
            )
