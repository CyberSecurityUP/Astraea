"""
Conservative child safety triage policy engine.

ETHICAL DESIGN PRINCIPLES:
- This module does NOT handle, collect, generate, or process CSAM.
- It uses generic NSFW classification + apparent age estimation.
- Thresholds are deliberately conservative (high false-positive tolerance)
  to minimize false negatives in child safety contexts.
- All uncertain cases default to human review (fail-safe).
- Human reviewers operate in secure, audited environments.
"""
from __future__ import annotations


from dataclasses import dataclass


@dataclass
class TriageDecision:
    risk_level: str  # "clear", "review", "escalate"
    policy_applied: str
    requires_human_review: bool
    nsfw_score: float
    age_estimate: float | None
    age_confidence: float | None
    reasoning: str


# Conservative thresholds — intentionally sensitive
NSFW_THRESHOLD_LOW = 0.3
NSFW_THRESHOLD_HIGH = 0.7
NSFW_THRESHOLD_CRITICAL = 0.9
AGE_THRESHOLD_CONSERVATIVE = 25  # Flag if apparent age < 25 (deliberately high)
AGE_THRESHOLD_ESCALATE = 30  # Escalate if apparent age < 30 AND high NSFW
UNCERTAINTY_THRESHOLD = 0.4  # High uncertainty triggers review


def evaluate_child_safety(
    nsfw_score: float,
    age_estimate: float | None,
    age_confidence: float | None,
    uncertainty: float | None = None,
) -> TriageDecision:
    """
    Apply conservative child safety triage policy.

    Decision matrix:
    - NSFW >= 0.9 (any age): ESCALATE (quarantine + immediate review)
    - NSFW >= 0.7 AND age < 30: ESCALATE
    - NSFW >= 0.3 AND age < 25: REVIEW (flag for human review)
    - High uncertainty on age/NSFW: REVIEW
    - Otherwise: CLEAR
    """
    # Rule 1: Critical NSFW score — escalate regardless of age
    if nsfw_score >= NSFW_THRESHOLD_CRITICAL:
        return TriageDecision(
            risk_level="escalate",
            policy_applied="nsfw_critical",
            requires_human_review=True,
            nsfw_score=nsfw_score,
            age_estimate=age_estimate,
            age_confidence=age_confidence,
            reasoning=f"NSFW score {nsfw_score:.2f} >= {NSFW_THRESHOLD_CRITICAL} (critical threshold). "
            "Automatic escalation regardless of age.",
        )

    # Rule 2: High NSFW + potentially young subject
    if nsfw_score >= NSFW_THRESHOLD_HIGH and age_estimate is not None and age_estimate < AGE_THRESHOLD_ESCALATE:
        return TriageDecision(
            risk_level="escalate",
            policy_applied="nsfw_high_age_young",
            requires_human_review=True,
            nsfw_score=nsfw_score,
            age_estimate=age_estimate,
            age_confidence=age_confidence,
            reasoning=f"NSFW score {nsfw_score:.2f} >= {NSFW_THRESHOLD_HIGH} AND "
            f"estimated age {age_estimate:.0f} < {AGE_THRESHOLD_ESCALATE}.",
        )

    # Rule 3: Moderate NSFW + young-looking subject
    if nsfw_score >= NSFW_THRESHOLD_LOW and age_estimate is not None and age_estimate < AGE_THRESHOLD_CONSERVATIVE:
        return TriageDecision(
            risk_level="review",
            policy_applied="nsfw_moderate_age_conservative",
            requires_human_review=True,
            nsfw_score=nsfw_score,
            age_estimate=age_estimate,
            age_confidence=age_confidence,
            reasoning=f"NSFW score {nsfw_score:.2f} >= {NSFW_THRESHOLD_LOW} AND "
            f"estimated age {age_estimate:.0f} < {AGE_THRESHOLD_CONSERVATIVE} (conservative).",
        )

    # Rule 4: High uncertainty — fail-safe to human review
    if uncertainty is not None and uncertainty >= UNCERTAINTY_THRESHOLD:
        return TriageDecision(
            risk_level="review",
            policy_applied="high_uncertainty_failsafe",
            requires_human_review=True,
            nsfw_score=nsfw_score,
            age_estimate=age_estimate,
            age_confidence=age_confidence,
            reasoning=f"Model uncertainty {uncertainty:.2f} >= {UNCERTAINTY_THRESHOLD}. "
            "Fail-safe: routing to human review.",
        )

    # Rule 5: Low age confidence — fail-safe
    if age_confidence is not None and age_confidence < 0.5 and nsfw_score >= NSFW_THRESHOLD_LOW:
        return TriageDecision(
            risk_level="review",
            policy_applied="low_age_confidence_failsafe",
            requires_human_review=True,
            nsfw_score=nsfw_score,
            age_estimate=age_estimate,
            age_confidence=age_confidence,
            reasoning=f"Age confidence {age_confidence:.2f} < 0.5 with NSFW score {nsfw_score:.2f}. "
            "Low confidence on age: routing to human review.",
        )

    # Default: Clear
    return TriageDecision(
        risk_level="clear",
        policy_applied="below_thresholds",
        requires_human_review=False,
        nsfw_score=nsfw_score,
        age_estimate=age_estimate,
        age_confidence=age_confidence,
        reasoning="Content below all triage thresholds. No flags raised.",
    )
