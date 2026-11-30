"""Unit tests for final test-set evaluation and bootstrap confidence intervals."""

import numpy as np

from churn_prediction.models.final_evaluation import stratified_bootstrap_ci


def test_stratified_bootstrap_ci_bounds_and_structure() -> None:
    """Verify stratified bootstrap CIs bracket point estimates validly."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 150 + [1] * 50)
    y_prob = np.where(y_true == 1, rng.uniform(0.35, 0.90, size=200), rng.uniform(0.05, 0.65, size=200))

    ci_df = stratified_bootstrap_ci(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=[0.50, 0.31],
        n_bootstrap=100,
        confidence_level=0.95,
        random_state=42,
    )

    assert len(ci_df) == 5 + 2 * 6
    for _, row in ci_df.iterrows():
        assert row["ci_lower"] <= row["estimate"] <= row["ci_upper"]
        assert row["bootstrap_std"] >= 0.0
