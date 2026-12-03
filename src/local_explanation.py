"""Local probability-space permutation Shapley estimates, grouped by engineered feature.

Uses a development-only background saved with the fitted model. Each sampled
permutation telescopes from the background mean to the customer probability.
"""
import numpy as np
import pandas as pd


def explain_customer(model, customer: pd.DataFrame, permutations: int = 12) -> dict:
    background = getattr(model, "churn_explanation_background_", None)
    if background is None or background.empty:
        raise ValueError("Retrain the model to generate its explanation background.")
    if len(customer) != 1 or permutations < 1:
        raise ValueError("Expected one customer and at least one permutation.")
    columns = list(background.columns)
    customer = customer.loc[:, columns]
    rng = np.random.default_rng(42)
    baseline = float(model.predict_proba(background)[:, 1].mean())
    probability = float(model.predict_proba(customer)[0, 1])
    contributions = np.zeros(len(columns))
    for _ in range(permutations):
        order = rng.permutation(len(columns))
        working = background.copy()
        frames = [working.copy()]
        for index in order:
            column = columns[index]
            working[column] = customer[column].iloc[0]
            frames.append(working.copy())
        scores = model.predict_proba(pd.concat(frames, ignore_index=True))[:, 1]
        means = scores.reshape(len(frames), len(background)).mean(axis=1)
        contributions[order] += np.diff(means)
    contributions /= permutations
    if not np.isfinite(contributions).all() or not np.isclose(baseline + contributions.sum(), probability, atol=1e-6):
        raise ValueError("Explanation does not reconcile with model probability.")
    factors = sorted(
        [{"feature": name, "contribution": float(value)} for name, value in zip(columns, contributions)],
        key=lambda item: abs(item["contribution"]), reverse=True,
    )
    return {"baseline": baseline, "probability": probability, "factors": factors,
            "method": "permutation Shapley estimate", "permutations": permutations,
            "background_rows": len(background)}
