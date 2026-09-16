#!/usr/bin/env python3
"""Small, dependency-free helpers for monitoring training and validation loss."""

from __future__ import annotations

from typing import Any, Iterable


def analyze_loss_history(
    history: Iterable[dict[str, Any]],
    *,
    patience: int = 2,
    min_delta: float = 1e-4,
) -> dict[str, Any]:
    """Identify the best epoch and flag the classic train-down/validation-up pattern."""
    rows = [dict(row) for row in history]
    if patience < 1:
        raise ValueError("patience must be at least 1")
    if min_delta < 0:
        raise ValueError("min_delta must be non-negative")
    if not rows:
        return {
            "status": "not_available",
            "reason": "no completed epoch has both training and validation loss",
        }

    required = {"epoch", "train_loss", "validation_loss"}
    for row in rows:
        if not required.issubset(row):
            raise ValueError(f"loss history row is missing fields: {required - set(row)}")
        row["epoch"] = int(row["epoch"])
        row["train_loss"] = float(row["train_loss"])
        row["validation_loss"] = float(row["validation_loss"])
    rows.sort(key=lambda row: row["epoch"])

    best_index = min(range(len(rows)), key=lambda index: rows[index]["validation_loss"])
    best = rows[best_index]
    latest = rows[-1]
    stale_epochs = len(rows) - best_index - 1
    train_improved_after_best = latest["train_loss"] < best["train_loss"] - min_delta
    validation_worsened = latest["validation_loss"] > best["validation_loss"] + min_delta
    overfit_warning = (
        stale_epochs >= patience and train_improved_after_best and validation_worsened
    )

    if overfit_warning:
        recommendation = "prefer_best_validation_checkpoint"
    elif stale_epochs >= patience:
        recommendation = "validation_plateau_review_learning_rate_or_stop"
    else:
        recommendation = "continue_monitoring"

    return {
        "status": "available",
        "best_epoch": best["epoch"],
        "best_validation_loss": best["validation_loss"],
        "latest_epoch": latest["epoch"],
        "latest_train_loss": latest["train_loss"],
        "latest_validation_loss": latest["validation_loss"],
        "latest_generalization_gap": latest["validation_loss"] - latest["train_loss"],
        "epochs_without_validation_improvement": stale_epochs,
        "overfit_warning": overfit_warning,
        "recommendation": recommendation,
    }

