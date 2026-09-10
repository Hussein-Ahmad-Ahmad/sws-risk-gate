"""Two-expert EMA and softmax gating with a distress fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class StreamMetrics:
    """Metrics calculated from a completed forecast stream."""

    mae: float
    mse: float
    fallback_rate: float
    mean_weights: tuple[float, float]


class RiskAwareGate:
    """Select two forecast weights from errors observed before the next forecast.

    ``weights()`` reads the EMA state. ``update()`` writes the state after the
    target for a forecast becomes available. This order keeps each forecast
    independent of its own target.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 5.0,
        distress_threshold: float | None = None,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if beta <= 0.0:
            raise ValueError("beta must be greater than zero")
        if distress_threshold is not None and distress_threshold < 0.0:
            raise ValueError("distress_threshold must be non-negative")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.distress_threshold = distress_threshold
        self._ema: np.ndarray | None = None

    @property
    def ema_errors(self) -> np.ndarray | None:
        """Return a copy of the current two-expert EMA error state."""
        return None if self._ema is None else self._ema.copy()

    def weights(self) -> tuple[np.ndarray, bool]:
        """Return weights for the next forecast and its fallback flag."""
        if self._ema is None:
            return np.array([0.5, 0.5], dtype=float), False

        fallback = (
            self.distress_threshold is not None
            and bool(np.all(self._ema > self.distress_threshold))
        )
        if fallback:
            return np.array([0.5, 0.5], dtype=float), True

        scaled = -self.beta * (self._ema - np.min(self._ema))
        unnormalized = np.exp(scaled)
        return unnormalized / unnormalized.sum(), False

    def update(self, absolute_errors: Iterable[float]) -> None:
        """Update the EMA from two errors observed after a forecast."""
        errors = np.asarray(tuple(absolute_errors), dtype=float)
        if errors.shape != (2,):
            raise ValueError("absolute_errors must contain exactly two values")
        if not np.all(np.isfinite(errors)) or np.any(errors < 0.0):
            raise ValueError("absolute_errors must be finite and non-negative")

        self._ema = errors if self._ema is None else self.alpha * errors + (1.0 - self.alpha) * self._ema


def evaluate_stream(
    predictions: np.ndarray,
    targets: np.ndarray,
    gate: RiskAwareGate,
    feedback_step: int = 0,
) -> StreamMetrics:
    """Evaluate a two-expert forecast stream.

    ``predictions`` has shape ``(steps, 2, horizon, ...)`` and ``targets`` has
    shape ``(steps, horizon, ...)``. The gate receives only the absolute error
    at ``feedback_step`` after each forecast has been scored.
    """
    forecasts = np.asarray(predictions, dtype=float)
    observed = np.asarray(targets, dtype=float)
    if forecasts.ndim < 3 or forecasts.shape[1] != 2:
        raise ValueError("predictions must have shape (steps, 2, horizon, ...)")
    if forecasts.shape[0] != observed.shape[0] or forecasts.shape[2:] != observed.shape[1:]:
        raise ValueError("predictions and targets have incompatible shapes")
    if not 0 <= feedback_step < forecasts.shape[2]:
        raise ValueError("feedback_step is outside the forecast horizon")

    absolute_errors: list[np.ndarray] = []
    squared_errors: list[np.ndarray] = []
    weights_history: list[np.ndarray] = []
    fallback_history: list[bool] = []
    for prediction, target in zip(forecasts, observed, strict=True):
        weights, fallback = gate.weights()
        ensemble = np.tensordot(weights, prediction, axes=(0, 0))
        absolute_errors.append(np.abs(ensemble - target))
        squared_errors.append((ensemble - target) ** 2)
        feedback_errors = np.mean(np.abs(prediction[:, feedback_step] - target[feedback_step]), axis=tuple(range(1, prediction[:, feedback_step].ndim)))
        gate.update(feedback_errors)
        weights_history.append(weights)
        fallback_history.append(fallback)

    weight_array = np.asarray(weights_history)
    return StreamMetrics(
        mae=float(np.mean(np.asarray(absolute_errors))),
        mse=float(np.mean(np.asarray(squared_errors))),
        fallback_rate=float(np.mean(fallback_history)),
        mean_weights=(float(weight_array[:, 0].mean()), float(weight_array[:, 1].mean())),
    )
