"""First-order observability of scalar task coordinates in a pose linearization."""
from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

from .factor_graph_observability import SchurObservabilityReport


@dataclass(frozen=True)
class TaskObservability:
    pose_rank: int
    relative_information_cutoff: float
    null_fraction_tolerance: float
    information_cutoff: float
    null_fraction_by_row: tuple[float, ...]
    status_by_row: tuple[str, ...]
    model_stddev_by_row: tuple[float | None, ...] = ()


def inspection_point_jacobian(scene_from_entity, entity_point_m):
    """Differentiate scene XYZ under a right perturbation of the inverse pose (omega, v)."""
    point = np.asarray(entity_point_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite XYZ inspection point in entity coordinates")
    x, y, z = scene_from_entity[:3, :3] @ point + scene_from_entity[:3, 3]
    # Inverting T exp(xi) left-multiplies the scene point by exp(-xi).
    return np.array([[0, -z, y, -1, 0, 0], [z, 0, -x, 0, -1, 0], [-y, x, 0, 0, 0, -1]])


def evaluate_task_observability(report: SchurObservabilityReport, task_jacobian, *,
                                relative_information_cutoff=1e-10, null_fraction_tolerance=1e-8):
    return evaluate_task_information(report.pose_marginal_information_6x6,
                                     min(report.rank_by_tolerance_scale.values()), task_jacobian,
                                     relative_information_cutoff=relative_information_cutoff,
                                     null_fraction_tolerance=null_fraction_tolerance)


def evaluate_task_information(information, rank_bound, task_jacobian, *,
                              relative_information_cutoff=1e-10, null_fraction_tolerance=1e-8):
    """Test each task gradient against the null space in the graph's own tangent coordinates.

    Rows use the producer's local rotation-then-translation convention and units.
    The null fraction is invariant to rescaling an individual row. A zero row
    provides no first-order evidence about a potentially nonlinear constraint.
    """
    rows = np.asarray(task_jacobian, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Expected a finite nonempty Nx6 task Jacobian")
    if not 0 < relative_information_cutoff < 1 or not 0 <= null_fraction_tolerance < 1:
        raise ValueError("Invalid relative observability tolerances")
    h = np.asarray(information, dtype=float)
    if h.shape != (6, 6) or not np.isfinite(h).all() or not np.array_equal(h, h.T):
        raise ValueError("Expected a symmetric finite 6x6 marginalized pose information matrix")
    values, basis = np.linalg.eigh(h)
    cutoff = max(0.0, float(values[-1])) * relative_information_cutoff
    if values[0] < -cutoff:
        raise ValueError("Expected positive semidefinite pose information")
    observable = values > cutoff
    rank = int(observable.sum())
    # Normalize in two stages so very small or large task units remain equivalent.
    scales = np.abs(rows).max(axis=1, keepdims=True)
    normalized = rows / np.where(scales > 0, scales, 1)
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    normalized /= np.where(norms > 0, norms, 1)
    fractions = np.linalg.norm(normalized @ basis[:, ~observable], axis=1)
    statuses = []
    for scale, fraction in zip(scales[:, 0], fractions, strict=True):
        if scale == 0 or rank > rank_bound:
            statuses.append("unknown")
        elif fraction > null_fraction_tolerance:
            statuses.append("unobservable")
        else:
            statuses.append("observable")
    # Under the graph's whitened residual model, variance is J H^+ J^T.
    # The pseudoinverse alone would report zero variance in unsupported directions.
    deviations = []
    for row, status, scale in zip(rows, statuses, scales[:, 0], strict=True):
        deviation = None
        if status == "observable":
            projected = (row / scale) @ basis[:, observable]
            value = float(scale) * hypot(*(projected / np.sqrt(values[observable])))
            if isfinite(value):
                deviation = value
        deviations.append(deviation)
    return TaskObservability(rank, relative_information_cutoff, null_fraction_tolerance, cutoff,
                             tuple(map(float, fractions)), tuple(statuses), tuple(deviations))
