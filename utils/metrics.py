"""
utils/metrics.py
================
Post-simulation evaluation metrics for the ACC system.

Metric Definitions (academically precise)
------------------------------------------

min_gap_m : float
    Minimum inter-vehicle gap [m] observed during the simulation.
    Interpretation: Safety margin. Values >= SAFE_DISTANCE = perfect.
    Values 0-SAFE_DISTANCE = violation. Negative = physical collision.

mean_gap_m : float
    Mean inter-vehicle gap [m] over the full run.
    Interpretation: Steady-state tracking quality. Should be close to
    SAFE_DISTANCE. Excessively large = too conservative (wastes road).
    Too small = safety concern.

gap_std_m : float
    Standard deviation of the gap time-series [m].
    Interpretation: Gap stability. Lower = smoother, more stable tracking.
    High std = oscillatory behaviour.

time_below_safe_s : float
    Total time [s] spent with gap < SAFE_DISTANCE.
    Interpretation: Direct safety violation duration. 0 = perfect safety.
    Lower is better. The primary safety comparison metric.

collision : bool
    True if gap < 0 at any point during the simulation.
    Interpretation: Hard safety failure. Should always be False.

max_jerk_ms3 : float
    Peak absolute rate of change of acceleration [m/s^3].
    Interpretation: Worst-case passenger comfort shock. Values > 2 m/s^3
    are perceptible and uncomfortable; > 5 m/s^3 is considered severe.

mean_jerk_ms3 : float
    Mean absolute jerk [m/s^3] over the full run.
    Interpretation: Overall ride comfort indicator. Lower = smoother ride.
    Fuzzy controllers typically achieve lower mean jerk due to smooth
    non-linear interpolation between rules.

response_time_s : float or None
    Time [s] from the first safety violation until the gap recovers to
    >= SAFE_DISTANCE.
    - 0.0  : No violation occurred (perfect run)
    - float: Recovery time after first violation
    - None : Violation occurred but gap NEVER recovered (critical failure)
    Interpretation: Recovery efficiency. Lower is better for safety.
    N/A (None) indicates a critical failure requiring scenario redesign.

max_ego_accel_ms2 : float
    Maximum acceleration commanded [m/s^2]. Caps at EGO_MAX_ACCEL.
min_ego_accel_ms2 : float
    Maximum deceleration (most negative value) [m/s^2]. Caps at EGO_MAX_DECEL.

Phase 2.0 Fix: response_time_s
-------------------------------
Previous implementation relied on velocity-tracking which returned -1
for most scenarios because the lead vehicle uses ramped profiles (not
step changes). The correct definition for ACC validation is gap-recovery
time, which is directly observable, scenario-agnostic, and interpretable.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def min_gap(gap: np.ndarray) -> float:
    """
    Minimum inter-vehicle gap [m].

    Negative values indicate a physical collision event.
    A well-tuned controller should maintain this >= SAFE_DISTANCE.
    """
    return float(np.min(gap))


def max_jerk(acceleration: np.ndarray, dt: float) -> float:
    """
    Peak absolute jerk [m/s^3].

    Jerk = d(acceleration)/dt. High jerk causes passenger discomfort.
    ISO 2631-1 comfort threshold: ~2 m/s^3 for short events.
    """
    jerk = np.diff(acceleration) / dt
    return float(np.max(np.abs(jerk))) if len(jerk) > 0 else 0.0


def mean_jerk(acceleration: np.ndarray, dt: float) -> float:
    """
    Mean absolute jerk [m/s^3] — primary ride-comfort metric.

    Lower is smoother. Fuzzy controllers typically outperform PID here
    because Mamdani inference interpolates smoothly between regions
    rather than applying a fixed linear gain.
    """
    jerk = np.diff(acceleration) / dt
    return float(np.mean(np.abs(jerk))) if len(jerk) > 0 else 0.0


def recovery_time(gap: np.ndarray, time: np.ndarray, safe_distance: float) -> float | None:
    """
    Time from first safety violation until gap returns to >= safe_distance.

    This definition is:
    - Scenario-agnostic (does not depend on velocity profiles)
    - Directly observable from the gap trace
    - Physically meaningful for ACC evaluation

    Parameters
    ----------
    gap : np.ndarray
        Inter-vehicle gap time-series [m].
    time : np.ndarray
        Corresponding time vector [s].
    safe_distance : float
        Threshold below which a violation is counted [m].

    Returns
    -------
    float
        0.0  if no violation (perfect run — lower is better).
    float > 0
        Seconds from first violation to first recovery (with 0.1m tolerance).
    None
        Violation occurred but gap never recovered to safe_distance - 0.1m.
        Indicates a critical control failure.
    """
    violations = np.where(gap < safe_distance)[0]

    if len(violations) == 0:
        # No violation: perfect run, recovery time = 0
        return 0.0

    first_violation_idx = int(violations[0])

    # Search for recovery: first index after violation where gap >= safe_distance - 0.1m
    # 0.1m steady-state tolerance prevents asymptotic infinite recovery times for linear controllers
    for idx in range(first_violation_idx + 1, len(gap)):
        if gap[idx] >= safe_distance - 0.1:
            return float(time[idx] - time[first_violation_idx])

    # Never recovered
    return None


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------

def compute_metrics(
    gap: np.ndarray,
    acceleration: np.ndarray,
    time: np.ndarray,
    ego_velocity: np.ndarray,
    lead_velocity: np.ndarray,
) -> dict:
    """
    Compute and return all ACC performance metrics.

    Parameters
    ----------
    gap           : Inter-vehicle gap time-series [m]
    acceleration  : Ego vehicle acceleration time-series [m/s^2]
    time          : Simulation time vector [s]
    ego_velocity  : Ego vehicle speed time-series [m/s]
    lead_velocity : Lead vehicle speed time-series [m/s]

    Returns
    -------
    dict with keys described at module level.
    """
    from config.config import SAFE_DISTANCE

    dt = float(time[1] - time[0]) if len(time) > 1 else 0.05

    below_safe_mask = gap < SAFE_DISTANCE
    time_below = float(np.sum(below_safe_mask)) * dt

    return {
        # Safety metrics
        "min_gap_m":          min_gap(gap),
        "mean_gap_m":         float(np.mean(gap)),
        "gap_std_m":          float(np.std(gap)),
        "time_below_safe_s":  time_below,
        "collision":          bool(np.any(gap < 0.0)),

        # Response metric (gap-recovery definition — no magic -1 values)
        "response_time_s":    recovery_time(gap, time, SAFE_DISTANCE),

        # Comfort metrics
        "max_jerk_ms3":       max_jerk(acceleration, dt),
        "mean_jerk_ms3":      mean_jerk(acceleration, dt),

        # Actuator limits
        "max_ego_accel_ms2":  float(np.max(acceleration)),
        "min_ego_accel_ms2":  float(np.min(acceleration)),
    }
