"""
simulation/adaptive_mode.py
===========================
AI Decision Layer: Adaptive Driving Mode Selector with TTC Predictor.

Evaluates Time-To-Collision (TTC) to predict risk and shifts the 
driving mode dynamically.
"""

MODE_NORMAL = "NORMAL"
MODE_SAFE = "SAFE"
MODE_AGGRESSIVE = "AGGRESSIVE"

def get_mode(gap_error: float, relative_velocity: float, actual_gap: float) -> tuple[str, float]:
    """
    Determine the current adaptive driving mode.

    Parameters
    ----------
    gap_error : float
        actual_gap - SAFE_DISTANCE. Negative means currently unsafe.
    relative_velocity : float
        v_lead - v_ego. Negative means gap is closing.
    actual_gap : float
        Absolute physical distance between ego and lead [m].

    Returns
    -------
    tuple[str, float]
        (One of MODE_AGGRESSIVE, MODE_SAFE, MODE_NORMAL, float value of ttc).
    """
    # ── 1. Calculate Time-To-Collision (TTC) ──
    if relative_velocity >= 0:
        ttc = float('inf')
    else:
        # Distance to collision / closing speed
        ttc = actual_gap / -relative_velocity

    # ── 2. Risk Prediction Logic ──
    if ttc < 2.5:
        # Real danger predicted before physical collision
        return MODE_AGGRESSIVE, ttc
    elif gap_error < 0 or ttc < 5.0:
        # Inside the safety envelope or in the caution zone
        return MODE_SAFE, ttc
    else:
        # Stable tracking
        return MODE_NORMAL, ttc
