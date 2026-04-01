"""
controllers/pid_controller.py
==============================
PID controller for the ACC system, structured for explicit relative velocity.

Phase 2.5 Fix
-------------
Original PID only received gap_error and approximated derivative using
noisy finite differences. This caused massive jerk and collision failure
on sudden braking. It has been updated to accept delta_error (v_lead - v_ego)
directly as the velocity (damping) term.

Control Law:
  u = Kp * gap_error + Kv * delta_error + Ki * integral(gap_error)

Where:
  gap_error = actual_gap - SAFE_DISTANCE
  delta_error = v_lead - v_ego
"""

from config.config import PID_KP, PID_KI, PID_KV, EGO_MAX_ACCEL, EGO_MAX_DECEL, DT


class PIDController:
    """
    Proportional-Integral-Velocity (PIV/PID) controller.

    Parameters
    ----------
    kp : float
        Proportional gain (distance error correction).
    ki : float
        Integral gain (steady-state offset correction).
    kv : float
        Velocity/damping gain (operates on relative velocity).
    output_limits : tuple[float, float]
        (min, max) saturation for the controller output [m/s^2].
    """

    def __init__(
        self,
        kp: float = PID_KP,
        ki: float = PID_KI,
        kv: float = PID_KV,
        output_limits: tuple[float, float] = (EGO_MAX_DECEL, EGO_MAX_ACCEL),
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kv = kv
        self.output_limits = output_limits

        self._integral: float = 0.0

        # History for analysis
        self.error_history: list[float] = []
        self.output_history: list[float] = []

    # ------------------------------------------------------------------
    def compute(self, error: float, delta_error: float, dt: float = DT, mode: str = "NORMAL") -> float:
        """
        Compute the PID output.

        Parameters
        ----------
        error : float
            Gap error = actual_gap - desired_gap [m].
        delta_error : float
            Relative velocity = v_lead - v_ego [m/s].
        dt : float
            Elapsed time since last call [s].

        Returns
        -------
        float
            Commanded acceleration [m/s^2], clamped to output_limits.
        """
        # Mode-based dynamic gain scaling
        if mode == "SAFE":
            kp_eff = 0.3    # cautious distance connection
            kv_eff = 2.0    # high closing damping
        elif mode == "AGGRESSIVE":
            kp_eff = 0.8    # tight tracking
            kv_eff = 2.2    # extremely fast reaction
        else:
            kp_eff = self.kp
            kv_eff = self.kv

        # Proportional term (Distance)
        p = kp_eff * error

        # Integral term (with anti-windup clamp checking below)
        self._integral += error * dt
        i = self.ki * self._integral

        # Velocity/Damping term (Explicit relative velocity)
        v = kv_eff * delta_error

        # Sum and saturate
        output = p + i + v
        output = max(self.output_limits[0], min(self.output_limits[1], output))

        # Anti-windup: roll back integral if output is saturated
        if output == self.output_limits[0] or output == self.output_limits[1]:
            self._integral -= error * dt

        self.error_history.append(error)
        self.output_history.append(output)
        return output

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset internal state (integral)."""
        self._integral = 0.0
        self.error_history = []
        self.output_history = []

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"PIDController(kp={self.kp}, ki={self.ki}, kv={self.kv})"
