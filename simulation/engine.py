"""
simulation/engine.py
=====================
Core simulation loop for the ACC system.

Phase 1.5 Final Fix
--------------------
CRITICAL BUG FIXED: delta_error was computed as finite-difference of
gap_error divided by dt. This was mathematically equivalent to
(v_lead - v_ego) but with severe numerical noise amplification:
  - Any 0.2m gap noise at dt=0.05s gives delta_error spike of +/- 4 m/s
  - EMA with alpha=0.25 then delayed the signal by ~4 timesteps (0.2s)
  - During emergency braking, those 0.2s meant 1+ metres of extra closure

FIX: delta_error is now set directly to (v_lead - v_ego), i.e. the
true relative velocity. This is:
  1. Noise-free (velocities are smooth model states, not differentiated)
  2. Physically meaningful: negative = ego faster = gap closing
  3. Instantaneous (no filter delay in emergency)
  4. Mathematically identical to d(gap)/dt without the numerical issues

For noisy simulations, a light 2-tap moving-average is applied only
to the noisy case to reject sensor velocity noise.
"""

import numpy as np

from config.config import DT, TOTAL_TIME, SAFE_DISTANCE
from models.vehicle import Vehicle
from models.lead_vehicle import LeadVehicle
from utils.noise import add_gaussian_noise, add_gaussian_noise_array
from utils.metrics import compute_metrics
from simulation.adaptive_mode import get_mode, MODE_NORMAL


class SimulationEngine:
    """
    Runs the time-domain ACC simulation.

    Parameters
    ----------
    controller : FuzzyController | PIDController
        Active longitudinal controller.
    ego : Vehicle
        Ego vehicle model instance.
    lead : LeadVehicle
        Lead vehicle model instance.
    dt : float
        Simulation timestep [s].
    total_time : float
        Total simulation duration [s].
    use_noise : bool
        Whether to add Gaussian sensor noise to measurements.
    """

    def __init__(
        self,
        controller,
        ego: Vehicle,
        lead: LeadVehicle,
        dt: float = DT,
        total_time: float = TOTAL_TIME,
        use_noise: bool = True,
        adaptive: bool = False,
    ) -> None:
        self.controller   = controller
        self.ego          = ego
        self.lead         = lead
        self.dt           = dt
        self.total_time   = total_time
        self.use_noise    = use_noise
        self.adaptive     = adaptive
        self._ctrl_type   = type(controller).__name__

        # For 2-tap smoothing of noisy relative velocity
        self._prev_rel_vel: float = 0.0

    # ------------------------------------------------------------------
    def run(self) -> dict:
        """
        Execute the full simulation.

        Returns
        -------
        dict
            Keys: time, gap, ego_velocity, lead_velocity,
                  ego_acceleration, controller_type, metrics.
        """
        self.ego.reset()
        self.lead.reset()
        if hasattr(self.controller, "reset"):
            self.controller.reset()

        self._prev_rel_vel = 0.0

        n_steps = int(self.total_time / self.dt)
        time_arr  = np.zeros(n_steps)
        gap_arr   = np.zeros(n_steps)
        
        prev_mode = MODE_NORMAL

        for i in range(n_steps):
            t = i * self.dt
            time_arr[i] = t

            # ── 1. Sense gap ───────────────────────────────────────────
            true_gap       = self.lead.position - self.ego.position
            true_rel_vel   = self.lead.velocity  - self.ego.velocity  # v_lead - v_ego

            if self.use_noise:
                meas_gap     = add_gaussian_noise(true_gap)
                # Noise on rel_vel: noise from two independent vel sensors
                meas_rel_vel = true_rel_vel + float(
                    np.random.normal(0.0, 0.14)  # sqrt(0.1^2 + 0.1^2)
                )
                # 2-tap average to smooth sensor noise on velocity
                meas_rel_vel = 0.5 * meas_rel_vel + 0.5 * self._prev_rel_vel
                self._prev_rel_vel = meas_rel_vel
            else:
                meas_gap     = true_gap
                meas_rel_vel = true_rel_vel

            gap_error   = meas_gap     - SAFE_DISTANCE  # + = too far, - = too close
            delta_error = meas_rel_vel                  # + = opening, - = closing

            # ── 1.5 Evaluate Risk Mode ─────────────────────────────────
            mode = MODE_NORMAL
            if self.adaptive:
                mode, ttc = get_mode(gap_error, delta_error, meas_gap)
                if mode != prev_mode:
                    ttc_str = f"{ttc:.1f}s" if ttc != float('inf') else "inf"
                    print(f"[{t:>4.1f}s] [TTC: {ttc_str:>4}] Mode: {prev_mode} -> {mode}")
                    prev_mode = mode

            # ── 2. Query controller ────────────────────────────────────
            if self._ctrl_type == "FuzzyController":
                cmd_accel = self.controller.compute(gap_error, delta_error, mode)
            else:
                # PID receives both gap_error (distance) and delta_error (velocity)
                cmd_accel = self.controller.compute(gap_error, delta_error, self.dt, mode)

            # ── 3. Apply to ego ────────────────────────────────────────
            self.ego.apply_control(cmd_accel, self.dt)

            # ── 4. Advance lead ────────────────────────────────────────
            self.lead.update(t, self.dt)

            # ── 5. Log gap (post-move, actual) ─────────────────────────
            gap_arr[i] = self.lead.position - self.ego.position

        # ── Assemble results ───────────────────────────────────────────
        # History lists have n_steps+1 entries; take indices 1..n_steps
        # so each array aligns with time_arr (state AFTER each step).
        results = {
            "time":             time_arr,
            "gap":              gap_arr,
            "ego_velocity":     np.array(self.ego.velocity_history[1:]),
            "lead_velocity":    np.array(self.lead.velocity_history[1:]),
            "ego_acceleration": np.array(self.ego.acceleration_history[1:]),
            "controller_type":  self._ctrl_type,
        }
        results["metrics"] = compute_metrics(
            results["gap"],
            results["ego_acceleration"],
            results["time"],
            results["ego_velocity"],
            results["lead_velocity"],
        )
        return results

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"SimulationEngine(controller={self._ctrl_type}, "
            f"dt={self.dt}s, total={self.total_time}s)"
        )
