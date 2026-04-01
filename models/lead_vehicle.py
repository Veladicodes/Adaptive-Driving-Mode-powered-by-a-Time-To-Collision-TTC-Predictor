"""
models/lead_vehicle.py
======================
Lead (front) vehicle model for the ACC simulation.

The `LeadVehicle` class supports predefined motion profiles that are
injected by the scenario layer.  Each timestep the scenario callable
returns a target velocity; the lead vehicle accelerates / decelerates
towards that target and updates its position.
"""

from __future__ import annotations
from typing import Callable, Optional

from config.config import LEAD_INIT_POSITION, LEAD_INIT_VELOCITY, DT


class LeadVehicle:
    """
    Lead vehicle whose speed profile is driven by an external scenario.

    Parameters
    ----------
    init_position : float
        Starting position [m].
    init_velocity : float
        Starting speed [m/s].
    max_accel : float
        Maximum rate of speed change used to smooth profile transitions [m/s²].
    """

    def __init__(
        self,
        init_position: float = LEAD_INIT_POSITION,
        init_velocity: float = LEAD_INIT_VELOCITY,
        max_accel: float = 5.0,
    ) -> None:
        self.position: float = init_position
        self.velocity: float = init_velocity
        self.acceleration: float = 0.0
        self.max_accel: float = max_accel

        # History
        self.position_history: list[float] = [init_position]
        self.velocity_history: list[float] = [init_velocity]

        # Optional scenario callable: (current_time) -> target_velocity
        self._profile: Optional[Callable[[float], float]] = None

    # ------------------------------------------------------------------
    def set_profile(self, profile: Callable[[float], float]) -> None:
        """
        Attach a scenario callable that returns the desired speed [m/s]
        for a given simulation time [s].
        """
        self._profile = profile

    # ------------------------------------------------------------------
    def update(self, current_time: float, dt: float = DT) -> None:
        """
        Advance lead vehicle state by one timestep.

        If a profile is set, we compute the target velocity from the scenario
        and apply gentle ramping.  Otherwise the lead vehicle holds its
        current speed.

        Parameters
        ----------
        current_time : float
            Elapsed simulation time [s].
        dt : float
            Simulation timestep [s].
        """
        if self._profile is not None:
            target_v = self._profile(current_time)
            delta_v = target_v - self.velocity
            # Clamp rate of change to max_accel
            max_delta = self.max_accel * dt
            delta_v = max(-max_delta, min(max_delta, delta_v))
            self.acceleration = delta_v / dt if dt > 0 else 0.0
            self.velocity = max(0.0, self.velocity + delta_v)
        else:
            self.acceleration = 0.0

        self.position += self.velocity * dt
        self.position_history.append(self.position)
        self.velocity_history.append(self.velocity)

    # ------------------------------------------------------------------
    def reset(
        self,
        init_position: float = LEAD_INIT_POSITION,
        init_velocity: float = LEAD_INIT_VELOCITY,
    ) -> None:
        """Reset lead vehicle to initial state."""
        self.position = init_position
        self.velocity = init_velocity
        self.acceleration = 0.0
        self.position_history = [init_position]
        self.velocity_history = [init_velocity]

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"LeadVehicle(pos={self.position:.1f} m, "
            f"vel={self.velocity:.2f} m/s)"
        )
