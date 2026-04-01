"""
models/vehicle.py
=================
Ego vehicle model for the ACC simulation.

The `Vehicle` class maintains the kinematic state (position, velocity,
acceleration) of the controlled vehicle and advances it each timestep
using simple Euler integration.
"""

from config.config import (
    EGO_INIT_POSITION,
    EGO_INIT_VELOCITY,
    EGO_MAX_ACCEL,
    EGO_MAX_DECEL,
    DT,
)


class Vehicle:
    """
    Ego (controlled) vehicle model.

    Attributes
    ----------
    position : float
        Longitudinal position along the road [m].
    velocity : float
        Current speed [m/s].
    acceleration : float
        Current acceleration [m/s²].
    """

    def __init__(
        self,
        init_position: float = EGO_INIT_POSITION,
        init_velocity: float = EGO_INIT_VELOCITY,
    ) -> None:
        self.position: float = init_position
        self.velocity: float = init_velocity
        self.acceleration: float = 0.0

        # History for logging / metrics
        self.position_history: list[float] = [init_position]
        self.velocity_history: list[float] = [init_velocity]
        self.acceleration_history: list[float] = [0.0]

    # ------------------------------------------------------------------
    def apply_control(self, desired_accel: float, dt: float = DT) -> None:
        """
        Apply a commanded acceleration, clip to vehicle limits, then
        integrate kinematics with Euler forward integration.

        Parameters
        ----------
        desired_accel : float
            Acceleration requested by the controller [m/s²].
        dt : float
            Simulation timestep [s].
        """
        # Saturate to physical limits
        self.acceleration = max(EGO_MAX_DECEL, min(EGO_MAX_ACCEL, desired_accel))

        # Update velocity, clamp to non-negative (can't reverse)
        self.velocity = max(0.0, self.velocity + self.acceleration * dt)

        # Update position
        self.position += self.velocity * dt

        # Record history
        self.position_history.append(self.position)
        self.velocity_history.append(self.velocity)
        self.acceleration_history.append(self.acceleration)

    # ------------------------------------------------------------------
    def reset(
        self,
        init_position: float = EGO_INIT_POSITION,
        init_velocity: float = EGO_INIT_VELOCITY,
    ) -> None:
        """Reset vehicle state to initial conditions."""
        self.position = init_position
        self.velocity = init_velocity
        self.acceleration = 0.0
        self.position_history = [init_position]
        self.velocity_history = [init_velocity]
        self.acceleration_history = [0.0]

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"Vehicle(pos={self.position:.1f} m, "
            f"vel={self.velocity:.2f} m/s, "
            f"acc={self.acceleration:.2f} m/s²)"
        )
