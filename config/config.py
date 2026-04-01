"""
config/config.py
================
Global configuration constants for the ACC simulation.


  - LEAD_INIT_POSITION raised to 80m (gap=65m) so controllers have
    more room to track before scenario events begin.
"""

# ---------------------------------------------------------------------------
# Simulation timing
# ---------------------------------------------------------------------------
DT: float = 0.05           # Simulation timestep [s]
TOTAL_TIME: float = 60.0   # Total simulation duration [s]

# ---------------------------------------------------------------------------
# Ego vehicle parameters
# ---------------------------------------------------------------------------
EGO_INIT_VELOCITY: float = 20.0   # Initial velocity [m/s]
EGO_INIT_POSITION: float = 0.0    # Initial position [m]
EGO_MAX_ACCEL: float = 3.0        # Max allowed acceleration [m/s^2]
EGO_MAX_DECEL: float = -5.0       # Max allowed deceleration [m/s^2]
EGO_MASS: float = 1500.0          # Vehicle mass [kg]

# ---------------------------------------------------------------------------
# Lead vehicle parameters
# Both start at same speed; lead 80m ahead (gap = 65m, 50m above SAFE_DISTANCE)
# ---------------------------------------------------------------------------
LEAD_INIT_VELOCITY: float = 20.0  # Initial velocity [m/s]
LEAD_INIT_POSITION: float = 80.0  # Initial position [m]

# ---------------------------------------------------------------------------
# ACC target settings
# SAFE_DISTANCE = 15m (ISO 15622 based: THW 0.75s at 72 km/h)
# This is the desired minimum gap controllers are tuned to maintain.
# Violations below this threshold are tracked by time_below_safe_s.
# ---------------------------------------------------------------------------
SAFE_DISTANCE: float = 15.0       # Desired minimum gap [m]
TARGET_VELOCITY: float = 20.0     # Cruise set-speed [m/s]

# ---------------------------------------------------------------------------
# PID controller gains
# Phase 2.5: Tuned for explicit relative velocity feedback (PD control).
# The PID gains were selected to balance responsiveness and damping.
# The proportional term ensures correction based on distance error, while 
# the velocity feedback term provides damping proportional to closing speed.
# Gains were increased until oscillation began, then reduced slightly to 
# achieve near-critical damping behavior.
# ---------------------------------------------------------------------------
PID_KP: float = 0.5
PID_KI: float = 0.01
PID_KV: float = 1.5

# ---------------------------------------------------------------------------
# Noise settings
# ---------------------------------------------------------------------------
NOISE_STD_VELOCITY: float = 0.1   # Gaussian noise std on velocity [m/s]
NOISE_STD_DISTANCE: float = 0.2   # Gaussian noise std on gap [m]

# ---------------------------------------------------------------------------
# Fuzzy universe ranges
# delta_error = v_lead - v_ego (relative velocity), range [-15, 15] m/s
# ---------------------------------------------------------------------------
FUZZY_ERROR_RANGE: tuple = (-40.0, 40.0)      # Gap error range [m]
FUZZY_DELTA_ERROR_RANGE: tuple = (-15.0, 15.0) # Relative velocity [m/s]
FUZZY_OUTPUT_RANGE: tuple = (-5.0, 3.0)       # Acceleration output [m/s^2]
