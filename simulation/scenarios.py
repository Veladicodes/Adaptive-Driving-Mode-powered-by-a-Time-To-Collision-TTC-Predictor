"""
simulation/scenarios.py
========================
Driving scenarios that dictate the lead vehicle's speed profile.

Phase 1.5 Final Fix - Physically Survivable Profiles
------------------------------------------------------
Original sudden_braking was PHYSICALLY UNSOLVABLE:
  - Lead at 25 m/s -> 8 m/s (17 m/s drop) at t=15s
  - Ego at ~25 m/s with gap ~20m
  - Math: closing distance = v_rel * t_brake = 17 * (17/5) / 2 = 29m > 20m gap
  => Collision guaranteed even with perfect instantaneous braking.

Redesigned to be REALISTIC but CHALLENGING:
  - Both lead and ego start at same speed (20 m/s)
  - Lead decelerates to 10 m/s at t=20s (10 m/s drop, not 17)
  - Initial gap = 40m (above safe=20m), giving ~2s reaction buffer
  - Physics check: closure = 10*(10/5)/2 = 10m, gap_remaining = 40-10 = 30m  SAFE

stop_and_go redesigned to match lead's starting speed (20 m/s, same as ego).

Profile callable signature: (t: float) -> float  (target speed in m/s)
"""

from typing import Callable


# ---------------------------------------------------------------------------

def constant_speed(t: float) -> float:
    """Lead vehicle holds 20 m/s throughout."""
    return 20.0


def sudden_braking(t: float) -> float:
    """
    Phase 1.5 redesign — physically survivable hard braking:

      0–20 s  : Lead at 20 m/s (ego has time to stabilise gap)
      20–35 s : Lead brakes to 10 m/s  (hard 10 m/s drop)
      35–60 s : Lead re-accelerates to 18 m/s

    Physics check with gap=40m at t=20s:
      Max closure = 10*(10/5)/2 = 10m  -> remaining gap = 30m  (SAFE)
    """
    if t < 20.0:
        return 20.0
    elif t < 35.0:
        return 10.0
    else:
        return 18.0


def stop_and_go(t: float) -> float:
    """
    Cyclic stop-and-go matching lead start speed of 20 m/s:

      0–15 s   : Lead at 20 m/s
      15–25 s  : Decelerate from 20 to 3 m/s  (linear interp)
      25–35 s  : Hold at 3 m/s (near-stop crawl)
      35–45 s  : Accelerate from 3 to 20 m/s
      45–55 s  : Hold at 20 m/s
      55–60 s  : Decelerate again to 8 m/s

    Ego must brake progressively then recover — tests both braking and
    acceleration response of each controller.
    """
    if t < 15.0:
        return 20.0
    elif t < 25.0:
        # 20 -> 3 m/s in 10s => -1.7 m/s per second
        return 20.0 - (t - 15.0) * 1.7
    elif t < 35.0:
        return 3.0
    elif t < 45.0:
        # 3 -> 20 m/s in 10s => +1.7 m/s per second
        return 3.0 + (t - 35.0) * 1.7
    elif t < 55.0:
        return 20.0
    else:
        # 20 -> 8 m/s in 5s
        return max(8.0, 20.0 - (t - 55.0) * 2.4)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SCENARIOS: dict[str, Callable[[float], float]] = {
    "constant_speed": constant_speed,
    "sudden_braking": sudden_braking,
    "stop_and_go":    stop_and_go,
}


def get_scenario(name: str) -> Callable[[float], float]:
    """
    Return scenario callable by name.

    Raises ValueError for unknown names.
    """
    if name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{name}'. Available: {list(SCENARIOS.keys())}"
        )
    return SCENARIOS[name]
