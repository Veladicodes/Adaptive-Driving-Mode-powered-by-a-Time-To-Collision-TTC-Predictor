"""
main.py
=======
Entry point for the Fuzzy Logic-Based Adaptive Cruise Control simulation.

Usage
-----
    python main.py                              # defaults: fuzzy, sudden_braking
    python main.py --controller pid             # PID controller
    python main.py --scenario stop_and_go       # stop-and-go scenario
    python main.py --controller fuzzy --scenario constant_speed --no-noise
    python main.py --compare                    # run both controllers, plot comparison

Available controllers : fuzzy, pid
Available scenarios   : constant_speed, sudden_braking, stop_and_go
"""

import argparse
import sys

from config.config import DT, TOTAL_TIME
from models.vehicle import Vehicle
from models.lead_vehicle import LeadVehicle
from controllers.fuzzy_controller import FuzzyController
from controllers.pid_controller import PIDController
from simulation.engine import SimulationEngine
from simulation.scenarios import get_scenario, SCENARIOS
from visualization.plotter import plot_all, compare_controllers, overlay_comparison
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_engine(controller_name: str, scenario_name: str, use_noise: bool, use_adaptive: bool = False) -> SimulationEngine:
    """Instantiate the full simulation stack for a given controller + scenario."""
    ego  = Vehicle()
    lead = LeadVehicle()
    lead.set_profile(get_scenario(scenario_name))

    if controller_name == "fuzzy":
        controller = FuzzyController()
    elif controller_name == "pid":
        controller = PIDController()
    else:
        raise ValueError(f"Unknown controller: '{controller_name}'. Choose 'fuzzy' or 'pid'.")

    return SimulationEngine(
        controller=controller,
        ego=ego,
        lead=lead,
        dt=DT,
        total_time=TOTAL_TIME,
        use_noise=use_noise,
        adaptive=use_adaptive,
    )


def print_metrics(results: dict) -> None:
    """Pretty-print the performance metrics table."""
    m = results["metrics"]
    ctrl = results.get("controller_type", "N/A")

    rt = m.get("response_time_s", None)
    if rt is None:
        rt_display = "N/A (never recovered)"
    elif rt == 0.0:
        rt_display = "0.0 s (no violation)"
    else:
        rt_display = f"{rt:.2f} s"

    print(f"\n{'='*48}")
    print(f"  Metrics -- {ctrl}")
    print(f"{'='*48}")
    print(f"  {'Min gap [m]':<30} {m['min_gap_m']:>8.2f}")
    print(f"  {'Mean gap [m]':<30} {m['mean_gap_m']:>8.2f}")
    print(f"  {'Gap std [m]':<30} {m['gap_std_m']:>8.2f}")
    print(f"  {'Time below safe [s]':<30} {m['time_below_safe_s']:>8.1f}")
    print(f"  {'Collision':<30} {'YES' if m['collision'] else 'NO':>8}")
    print(f"  {'Max jerk [m/s3]':<30} {m['max_jerk_ms3']:>8.3f}")
    print(f"  {'Mean jerk [m/s3]':<30} {m['mean_jerk_ms3']:>8.4f}")
    print(f"  {'Response time':<30} {rt_display:>20}")
    print(f"  {'Max accel [m/s2]':<30} {m['max_ego_accel_ms2']:>8.2f}")
    print(f"  {'Max brake [m/s2]':<30} {m['min_ego_accel_ms2']:>8.2f}")
    print(f"{'='*48}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ACC Simulation — Fuzzy Logic vs PID Controller"
    )
    parser.add_argument(
        "--controller",
        choices=["fuzzy", "pid"],
        default="fuzzy",
        help="Controller to use (default: fuzzy)",
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="sudden_braking",
        help="Driving scenario (default: sudden_braking)",
    )
    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Disable sensor noise (clean simulation)",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Enable the Adaptive Driving Mode Selector (Prediction Layer)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run both controllers and produce a side-by-side comparison plot",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="PATH",
        help="Save figure to this file path (e.g. data/result.png)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_noise = not args.no_noise

    print(f"\n{'═'*50}")
    print(f"  ACC Simulation — Phase 0")
    print(f"  Scenario   : {args.scenario}")
    print(f"  Sensor noise: {'ON' if use_noise else 'OFF'}")
    print(f"{'═'*50}")

    if args.compare:
        # ── Run both controllers ───────────────────────────────────────
        print("\n[*] Running FuzzyController …")
        fuzzy_engine  = build_engine("fuzzy", args.scenario, use_noise, args.adaptive)
        fuzzy_results = fuzzy_engine.run()
        print_metrics(fuzzy_results)

        print("[*] Running PIDController …")
        pid_engine    = build_engine("pid", args.scenario, use_noise, args.adaptive)
        pid_results   = pid_engine.run()
        print_metrics(pid_results)

        fig = overlay_comparison(
            fuzzy_results,
            pid_results,
            scenario_name=args.scenario,
            save_path=args.save,
        )

    else:
        # ── Run single controller ──────────────────────────────────────
        print(f"\n[*] Running {args.controller.upper()}Controller …")
        engine  = build_engine(args.controller, args.scenario, use_noise, args.adaptive)
        results = engine.run()
        print_metrics(results)

        fig = plot_all(
            results,
            scenario_name=args.scenario,
            save_path=args.save,
        )

    plt.tight_layout()
    plt.show()
    print("[*] Done.")


if __name__ == "__main__":
    main()
