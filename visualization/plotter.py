"""
visualization/plotter.py
========================
Plotting utilities for ACC simulation results.

Phase 1.5 Fixes
---------------
* compare_controllers no longer mutates caller's result dicts (was a bug).
* Added overlay_comparison() — both controllers on the SAME axes for direct
  visual comparison (more useful than side-by-side).
* Improved titles: include scenario name and safety threshold annotation.
* Added shaded danger zone (gap < SAFE_DISTANCE) in gap plots.
* Acceleration plot shows horizontal zero-line annotation.
* Consistent axis limits where applicable.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from config.config import SAFE_DISTANCE

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
_FUZZY_COLOR = "#2196F3"   # blue
_PID_COLOR   = "#FF5722"   # deep orange
_LEAD_COLOR  = "#4CAF50"   # green
_REF_COLOR   = "#FF9800"   # amber
_DANGER_COLOR = "#FFCDD2"  # light red fill for danger zone

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 100,
})


# ---------------------------------------------------------------------------
# Individual panel helpers
# ---------------------------------------------------------------------------

def plot_gap(results: dict, ax=None, label: str = None,
             scenario_name: str = "") -> plt.Axes:
    """
    Gap vs time with safe-distance reference line and danger zone shading.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))

    lbl   = label or results.get("controller_type", "Controller")
    color = _FUZZY_COLOR if "Fuzzy" in lbl else _PID_COLOR
    t, gap = results["time"], results["gap"]

    ax.plot(t, gap, color=color, linewidth=2.0, label=lbl, zorder=3)
    ax.axhline(SAFE_DISTANCE, color=_REF_COLOR, linestyle="--", linewidth=1.4,
               label=f"Safe distance = {SAFE_DISTANCE} m", zorder=2)

    # Shade danger zone (gap < SAFE_DISTANCE)
    ax.fill_between(t, gap, SAFE_DISTANCE,
                    where=(gap < SAFE_DISTANCE),
                    color=_DANGER_COLOR, alpha=0.6,
                    label="Safety violation", zorder=1)

    min_g = float(np.min(gap))
    ax.annotate(f"min={min_g:.1f} m",
                xy=(t[int(np.argmin(gap))], min_g),
                xytext=(8, 8), textcoords="offset points",
                fontsize=9, color=color)

    title = "Inter-Vehicle Gap vs Time"
    if scenario_name:
        title += f"  [{scenario_name}]"
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Gap [m]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])
    return ax


def plot_velocity(results: dict, ax=None, label: str = None,
                  scenario_name: str = "") -> plt.Axes:
    """
    Ego and lead vehicle velocity vs time.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))

    prefix    = label or results.get("controller_type", "Controller")
    ego_color = _FUZZY_COLOR if "Fuzzy" in prefix else _PID_COLOR
    t         = results["time"]

    ax.plot(t, results["ego_velocity"],  color=ego_color,  linewidth=2.0,
            label=f"Ego ({prefix})", zorder=3)
    ax.plot(t, results["lead_velocity"], color=_LEAD_COLOR, linestyle="--",
            linewidth=1.5, label="Lead vehicle", zorder=2)

    title = "Vehicle Velocity vs Time"
    if scenario_name:
        title += f"  [{scenario_name}]"
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity [m/s]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])
    return ax


def plot_acceleration(results: dict, ax=None, label: str = None,
                      scenario_name: str = "") -> plt.Axes:
    """
    Ego vehicle acceleration vs time with comfort band annotation.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))

    lbl   = label or results.get("controller_type", "Controller")
    color = _FUZZY_COLOR if "Fuzzy" in lbl else _PID_COLOR
    t, acc = results["time"], results["ego_acceleration"]

    ax.plot(t, acc, color=color, linewidth=2.0, label=lbl, zorder=3)
    ax.axhline(0.0, color="grey", linestyle=":", linewidth=0.8, zorder=1)
    # Comfort band: |a| < 1 m/s^2
    ax.axhspan(-1.0, 1.0, color="lightgrey", alpha=0.25,
               label="Comfort band (|a|<1 m/s²)", zorder=0)

    title = "Ego Acceleration vs Time"
    if scenario_name:
        title += f"  [{scenario_name}]"
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Acceleration [m/s²]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])
    return ax


# ---------------------------------------------------------------------------
# Multi-panel summary (single controller run)
# ---------------------------------------------------------------------------

def plot_all(results: dict, scenario_name: str = "Simulation",
             save_path: str = None) -> plt.Figure:
    """
    3-panel stacked summary: gap, velocity, acceleration.
    """
    ctrl = results.get("controller_type", "Controller")
    m    = results.get("metrics", {})

    rt = m.get('response_time_s', None)
    rt_str = f"{rt:.1f} s" if isinstance(rt, float) else ("0.0 s" if rt == 0.0 else "N/A")

    fig = plt.figure(figsize=(11, 10))
    fig.suptitle(
        f"ACC Simulation  |  Controller: {ctrl}  |  Scenario: {scenario_name}\n"
        f"min_gap={m.get('min_gap_m',float('nan')):.1f} m   "
        f"mean_jerk={m.get('mean_jerk_ms3',float('nan')):.3f} m/s3   "
        f"response={rt_str}",
        fontsize=12, fontweight="bold"
    )

    gs = gridspec.GridSpec(3, 1, hspace=0.5, top=0.88)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    plot_gap(results,          ax=ax1, scenario_name=scenario_name)
    plot_velocity(results,     ax=ax2, scenario_name=scenario_name)
    plot_acceleration(results, ax=ax3, scenario_name=scenario_name)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plotter] Saved -> {save_path}")

    return fig


# ---------------------------------------------------------------------------
# Overlay comparison (both controllers on same axes)
# ---------------------------------------------------------------------------

def overlay_comparison(fuzzy_results: dict, pid_results: dict,
                       scenario_name: str = "Comparison",
                       save_path: str = None) -> plt.Figure:
    """
    3-panel figure with BOTH controllers overlaid on each panel.
    This is the clearest way to visually compare controller behaviours.

    Parameters
    ----------
    fuzzy_results, pid_results : dict
        Result dicts from SimulationEngine.run() -- NOT mutated.
    """
    fm = fuzzy_results.get("metrics", {})
    pm = pid_results.get("metrics", {})

    def _rt_str(m: dict) -> str:
        rt = m.get('response_time_s', None)
        if rt is None:
            return "N/A"
        return f"{rt:.1f} s"

    fig = plt.figure(figsize=(11, 10))
    fig.suptitle(
        "Fuzzy vs PID -- Safety and Comfort Comparison\n"
        f"Scenario: {scenario_name}   |   "
        f"Fuzzy: min_gap={fm.get('min_gap_m',float('nan')):.1f}m  "
        f"jerk={fm.get('mean_jerk_ms3',float('nan')):.3f}  "
        f"recovery={_rt_str(fm)}     "
        f"PID: min_gap={pm.get('min_gap_m',float('nan')):.1f}m  "
        f"jerk={pm.get('mean_jerk_ms3',float('nan')):.3f}  "
        f"recovery={_rt_str(pm)}",
        fontsize=10, fontweight="bold"
    )

    gs = gridspec.GridSpec(3, 1, hspace=0.55, top=0.85)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]

    t = fuzzy_results["time"]

    # ── Panel 1: Gap ──────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t, fuzzy_results["gap"], color=_FUZZY_COLOR,
            linewidth=2.0, label="Fuzzy", zorder=3)
    ax.plot(t, pid_results["gap"],   color=_PID_COLOR,
            linewidth=2.0, label="PID",   zorder=3, linestyle="-.")
    ax.axhline(SAFE_DISTANCE, color=_REF_COLOR, linestyle="--", linewidth=1.2,
               label=f"Safe dist ({SAFE_DISTANCE} m)", zorder=2)
    ax.fill_between(t, fuzzy_results["gap"], SAFE_DISTANCE,
                    where=(fuzzy_results["gap"] < SAFE_DISTANCE),
                    color=_FUZZY_COLOR, alpha=0.12, zorder=1)
    ax.fill_between(t, pid_results["gap"], SAFE_DISTANCE,
                    where=(pid_results["gap"] < SAFE_DISTANCE),
                    color=_PID_COLOR, alpha=0.12, zorder=1)
    ax.set_title(f"Inter-Vehicle Gap vs Time  [{scenario_name}]", fontweight="bold")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Gap [m]")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])

    # ── Panel 2: Velocity ─────────────────────────────────────────────
    ax = axes[1]
    ax.plot(t, fuzzy_results["ego_velocity"], color=_FUZZY_COLOR,
            linewidth=2.0, label="Ego (Fuzzy)", zorder=3)
    ax.plot(t, pid_results["ego_velocity"],   color=_PID_COLOR,
            linewidth=2.0, label="Ego (PID)",   zorder=3, linestyle="-.")
    ax.plot(t, fuzzy_results["lead_velocity"], color=_LEAD_COLOR,
            linewidth=1.5, linestyle="--", label="Lead vehicle", zorder=2)
    ax.set_title(f"Vehicle Velocity vs Time  [{scenario_name}]", fontweight="bold")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Velocity [m/s]")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])

    # ── Panel 3: Acceleration ─────────────────────────────────────────
    ax = axes[2]
    ax.plot(t, fuzzy_results["ego_acceleration"], color=_FUZZY_COLOR,
            linewidth=2.0, label="Fuzzy", zorder=3)
    ax.plot(t, pid_results["ego_acceleration"],   color=_PID_COLOR,
            linewidth=2.0, label="PID",   zorder=3, linestyle="-.")
    ax.axhline(0, color="grey", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhspan(-1.0, 1.0, color="lightgrey", alpha=0.2,
               label="Comfort band", zorder=0)
    ax.set_title(f"Ego Acceleration vs Time  [{scenario_name}]", fontweight="bold")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Acceleration [m/s²]")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(t[0], t[-1])

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plotter] Saved -> {save_path}")

    return fig


# ---------------------------------------------------------------------------
# Side-by-side comparison (kept for backward compatibility, bug fixed)
# ---------------------------------------------------------------------------

def compare_controllers(fuzzy_results: dict, pid_results: dict,
                        scenario_name: str = "Comparison",
                        save_path: str = None) -> plt.Figure:
    """
    3x2 grid: Fuzzy (left column) vs PID (right column).
    BUG FIX: no longer mutates the caller's result dicts.
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharey="row")
    fig.suptitle(
        f"Fuzzy vs PID Side-by-Side  |  Scenario: {scenario_name}",
        fontsize=13, fontweight="bold",
    )

    for col, (res, lbl) in enumerate(
        [(fuzzy_results, "FuzzyController"), (pid_results, "PIDController")]
    ):
        # Work on a shallow copy to avoid mutating caller's dict
        r = dict(res)
        r["controller_type"] = lbl
        plot_gap(r,          ax=axes[0, col], label=lbl, scenario_name=scenario_name)
        plot_velocity(r,     ax=axes[1, col], label=lbl, scenario_name=scenario_name)
        plot_acceleration(r, ax=axes[2, col], label=lbl, scenario_name=scenario_name)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plotter] Saved -> {save_path}")

    return fig
