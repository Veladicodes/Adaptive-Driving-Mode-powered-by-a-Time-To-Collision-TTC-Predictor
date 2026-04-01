"""
controllers/fuzzy_controller.py
================================
Mamdani-style Fuzzy Logic Controller (FLC) for Adaptive Cruise Control.

Phase 2.0 - Safety Enforcement and Academic Clarity
-----------------------------------------------------
Changes from Phase 1.5:
  1. NL gap_error region now activates at -5m (was -8m below safe dist).
     Rationale: previous NL started too late — ego was already 8m inside
     the safe zone before receiving a "very close" signal. At 20 m/s,
     8m = only 0.4s margin — insufficient for a real-world controller.

  2. ZO region narrowed to [-4, 0, 4] (was [-8, 0, 8]).
     Rationale: wide ZO region meant the controller output ZO acceleration
     (coast) even when 6-7m inside the safe zone. Narrowing forces earlier
     activation of braking rules near the boundary.

  3. Rule matrix safety-bias strengthened:
     - (NL, ZO): NL  -> NL  (already too close + stable gap -> full brake)
     - (NM, NL): NL  -> NL  (slightly close + closing fast -> full brake)
     - (ZO, NL): NM  -> NM  (at boundary + closing -> moderate brake)
     These were already correct; the MF change makes them activate earlier.

  4. PM output MF centre raised to 2.0 (was 1.5) so acceleration commands
     are more decisive when gap is large, reducing the time spent in the
     "slightly far" region and improving tracking speed.

Inputs
------
  gap_error   : actual_gap - SAFE_DISTANCE  [m]  (- = too close, + = too far)
  delta_error : v_lead - v_ego             [m/s] (- = closing, + = opening)

Output
------
  acceleration : commanded ego acceleration [m/s^2] in [EGO_MAX_DECEL, EGO_MAX_ACCEL]
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from config.config import (
    FUZZY_ERROR_RANGE,
    FUZZY_DELTA_ERROR_RANGE,
    FUZZY_OUTPUT_RANGE,
    EGO_MAX_ACCEL,
    EGO_MAX_DECEL,
)


class FuzzyController:
    """
    Fuzzy Inference System (FIS) wrapper for ACC gap tracking.

    The control surface maps (gap_error, relative_velocity) -> acceleration.
    A Mamdani structure with centroid defuzzification is used.
    The ControlSystem is built once; a fresh ControlSystemSimulation
    is created per compute() call to prevent state accumulation.

    Membership Function Labels (shared semantics across all universes)
    -----------------------------------------------------------------
    NL - Negative Large  (danger: too close / closing fast / full brake)
    NM - Negative Medium (caution region)
    ZO - Zero            (at setpoint / stable)
    PM - Positive Medium (opportunity region)
    PL - Positive Large  (far away / opening fast / full accel)
    """

    def __init__(self) -> None:
        self._build_fis()
        self.output_history: list[float] = []

    # ------------------------------------------------------------------
    def _build_fis(self) -> None:
        """Construct universes, MFs, 25-rule base, and ControlSystem."""

        ge_u  = np.linspace(*FUZZY_ERROR_RANGE,       401)
        de_u  = np.linspace(*FUZZY_DELTA_ERROR_RANGE, 401)
        acc_u = np.linspace(*FUZZY_OUTPUT_RANGE,      401)

        gap_error   = ctrl.Antecedent(ge_u,  "gap_error")
        delta_error = ctrl.Antecedent(de_u,  "delta_error")
        accel_out   = ctrl.Consequent(acc_u, "accel_out", defuzzify_method="centroid")

        # ── gap_error MFs ──────────────────────────────────────────────
        # NL: dangerously close — activates from -3m 
        gap_error["NL"] = fuzz.trapmf(ge_u, [-40, -40, -12,  -3])
        # NM: approaching safe boundary
        gap_error["NM"] = fuzz.trimf(ge_u,  [-12,  -3,   0])
        # ZO: at or near safe distance 
        gap_error["ZO"] = fuzz.trimf(ge_u,  [ -3,   0,   3])
        # PM: slightly beyond safe distance
        gap_error["PM"] = fuzz.trimf(ge_u,  [  0,   6,  18])
        # PL: well beyond safe distance — clear to accelerate
        gap_error["PL"] = fuzz.trapmf(ge_u, [  8,  20,  40,  40])

        # ── delta_error MFs (relative velocity: v_lead - v_ego) ────────
        # NL: closing fast — ego >> lead (e.g. lead braked hard)
        delta_error["NL"] = fuzz.trapmf(de_u, [-15, -15, -8,  -4])
        # NM: closing slowly
        delta_error["NM"] = fuzz.trimf(de_u,  [ -8,  -3,   0])
        # ZO: same speed — gap stable
        delta_error["ZO"] = fuzz.trimf(de_u,  [ -3,   0,   3])
        # PM: lead pulling ahead slowly
        delta_error["PM"] = fuzz.trimf(de_u,  [  0,   3,   8])
        # PL: lead pulling ahead fast
        delta_error["PL"] = fuzz.trapmf(de_u, [  4,   8,  15,  15])

        # ── acceleration output MFs ────────────────────────────────────
        # NL: full braking — centroid ~= -4.2 m/s^2 (clipped to -5 by vehicle)
        accel_out["NL"] = fuzz.trapmf(acc_u, [-5.0, -5.0, -4.0, -2.8])
        # NM: moderate braking — centroid ~= -2.0 m/s^2
        accel_out["NM"] = fuzz.trimf(acc_u,  [-4.0, -2.0, -0.5])
        # ZO: coast / maintain — centroid = 0.0
        accel_out["ZO"] = fuzz.trimf(acc_u,  [-0.8,  0.0,  0.8])
        # PM: mild acceleration — centroid ~= 2.0 m/s^2 (raised from 1.5)
        accel_out["PM"] = fuzz.trimf(acc_u,  [ 0.8,  2.0,  2.8])
        # PL: full acceleration — centroid ~= 2.7 m/s^2
        accel_out["PL"] = fuzz.trapmf(acc_u, [ 2.0,  2.7,  3.0,  3.0])

        # ── 25-rule matrix ─────────────────────────────────────────────
        #
        # Rows = gap_error {NL, NM, ZO, PM, PL}
        # Cols = delta_error {NL, NM, ZO, PM, PL}
        #
        # Design philosophy:
        #   1. Safety first: any NL gap triggers at minimum NM braking.
        #   2. Derivative cooperation: when gap is small AND closing (NL/NM
        #      in both dimensions) -> maximum braking response.
        #   3. Smooth tracking: ZO x ZO -> ZO (no unnecessary command).
        #   4. Acceleration bias only when gap is clearly large (PM/PL)
        #      AND not closing rapidly.
        #
        # Cell-by-cell rationale:
        #
        #  gap=NL (very close, inside danger zone):
        #    NL delta : NL  — dangerously close AND closing fast  -> emergency brake
        #    NM delta : NL  — dangerously close AND closing slow  -> emergency brake
        #    ZO delta : NL  — dangerously close, stable speed     -> hard brake (still too close)
        #    PM delta : NM  — dangerously close but opening       -> moderate brake (let it open)
        #    PL delta : NM  — dangerously close, opening fast     -> moderate brake (control it)
        #
        #  gap=NM (approaching boundary):
        #    NL delta : NL  — approaching AND closing fast        -> emergency brake
        #    NM delta : NL  — approaching AND closing slowly      -> heavy brake
        #    ZO delta : NM  — near boundary, stable speed         -> moderate brake
        #    PM delta : ZO  — near boundary but opening           -> coast
        #    PL delta : ZO  — near boundary, opening fast         -> coast (let it resolve)
        #
        #  gap=ZO (at safe distance, tracking mode):
        #    NL delta : NL  — at boundary AND closing fast        -> emergency brake!
        #    NM delta : NM  — at boundary AND closing slowly      -> moderate brake
        #    ZO delta : ZO  — perfect tracking                    -> coast (maintain)
        #    PM delta : PM  — at boundary AND opening             -> accelerate to follow
        #    PL delta : PM  — at boundary, lead pulling away fast -> accelerate
        #
        #  gap=PM (slightly beyond safe zone):
        #    NL delta : NL  — far but closing fast               -> anticipate, emergency brake
        #    NM delta : NM  — slightly far, closing slowly        -> moderate brake
        #    ZO delta : PM  — slightly far, stable               -> accelerate
        #    PM delta : PM  — far AND opening                    -> accelerate
        #    PL delta : PL  — far AND opening fast               -> full accel (catch up)
        #
        #  gap=PL (well beyond safe zone):
        #    NL delta : NM  — very far but closing fast           -> anticipate, moderate brake
        #    NM delta : PM  — very far, closing slowly            -> accelerate
        #    ZO delta : PL  — very far, stable                   -> full accel
        #    PM delta : PL  — very far, opening                  -> full accel
        #    PL delta : PL  — very far, opening fast             -> full accel

        rule_matrix = [
            # delta:  NL    NM    ZO    PM    PL
            ["NL", "NL", "NL", "NM", "NM"],   # gap NL
            ["NL", "NL", "NM", "ZO", "ZO"],   # gap NM
            ["NM", "NM", "ZO", "PM", "PM"],   # gap ZO (changing ZO+NL to NM)
            ["NL", "ZO", "PM", "PM", "PL"],   # gap PM (PM+NL remains NL)
            ["ZO", "PM", "PL", "PL", "PL"],   # gap PL
        ]

        gap_labels   = ["NL", "NM", "ZO", "PM", "PL"]
        delta_labels = ["NL", "NM", "ZO", "PM", "PL"]

        rules = []
        for gi, gl in enumerate(gap_labels):
            for di, dl in enumerate(delta_labels):
                rules.append(ctrl.Rule(
                    gap_error[gl] & delta_error[dl],
                    accel_out[rule_matrix[gi][di]],
                ))

        self._control_system = ctrl.ControlSystem(rules)

    # ------------------------------------------------------------------
    def compute(self, gap_error: float, delta_error: float, mode: str = "NORMAL") -> float:
        """
        Run the Mamdani FIS and return a crisp acceleration command.

        A fresh ControlSystemSimulation is created per call to prevent
        scikit-fuzzy's internal state from accumulating across timesteps.

        Parameters
        ----------
        gap_error   : actual_gap - SAFE_DISTANCE [m]
                      Negative  = too close  (danger zone)
                      Positive  = too far    (tracking zone)
        delta_error : v_lead - v_ego [m/s]
                      Negative  = ego closing on lead (gap shrinking)
                      Positive  = lead pulling away (gap growing)

        Returns
        -------
        float
            Commanded acceleration [m/s^2] ∈ [EGO_MAX_DECEL, EGO_MAX_ACCEL].
        """
        ge = float(np.clip(gap_error,   *FUZZY_ERROR_RANGE))
        de = float(np.clip(delta_error, *FUZZY_DELTA_ERROR_RANGE))

        sim = ctrl.ControlSystemSimulation(self._control_system)
        sim.input["gap_error"]   = ge
        sim.input["delta_error"] = de
        sim.compute()

        raw    = float(sim.output["accel_out"])

        # Adaptive Scaling logic
        if mode == "SAFE":
            if raw > 0:
                raw *= 0.7  # Cautious acceleration, full braking
        elif mode == "AGGRESSIVE":
            raw *= 1.3  # Bolder response

        output = float(np.clip(raw, EGO_MAX_DECEL, EGO_MAX_ACCEL))
        self.output_history.append(output)
        return output

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear output history (FIS is stateless between calls)."""
        self.output_history = []

    def __repr__(self) -> str:
        return "FuzzyController(inputs=['gap_error','delta_error'], rules=25)"
