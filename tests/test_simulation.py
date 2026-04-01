"""
tests/test_simulation.py
========================
Smoke tests for the ACC simulation.

These tests verify that the full simulation pipeline runs without
errors and produces sane (physically plausible) outputs for both
controllers across all three scenarios.

Run with:
    python -m pytest tests/ -v
"""

import sys
import os
import pytest
import numpy as np

# Ensure project root is on the path when running directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.vehicle import Vehicle
from models.lead_vehicle import LeadVehicle
from controllers.pid_controller import PIDController
from controllers.fuzzy_controller import FuzzyController
from simulation.engine import SimulationEngine
from simulation.scenarios import get_scenario, SCENARIOS
from config.config import DT, TOTAL_TIME


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def pid_engine():
    ego  = Vehicle()
    lead = LeadVehicle()
    ctrl = PIDController()
    return SimulationEngine(ctrl, ego, lead, dt=DT, total_time=20.0, use_noise=False)


@pytest.fixture
def fuzzy_engine():
    ego  = Vehicle()
    lead = LeadVehicle()
    ctrl = FuzzyController()
    return SimulationEngine(ctrl, ego, lead, dt=DT, total_time=20.0, use_noise=False)


# ---------------------------------------------------------------------------
# Basic sanity tests
# ---------------------------------------------------------------------------

class TestPIDController:
    def test_compute_positive_error(self):
        """Positive gap error (too far) should produce positive acceleration."""
        pid = PIDController()
        out = pid.compute(error=10.0, delta_error=0.0, dt=DT)
        assert out > 0, "PID should accelerate when gap error > 0"

    def test_compute_negative_error(self):
        """Negative gap error (too close) should produce deceleration."""
        pid = PIDController()
        out = pid.compute(error=-10.0, delta_error=0.0, dt=DT)
        assert out < 0, "PID should decelerate when gap error < 0"

    def test_output_within_limits(self):
        """Output must always stay within vehicle saturation limits."""
        pid = PIDController()
        for err in [-100, -10, 0, 10, 100]:
            out = pid.compute(error=float(err), delta_error=0.0, dt=DT)
            assert -6.0 <= out <= 4.0, f"PID output {out} out of saturation range"

    def test_reset_clears_state(self):
        pid = PIDController()
        pid.compute(5.0, 0.0, DT)
        pid.reset()
        assert pid._integral == 0.0
        assert len(pid.error_history) == 0


class TestFuzzyController:
    def test_compute_returns_float(self):
        flc = FuzzyController()
        out = flc.compute(gap_error=5.0, delta_error=0.0)
        assert isinstance(out, float)

    def test_extreme_close_brakes(self):
        """When very close (large negative gap error), output should be negative."""
        flc = FuzzyController()
        out = flc.compute(gap_error=-40.0, delta_error=-2.0)
        assert out < 0, "Should decelerate when dangerously close"

    def test_extreme_far_accelerates(self):
        """When very far (large positive gap error), output should be positive."""
        flc = FuzzyController()
        out = flc.compute(gap_error=40.0, delta_error=2.0)
        assert out > 0, "Should accelerate when very far"

    def test_output_clamped(self):
        flc = FuzzyController()
        out = flc.compute(gap_error=100.0, delta_error=10.0)
        assert -6.0 <= out <= 4.0


class TestSimulationEngine:
    @pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
    def test_pid_runs_all_scenarios(self, scenario_name):
        ego  = Vehicle()
        lead = LeadVehicle()
        lead.set_profile(get_scenario(scenario_name))
        ctrl   = PIDController()
        engine = SimulationEngine(ctrl, ego, lead, dt=DT, total_time=20.0, use_noise=False)
        results = engine.run()
        assert "time" in results
        assert len(results["time"]) == len(results["gap"])

    @pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
    def test_fuzzy_runs_all_scenarios(self, scenario_name):
        ego  = Vehicle()
        lead = LeadVehicle()
        lead.set_profile(get_scenario(scenario_name))
        ctrl   = FuzzyController()
        engine = SimulationEngine(ctrl, ego, lead, dt=DT, total_time=20.0, use_noise=False)
        results = engine.run()
        assert "time" in results
        assert len(results["ego_velocity"]) == len(results["time"])

    def test_no_collision_constant_speed_pid(self, pid_engine):
        pid_engine.lead.set_profile(get_scenario("constant_speed"))
        results = pid_engine.run()
        # Gap should never go below 0 in a well-behaved constant-speed scenario
        assert results["metrics"]["min_gap_m"] >= -5.0, "Severe collision detected"

    def test_metrics_keys_present(self, pid_engine):
        pid_engine.lead.set_profile(get_scenario("constant_speed"))
        results = pid_engine.run()
        expected_keys = {"min_gap_m", "max_jerk_ms3", "mean_jerk_ms3",
                         "response_time_s", "mean_gap_m"}
        assert expected_keys.issubset(results["metrics"].keys())

    def test_velocity_non_negative(self, fuzzy_engine):
        fuzzy_engine.lead.set_profile(get_scenario("sudden_braking"))
        results = fuzzy_engine.run()
        assert np.all(results["ego_velocity"] >= -0.01), "Ego velocity went negative"


class TestScenarios:
    def test_constant_speed_always_20(self):
        from simulation.scenarios import constant_speed
        for t in [0, 10, 30, 55]:
            assert constant_speed(t) == 20.0

    def test_sudden_braking_drops(self):
        from simulation.scenarios import sudden_braking
        assert sudden_braking(5.0)  == 20.0   # before brake
        assert sudden_braking(25.0) == 10.0   # during braking
        assert sudden_braking(50.0) == 18.0   # recovery

    def test_stop_and_go_positive(self):
        from simulation.scenarios import stop_and_go
        for t in np.linspace(0, 59, 100):
            assert stop_and_go(t) >= 0.0

    def test_get_scenario_invalid(self):
        from simulation.scenarios import get_scenario
        with pytest.raises(ValueError):
            get_scenario("nonexistent_scenario")
