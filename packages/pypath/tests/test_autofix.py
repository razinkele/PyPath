"""Tests for core autofix module."""

import numpy as np

from pypath.core.autofix import AutofixResult, autofix_parameters, diagnose_crash_causes


class MockRpath:
    """A balanced model as ``rpath()`` gives it, as far as the autofix reads it.

    Its arrays start at 0 with the model's first group (there is no
    "Outside" in a balanced model), and the diet matrix has a row per prey
    and a last row of imports, and a column per living group. The mock
    this replaces had "Outside" first and a square matrix read by rows,
    which is the layout the autofix wrongly assumed (see
    test_autofix_diagnosis.py for the same checks on real models).
    """

    def __init__(self, num_living=3, num_dead=1):
        n = num_living + num_dead
        self.NUM_LIVING = num_living
        self.NUM_DEAD = num_dead
        self.NUM_GROUPS = n
        self.Group = [f"G{i + 1}" for i in range(n)]
        self.type = np.array([0.0] * num_living + [2.0] * num_dead)
        self.EE = np.array([0.8] * num_living + [0.0] * num_dead)
        self.QB = np.array([5.0] * num_living + [0.0] * num_dead)
        self.PB = np.array([1.0] * num_living + [0.0] * num_dead)
        self.DC = np.zeros((n + 1, num_living))
        # every consumer but the first eats the group before it
        for g in range(1, num_living):
            self.DC[g - 1, g] = 1.0


class MockRsimParams:
    """Minimal mock RsimParams for autofix tests."""

    def __init__(self, n_links=5, n_groups=5):
        self.B_BaseRef = np.ones(n_groups) * 10.0
        self.VV = np.ones(n_links) * 2.0
        self.QQ = np.ones(n_links) * 1.0
        self.DD = np.ones(n_links) * 1.0
        self.PreyFrom = np.arange(n_links)
        self.PreyTo = np.arange(n_links)


class TestDiagnoseCrashCauses:
    """Tests for diagnose_crash_causes."""

    def test_healthy_model_no_critical(self):
        rpath = MockRpath()
        rpath.QB[0] = 0.0  # G1 is a producer (no diet needed)
        rpath.type[0] = 1.0
        rpath.DC[:, 1] = [1.0, 0.0, 0.0, 0.0, 0.0]  # G2 eats G1
        rpath.DC[:, 2] = [0.5, 0.5, 0.0, 0.0, 0.0]  # G3 eats G1 and G2
        params = MockRsimParams(n_links=3, n_groups=5)
        result = diagnose_crash_causes(rpath, params)
        assert len(result["critical"]) == 0

    def test_ee_greater_than_one_detected(self):
        rpath = MockRpath()
        rpath.EE[1] = 1.5  # G2, the model's second group, is over-exploited
        params = MockRsimParams(n_links=3, n_groups=5)
        result = diagnose_crash_causes(rpath, params)
        ee_issues = [i for i in result["critical"] if i["type"] == "ee_too_high"]
        assert len(ee_issues) == 1
        assert ee_issues[0]["group"] == 2  # its Ecosim number
        assert "(G2)" in ee_issues[0]["message"]

    def test_low_biomass_warned(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        params.B_BaseRef[1] = 0.0001  # Very low
        result = diagnose_crash_causes(rpath, params)
        low_bio = [i for i in result["warnings"] if i["type"] == "low_biomass"]
        assert len(low_bio) >= 1

    def test_high_vulnerability_warned(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        params.VV[0] = 100.0  # Very high
        result = diagnose_crash_causes(rpath, params)
        high_vv = [i for i in result["warnings"] if i["type"] == "high_vulnerability"]
        assert len(high_vv) >= 1


class TestAutofixParameters:
    """Tests for autofix_parameters."""

    def test_caps_high_vulnerability(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        params.VV[0] = 100.0
        fixed, result = autofix_parameters(rpath, params)
        assert fixed.VV[0] <= 5.0
        assert len(result.fixes_applied) > 0

    def test_aggressive_mode_lower_caps(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        params.VV[0] = 4.0  # Above aggressive cap (3) but below default (5)
        fixed, result = autofix_parameters(rpath, params, aggressive=True)
        assert fixed.VV[0] <= 3.0

    def test_no_fixes_needed(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        fixed, result = autofix_parameters(rpath, params)
        assert len(result.fixes_applied) == 0
        assert result.success is True

    def test_result_is_autofix_result(self):
        rpath = MockRpath()
        params = MockRsimParams(n_links=3, n_groups=5)
        _, result = autofix_parameters(rpath, params)
        assert isinstance(result, AutofixResult)
