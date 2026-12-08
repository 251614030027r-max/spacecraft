from types import SimpleNamespace

import numpy as np
import pytest

from env.t2_probe import PROBE_GRID
from env.t2_stage import T2StageEnv


@pytest.mark.parametrize('own,last,event_time,entry_dv,expected', [
    (True, True, 12, 0.2, 'keep'),
    (False, False, 12, 0.2, 'none'),
    (False, True, 16, 0.2, 'correct'),
    (False, True, 18, 0.2, 'launch'),
    (False, True, 16, 3.1, 'launch'),
])
def test_local_candidate_order(monkeypatch, own, last, event_time, entry_dv, expected):
    env = T2StageEnv(coordination=True, coord_rule='candidate_local')
    env.reset(options={'opening': 294300})
    env.prober = SimpleNamespace(probe_intent=lambda *a: dict(event=own, t=12))
    rows = [dict(event=i == 2, t=event_time, kind='entry', dv=0.1, dv_entry=entry_dv)
            for i in range(len(PROBE_GRID))]
    monkeypatch.setattr(env, '_opportunity_eval', lambda: dict(rows=rows, args=()))
    monkeypatch.setattr(env, '_last_window', lambda: last)
    calls = []
    monkeypatch.setattr(env, '_launch_direct', lambda check_window: calls.append(check_window) or True)
    action = np.array([0.4, 0.25])
    selected, record = env._coordinate(action)
    assert record['kind'] == expected
    assert calls == ([False] if expected == 'launch' else [])
    np.testing.assert_equal(selected, PROBE_GRID[2] if expected == 'correct' else action)


def test_direct_entry_respects_local_range_and_time(monkeypatch):
    from env import t2_stage
    env = T2StageEnv()
    env.reset(options={'opening': 294300})
    calls = []
    monkeypatch.setattr(env.generator.bridge, 'decide', lambda _, tau: calls.append(tau))
    monkeypatch.setattr(t2_stage, 'relative_inertial', lambda e: (np.array([12.01, 0, 0]), np.zeros(3)))
    assert not env.start_direct_gstar(local=True) and not calls
    monkeypatch.setattr(t2_stage, 'relative_inertial', lambda e: (np.array([12.0, 0, 0]), np.zeros(3)))
    assert not env.start_direct_gstar(local=True)
    assert calls == [20, 30, 40, 50, 60]
    calls.clear()
    assert not env.start_direct_gstar()
    assert max(calls) > 60


def test_cross_stage_candidate_survives_failed_direct_entry(monkeypatch):
    env = T2StageEnv(coordination=True, coord_rule='candidate_coverage')
    env.reset(options={'opening': 294300})
    env.prober = SimpleNamespace(probe_intent=lambda *a: dict(event=0, t=48))
    rows = [dict(event=i in (0, 4), t=32 if i == 0 else 34, kind='entry', dv=0.1)
            for i in range(len(PROBE_GRID))]
    monkeypatch.setattr(env, '_opportunity_eval', lambda: dict(rows=rows, args=()))
    monkeypatch.setattr(env, '_last_window', lambda: True)
    monkeypatch.setattr(env, '_launch_direct', lambda check_window: False)
    action, record = env._coordinate(np.zeros(2))
    assert record['kind'] == 'correct' and record['alt_t'] == 32
    np.testing.assert_equal(action, np.asarray(PROBE_GRID[0]))


def test_r4_onboard_prediction_independent_of_truth_inertia():
    from dynamics.lie import so3_exp
    from dynamics.types import SpacecraftParameters
    from env.t2_stage import InfoEnv
    env = T2StageEnv(constant_rate_mpc=True)
    env.reset(options={'opening': 294300})
    truth = env.env
    model = truth.controller.reference_model
    target = truth.target_state
    before = model.propagate_target(target, 0.0)
    original = truth.target_parameters
    assert not np.array_equal(original.inertia, np.eye(3))
    truth.target_parameters = SpacecraftParameters(original.mass, np.diag([11., 43., 57.]))
    proxy = InfoEnv(truth, constant_rate_mpc=True)
    np.testing.assert_array_equal(proxy.target_parameters.inertia, np.eye(3))
    after = model.propagate_target(target, 0.0)
    np.testing.assert_array_equal(before.rotation, after.rotation)
    np.testing.assert_allclose(after.rotation, target.rotation @ so3_exp(target.omega * model.dt_s), atol=1e-12, rtol=0)
    np.testing.assert_allclose(after.omega, target.omega, atol=1e-13, rtol=0)
    assert model.target_parameters is not original
