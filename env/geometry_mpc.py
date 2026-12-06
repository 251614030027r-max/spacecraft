"""Deterministic LOS rendezvous with fixed approach, acquisition and descent phases."""
import numpy as np

from dynamics.lie import so3_exp
from env.t1_gstar import GStarPlan
from env.t1_n_task import T1N_KAPPA
from env.t1_p_stage import relative_inertial
from env.t2_stage import BRIDGE_RANGE_M, STAGE_S, T2StageEnv, _safe_stage_end, angle_deg, d_authority


class GeometricReference:
    """Choose a braking-safe LOS staging point, acquire the moving LOS, then descend."""

    def __init__(self):
        self.phase = "approach"
        self.descent = GStarPlan(tau_s=0.0, kappa=T1N_KAPPA)
        self.stage_solves = 0

    def plan_approach(self, stage_env):
        env = stage_env.env
        g = stage_env.generator
        q, v = relative_inertial(env)
        t = env.target_state
        los = q / np.linalg.norm(q)
        omega = t.rotation @ t.omega
        pole = omega / max(np.linalg.norm(omega), 1.e-12)
        port = t.rotation @ env.config.task.approach_axis
        cosine = float(np.clip(port @ pole, -1, 1))
        azimuth = los - float(los @ pole) * pole
        norm = np.linalg.norm(azimuth)
        direction = los if norm <= 1.e-9 else cosine * pole + np.sqrt(1 - cosine**2) * azimuth / norm
        target = (7.8 * direction - q) / STAGE_S
        target *= min(1.0, 0.20 / max(np.linalg.norm(target), 1.e-12))
        change = target - v
        limit = 2 * d_authority(g.mass) / STAGE_S
        vel = v + change * min(1.0, limit / max(np.linalg.norm(change), 1.e-12))
        vel, _ = _safe_stage_end(q, v, vel, STAGE_S, env.config.task)
        self.stage_solves += 1
        plan = g.planner.solve(q, v, q + (v + vel) * STAGE_S / 2, vel)
        if plan["feasible"]:
            g.mode, g.plan, g.plan_start_s, g.hold_position = "stage", plan, env.time_s, None
        else:
            g._enter_hold(stage_env.info_env, "hold:geometry_rejected")

    def update(self, env, metrics):
        q, v = relative_inertial(env)
        target = env.target_state
        axis = env.config.task.approach_axis
        normal = target.rotation @ axis
        omega = target.rotation @ target.omega
        los_angle = angle_deg(q, normal)
        tracking_error = np.linalg.norm(v - np.cross(omega, q))
        if metrics.mouth_region or (metrics.in_cone and self.phase == "descend"):
            self.phase = "descend"
        elif metrics.range_m <= 8.5 and los_angle <= 18 and tracking_error <= 0.23:
            self.phase = "descend"
        elif self.phase in ("acquire", "descend") and metrics.range_m <= BRIDGE_RANGE_M and los_angle <= 50:
            self.phase = "acquire"
        elif metrics.range_m <= BRIDGE_RANGE_M and angle_deg(q, target.rotation @ so3_exp(5.0 * target.omega) @ axis) <= 24:
            self.phase = "acquire"
        else:
            self.phase = "approach"

    def __call__(self, env, metrics):
        task = env.config.task
        count = env.mpc_config.horizon_steps + 1
        if self.phase == "descend":
            path = self.descent._descent_path(env, metrics, count)
        else:
            path = np.repeat((7.6 * np.asarray(task.approach_axis))[:, None], count, axis=1)
        return path[:, 0].copy(), path


def run_geometric_mpc(opening, options):
    from collections import Counter
    from time import perf_counter
    from env.t1_env import audit_metrics

    env = T2StageEnv(openings=[opening], shaping=False, **options)
    env.reset(options={"opening": opening})
    t1 = env.env
    t1.audit_timing = True
    ref = GeometricReference()
    phases = Counter()
    start = perf_counter()
    reward, event = 0., None
    transitions = []
    next_stage_time = 0.
    while event is None:
        t = t1.time_s
        prior = ref.phase
        ref.update(t1, t1.metrics())
        phases[ref.phase] += 1
        if prior != ref.phase or not transitions:
            transitions.append({"t": t, "phase": ref.phase})
        if ref.phase == "approach":
            if prior != ref.phase or t >= next_stage_time - 1.e-8:
                ref.plan_approach(env)
                next_stage_time = t + STAGE_S
            value, _, _, info = t1.step(reference=env._reference)
        else:
            env.generator.mode = "bridge"
            value, _, _, info = t1.step(reference=ref)
        reward += value
        event = info["event"]
        if event is None and t1._delta_v >= env.mission["budget_m_s"]:
            event = "resource_exhausted"
            reward -= t1.config.reward.timeout_penalty
    return {"opening": opening, "event": event, "return": reward, "time_s": t1.time_s, "delta_v": t1._delta_v,
            "wall_s": perf_counter()-start, "mission": env.mission, "phases": dict(phases), "phase_transitions": transitions,
            "violations": info.get("violations"), "min_margins": t1.summary()["min_margins"],
            "planning_calls": {"mpc": t1.summary()["control_steps"] - env.far_field_controls,
                               "stage_solves": ref.stage_solves, "variable_arrival_planner": 0},
            "command_wall_s": t1.command_wall_s,
            "terminal": audit_metrics(t1.metrics())["terminal"]}
