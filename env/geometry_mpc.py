"""Deterministic LOS rendezvous with fixed approach, acquisition and descent phases."""
import numpy as np

from dynamics.lie import so3_exp
from env.t1_gstar import GStarPlan
from env.t1_n_task import T1N_KAPPA
from env.t1_p_stage import relative_inertial
from env.t2_stage import T2StageEnv, angle_deg


class GeometricReference:
    """Choose a braking-safe LOS staging point, acquire the moving LOS, then descend."""

    def __init__(self):
        self.phase = "approach"
        self.descent = GStarPlan(tau_s=0.0, kappa=T1N_KAPPA)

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
        elif self.phase in ("acquire", "descend") and metrics.range_m <= 9.5 and los_angle <= 50:
            self.phase = "acquire"
        elif metrics.range_m <= 8.8 and angle_deg(q, target.rotation @ so3_exp(5.0 * target.omega) @ axis) <= 24:
            self.phase = "acquire"
        else:
            self.phase = "approach"

    def __call__(self, env, metrics):
        target = env.target_state
        task = env.config.task
        dt = env.config.dt_s
        count = env.mpc_config.horizon_steps + 1
        if self.phase == "descend":
            path = self.descent._descent_path(env, metrics, count)
        elif self.phase == "acquire":
            path = np.repeat((7.6 * np.asarray(task.approach_axis))[:, None], count, axis=1)
        else:
            q, _ = relative_inertial(env)
            los = q / np.linalg.norm(q)
            omega = target.rotation @ target.omega
            pole = omega / max(np.linalg.norm(omega), 1.e-12)
            port = target.rotation @ task.approach_axis
            cosine = float(np.clip(port @ pole, -1, 1))
            azimuth = los - float(los @ pole) * pole
            norm = np.linalg.norm(azimuth)
            direction = los if norm <= 1.e-9 else cosine * pole + np.sqrt(1 - cosine**2) * azimuth / norm
            waypoint = 7.8 * direction
            path = np.column_stack([(target.rotation @ so3_exp(j * dt * target.omega)).T @ waypoint
                                    for j in range(count)])
        return path[:, 0].copy(), path


def run_geometric_mpc(opening, options):
    from collections import Counter
    from time import perf_counter
    from env.t1_env import audit_metrics

    env = T2StageEnv(openings=[opening], shaping=False, **options)
    env.reset(options={"opening": opening})
    t1 = env.env
    t1.audit_timing = True
    env.generator = None
    ref = GeometricReference()
    phases = Counter()
    start = perf_counter()
    reward, event = 0., None
    transitions = []
    while event is None:
        t = t1.time_s
        prior = ref.phase
        ref.update(t1, t1.metrics())
        phases[ref.phase] += 1
        if prior != ref.phase or not transitions:
            transitions.append({"t": t, "phase": ref.phase})
        value, _, _, info = t1.step(reference=ref)
        reward += value
        event = info["event"]
        if event is None and t1._delta_v >= env.mission["budget_m_s"]:
            event = "resource_exhausted"
            reward -= t1.config.reward.timeout_penalty
    return {"opening": opening, "event": event, "return": reward, "time_s": t1.time_s, "delta_v": t1._delta_v,
            "wall_s": perf_counter()-start, "mission": env.mission, "phases": dict(phases), "phase_transitions": transitions,
            "violations": info.get("violations"), "min_margins": t1.summary()["min_margins"],
            "planning_calls": {"mpc": t1.summary()["control_steps"], "variable_arrival_planner": 0},
            "command_wall_s": t1.command_wall_s,
            "terminal": audit_metrics(t1.metrics())["terminal"]}
