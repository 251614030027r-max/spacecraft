from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from train.t2_mve_sac import TrainingLog


def test_intervention_denominator_and_independent_worker_counts(tmp_path):
    log = TrainingLog(tmp_path)
    def record(worker, kind, proposal=True):
        log.transition(worker, dict(accepts_proposal=proposal, kind=kind, own_event=kind == 'keep'))

    record(0, 'keep')
    record(1, 'correct')
    record(0, None, proposal=False)
    record(0, 'none')
    counts = log.end_counts(0)
    assert counts == dict(transitions=3, executor_only=1, proposals=2, applicable=2,
                          keep=1, none=1, own_event=1)
    log.episode(log.decisions, dict(event='timeout', return_true=-100, return_shaped=-102,
                                    decision_counts=counts))
    record(1, 'launch')
    counts = log.end_counts(1)
    assert counts['correct'] == counts['launch'] == 1
    log.episode(log.decisions, dict(event='success', return_true=90, return_shaped=88,
                                    decision_counts=counts))
    log.close()
    events = EventAccumulator(str(tmp_path)).Reload()
    def values(tag):
        return [(e.step, e.value) for e in events.Scalars(tag)]
    assert values('rolling/intervention_rate_100') == [(3, 0.0), (4, 0.5)]
    assert values('rolling/true_return_100') == [(3, -100.0), (4, -5.0)]
    assert values('decision/replaced') == [(1, 0.0), (2, 1.0), (3, 0.0), (4, 1.0)]


def test_uncoordinated_policy_has_decisions_without_an_intervention_rate(tmp_path):
    log = TrainingLog(tmp_path)
    log.transition(0, dict(accepts_proposal=True, kind=None, own_event=False))
    log.episode(log.decisions, dict(event='success', return_true=1, return_shaped=2,
                                    decision_counts=log.end_counts(0)))
    log.close()
    events = EventAccumulator(str(tmp_path)).Reload()
    assert 'rolling/intervention_rate_100' not in events.Tags()['scalars']
    assert events.Scalars('episode/return_true')[0].step == 1
