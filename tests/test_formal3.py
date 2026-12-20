"""Round-3 formal stage (docs/final_method/ROUND3.md section 5): registry, the shared formal read-out with the
robustness switches and the spin curve, and the delivery pack."""
import json

from experiments import final
from experiments import formal_r2_readout as FR
from tests.test_pack import _result


def test_formal3_registry():
    reg = final.registry(); st = final.stage_of('formal3')
    assert st['steps'] == 6000 and st['seeds'] == [50, 51, 52] and st['variants'] == {'ECC': ['ECC_V4F']}
    assert final.stage_configs(st) == {'ECC_V4F', 'SAC_MPC', 'TD3_MPC'} and st['fixed'] == ['pure', 'c_10_0', 'b_10']
    used = set().union(*(set(final.block(v['eval_openings'])) for k, v in reg['protocol']['stages'].items() if k != 'formal3'))
    assert not set(final.block(st['eval_openings'])) & used and set(final.block(st['eval_openings'])) <= set(range(300296, 1000000))
    for sw in st['eval_switches']:
        assert 'ECC_V4F' in reg['eval_switches'][sw]['applies_to']
    assert not set(st['seeds']) & {20, 21, 22, 30, 31, 32, 40, 41, 42}


def _fake_formal3(root):
    reg = final.registry(); st = final.stage_of('formal3'); ops = final.block(st['eval_openings'])
    for cfg in ('ECC_V4F', 'SAC_MPC', 'TD3_MPC'):
        for seed in st['seeds']:
            run = root / 'B' / f'TRAIN_{cfg}_s{seed}'; (run / 'tb').mkdir(parents=True)
            m = {'algo': reg['trained'][cfg]['algo'], **final.env_kwargs(reg['trained'][cfg]), 'seed': seed, 'steps': st['steps'],
                 'git_head': 'abc123', 'final_config': cfg, 'final_stage': 'formal3'}
            (run / 'manifest.json').write_text(json.dumps(m))
            (run / 'finished.json').write_text(json.dumps({'steps': st['steps'], 'wall_s': 3600.0}))
            (run / 'episodes.json').write_text(json.dumps([{'steps': 10 * (i + 1), 'event': 'success', 'return_true': 40.0,
                                                            'exec_stats': {'corrections': 0}} for i in range(300)]))
            (run / 'tb' / 'events.out.tfevents.1').write_bytes(b'tb'); (run / 'final.zip').write_bytes(f'{cfg}{seed}'.encode())
            labels = [(f'{cfg}_s{seed}', 2.4)] + [(f'{cfg}_s{seed}_{sw}', {'gen_spin_low': 1.8, 'gen_spin_high': 3.0}.get(sw, 2.4))
                                                   for sw in st['eval_switches'] if cfg in reg['eval_switches'][sw]['applies_to']]
            for label, spin in labels:
                d = root / 'C' / label; d.mkdir(parents=True)
                for k, o in enumerate(ops):
                    ev = 'timeout' if k % (5 if cfg == 'ECC_V4F' else 3) == 0 else 'success'
                    kinds = ('correct', 'keep') if (cfg == 'ECC_V4F' and k % 4 == 1) else ('keep',)
                    (d / f'{label}_{o}.json').write_text(json.dumps(_result(ev, k, kinds=kinds, spin=spin + 0.001 * (k % 50))))
    for pol in st['fixed']:
        d = root / 'S' / pol; d.mkdir(parents=True)
        for k, o in enumerate(ops):
            (d / f'{pol}_{o}.json').write_text(json.dumps(_result('timeout' if k % 2 else 'success', k, kinds=())))


def test_formal3_readout_and_pack(tmp_path):
    root = tmp_path / 'R'; _fake_formal3(root)
    out = tmp_path / 'out'
    r = FR.write_all(root, out, 'formal3')
    assert not r['missing_or_error'] and r['slots']['ECC'] == 'ECC_V4F'
    assert {'ECC vs SAC_MPC', 'ECC vs ECC+rigid_entry', 'c_10_0 vs b_10', 'ECC+gen_spin_high vs SAC_MPC+gen_spin_high'} <= set(r['paired'])
    bins = {(c['method'], c['spin_lo']) for c in r['spin_curve']}
    assert ('ECC', 1.8) in bins and ('SAC_MPC', 3.0) in bins and ('ECC', 2.4) in bins
    assert (out / 'SPIN_CURVE.csv').is_file() and (out / 'EPISODES_LONG.csv').is_file()
    res = final.pack('formal3', root, tmp_path / 'pack')
    assert res['verdict'] in (None, 'complete') or res.get('delivered_files')
    cmds = (tmp_path / 'pack' / 'CASE_COMMANDS.txt').read_text()
    assert '--fine' in cmds and 'TRAIN_ECC_V4F_s50' in cmds


def test_round2_formal_readout_files_unchanged_by_round3(tmp_path):
    from tests.test_pack import _fake_formal
    root = tmp_path / 'R'; _fake_formal(root)
    FR.write_all(root, tmp_path / 'o', 'formal')
    assert not (tmp_path / 'o' / 'SPIN_CURVE.csv').exists() and not (tmp_path / 'o' / 'EPISODES_LONG.csv').exists()
