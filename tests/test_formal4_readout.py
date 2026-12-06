"""Exercise the R4 pack on synthetic outcomes and native TB events, using development-only IDs."""
import csv
import json
from experiments import final
from tests.test_pack import _result
from train.t2_mve_sac import TrainingLog


def test_formal4_pack_with_shared_openings(tmp_path, monkeypatch):
    registry = final.registry()
    stage = registry['protocol']['stages']['formal4']
    stage.update(seeds=[7, 8], eval_openings='294300-294301', steps=4, eval_switches=[])
    registry['protocol']['stages']['validate4'].update(seeds=[7, 8], eval_openings='294302-294303', checkpoint_steps=[0,4])
    monkeypatch.setattr(final, 'registry', lambda: registry)
    root = tmp_path/'synthetic'
    out = tmp_path/'packet'
    def write(directory, name, value):
        directory.mkdir(parents=True, exist_ok=True)
        (directory/name).write_text(json.dumps(value), encoding='utf-8')
    for slot, configs in final.stage_slots(stage).items():
        cfg, = configs
        for seed in stage['seeds']:
            label = f'{cfg}_s{seed}'
            run = root/'B'/f'TRAIN_{label}'
            recipe = registry['trained'][cfg]
            write(run,'manifest.json',dict(algo=recipe['algo'], **final.env_kwargs(recipe), seed=seed,
                  steps=4, git_head='fixture', final_config=cfg, final_stage='formal4'))
            write(run,'finished.json',dict(steps=4, wall_s=0.0, decisions=4, actions_issued=4))
            (run/'final.zip').write_bytes(b'fixture')
            episodes = []
            log = TrainingLog(run/'tb')
            for i in (1,2):
                case = dict(event='success',steps=2*i,decision_steps=2*i,return_true=float(i),return_shaped=-9.0,
                            decision_counts={'applicable':2,'correct':1} if slot=='ECC' else {})
                episodes.append(case)
                log.episode(2*i,case)
                ev = 'timeout' if i==2 and slot=='SAC_MPC' else 'success'
                res = _result(ev,i,corrections=int(i==2 and slot=='ECC'),
                              kinds=('correct',) if i==2 and slot=='ECC' else ('keep',))
                res['decisions'][0]['true_mode_event_t'] = 2.0
                write(root/'C'/label,f'{label}_{294299+i}.json',res)
            for step in (0,4):
                ck = run/'checkpoints'/f'step_{step}.zip'
                ck.parent.mkdir(exist_ok=True)
                ck.write_bytes(b'fixture')
                label_v = f'{label}_step{step}'
                for opening in (294302,294303):
                    row = dict(_result('success',0), opening=opening)
                    row['decisions'][0]['proposal_opportunity'] = 1
                    write(root/'V'/label_v,f'{label_v}_{opening}.json',row)
            log.close()
            write(run,'episodes.json',episodes)
    for policy in stage['fixed']:
        for opening in (294300,294301):
            write(root/'S'/policy,f'{policy}_{opening}.json',_result('success',0,kinds=()))
    final.pack('formal4',root,out)
    readout = json.loads((out/'READOUT.json').read_text())
    assert readout['paired']['ECC vs geometry_mpc']['capture']['unique_openings'] == 2
    assert readout['cases']['case_A_typical'] == 294300
    assert readout['cases']['case_B_correction'] == 294301
    assert json.loads((out/'CANDIDATE_CASE.json').read_text())['opening'] == 294301
    assert (out/'CHECKPOINT_VALIDATION.csv').is_file()
    with (out/'TRAINING_CURVES_SUMMARY.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row['config'] for row in rows if row['metric']=='intervention_rate'} == {'ECC'}
    assert all(2 <= int(row['decisions']) <= 4 and int(row['n_seeds'])==2 for row in rows)
