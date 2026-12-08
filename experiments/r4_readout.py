"""R4-only native learning curves and paired-opening uncertainty for repeated fixed baselines."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.final import Roots, stage_of


def training_curves(root, slots):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    seeds = stage_of('formal4')['seeds']
    curves, raw = defaultdict(dict), []
    for slot, cfg in slots.items():
        for seed in seeds:
            run = Roots(root).find('B', f'TRAIN_{cfg}_s{seed}')
            acc = EventAccumulator(str(run/'tb'), size_guidance={'scalars': 0}).Reload()
            episodes = json.loads((run/'episodes.json').read_bytes())
            recorded = acc.Scalars('episode/return_true')
            step = [ep['decision_steps'] for ep in episodes]
            if (not step or [e.step for e in recorded] != step or
                    not np.array_equal([e.value for e in recorded], np.float32([ep['return_true'] for ep in episodes]))):
                raise ValueError(f'native episode/return_true disagrees with episodes.json: {run}')
            tags = {'true_return': 'rolling/true_return_100','capture_rate': 'rolling/capture_rate_100'}
            if slot == 'ECC':
                tags['intervention_rate'] = 'rolling/intervention_rate_100'
            for metric, tag in tags.items():
                events = acc.Scalars(tag)
                x = np.array([e.step for e in events], dtype=int)
                y = np.array([e.value for e in events], dtype=float)
                if not len(x) or np.any(np.diff(x) <= 0):
                    raise ValueError(f'invalid native TB series {run} {tag}')
                curves[metric][slot, seed] = x, y
                raw.extend(dict(config=slot, seed=seed, decisions=int(i), metric=metric, value=float(v))
                           for i,v in zip(x,y))
    summary = []
    for metric, series in curves.items():
        start = max(x[0] for x, _ in series.values())
        end = min(x[-1] for x, _ in series.values())
        if end < start:
            raise ValueError(f'no common support for {metric}')
        axis = sorted({start, end, *range(((start+49)//50)*50, end+1, 50)})
        for slot in sorted({key[0] for key in series}):
            by_seed = [series[slot,s] for s in seeds]
            for t in axis:
                values = [float(y[np.searchsorted(x,t,side='right')-1]) for x,y in by_seed]
                summary.append(dict(config=slot, metric=metric, decisions=int(t), mean=mean(values),
                                    seed_min=min(values), seed_max=max(values), n_seeds=len(values)))
    return raw, summary


def shared_opening_ci(rows, trained, fixed, metric):
    """Resample the original opening once for all training seeds that use its fixed outcome."""
    keys = sorted(k for k in rows if k[0] == fixed and k[1] == 'fixed')
    seeds = sorted({k[1] for k in rows if k[0] == trained})
    sums, sizes = [], []
    for _, _, opening in keys:
        b = rows[fixed,'fixed',opening]
        values = []
        for seed in seeds:
            a = rows[trained,seed,opening]
            if metric == 'capture':
                values.append(int(a['event']=='success') - int(b['event']=='success'))
            elif metric == 'return' or a['event'] == b['event'] == 'success':
                values.append(a[metric] - b[metric])
        sums.append(sum(values))
        sizes.append(len(values))
    if not sum(sizes):
        return None
    idx = np.random.default_rng(20261121).integers(len(keys),size=(10000,len(keys)))
    den = np.asarray(sizes)[idx].sum(axis=1)
    samples = np.asarray(sums)[idx].sum(axis=1)[den>0]/den[den>0]
    return dict(ci95=np.quantile(samples,[0.025,0.975]).tolist(), unique_openings=len(keys),
                resampling_unit='shared opening across all training seeds')


def candidate_case(root, slot, seeds, openings):
    for seed in seeds:
        label = f'{slot}_s{seed}'
        for opening in openings:
            path = Roots(root).find('C',label,f'{label}_{opening}.json')
            row = json.loads(path.read_bytes())
            for i,d in enumerate(row.get('decisions', [])):
                coord = d.get('coord') or {}
                if coord.get('kind') == 'correct' and d.get('true_mode_event_t') is not None:
                    return dict(seed=seed, opening=opening, decision_index=i, outcome=row['event'],
                                source=Roots(root).rel(path), decision=d)
    return None
