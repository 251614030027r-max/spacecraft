"""Audit/re-extract the packaged plot data from the frozen evidence checkout.
Usage: python figures/src/extract_plot_data.py /path/to/evidence/R4_FINAL
Checks exact Git blob IDs, all episode counts/paired point estimates, seed ranges,
training behavior, and trajectory samples against the packaged display data.
The official bootstrap intervals are read from PAIRED.csv (not recomputed).
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats
from unpack_plot_data import ROOT, decode

METHODS=['ECC','SAC_MPC','TD3_MPC','geometry_mpc']
MARGINS=['collision_clearance_m','union_margin_m','fov_margin_deg','radial_envelope_margin_m_s','total_speed_margin_m_s','axial_envelope_margin_m_s']

def same(a,b,**kw):
    np.testing.assert_allclose(a,b,**kw)

def compare_packet(name, rows):
    p=json.loads((ROOT/(name+'.packet.json')).read_text())
    expected=np.array(decode(p),dtype=float)
    actual=np.array(rows,dtype=float)
    assert expected.shape==actual.shape,(name,expected.shape,actual.shape)
    for j,scale in enumerate(p['scales']):
        same(expected[:,j],actual[:,j],rtol=0,atol=.50001/scale,equal_nan=True)
    print(name, 'raw-to-display agreement')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('evidence',type=Path);args=parser.parse_args();base=args.evidence
    def read(name):return json.loads((base/name).read_text())
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,sha in manifest['git_blobs'].items():
        b=(base/name).read_bytes();assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==sha,name
    print('Git blob identity: PASS')
    f=pd.read_csv(base/'EPISODES_LONG.csv');assert len(f)==5760
    stats=json.loads((ROOT/'outcomes.json').read_text());pairs=json.loads((ROOT/'paired.json').read_text());archive=pd.read_csv(base/'PAIRED.csv')
    for m in METHODS:
        q=f[f.arm.eq(m)];s=stats[m];success=q[q.event.eq('success')]
        assert len(q)==s['n'] and q.event.value_counts().to_dict()==s['events']
        assert success.groupby('seed').size().tolist()==s['seed']
        same(q['return'].mean(),s['meanReturn'],atol=1e-7);same(success.time_s.median(),s['medTime'])
        compare_packet('capture_'+m,np.sort(success.time_s.to_numpy())[:,None])
        bx=boxplot_stats(success.delta_v.to_numpy())[0]
        for k,v in s['box'].items():same(np.sort(bx[k]) if k=='fliers' else bx[k],np.sort(v) if k=='fliers' else v,atol=1e-7)
    for key,r in pairs.items():
        a,b=key.split(' vs ');q=f[f.arm.eq(a)].copy();z=f[f.arm.eq(b)].copy()
        if b=='geometry_mpc':z=pd.concat([z.assign(seed=i) for i in q.seed.unique()])
        p=q.merge(z,on=['seed','opening'],suffixes=('_a','_b'),validate='1:1')
        sa,sb=p.event_a.eq('success'),p.event_b.eq('success');both=p[sa&sb]
        assert (len(p),len(both),int((sa&~sb).sum()),int((~sa&sb).sum()))==(r['n'],r['both'],r['a_only'],r['b_only'])
        for metric,source,value in [('capture','capture',sa.mean()-sb.mean()),('time','time_s',(both.time_s_a-both.time_s_b).mean()),('delta_v','delta_v',(both.delta_v_a-both.delta_v_b).mean())]:
            row=archive[(archive.comparison==key)&(archive.metric==source)].iloc[0];same(value,r[metric]['estimate']);same(json.loads(row.ci95),r[metric]['ci95']);same(row.estimate,r[metric]['estimate'])
    print('Paired counts/means and official confidence intervals: PASS')
    behavior=json.loads((ROOT/'behavior_summary.json').read_text());summary=pd.read_csv(base/'TRAINING_CURVES_SUMMARY.csv')
    cur=summary[summary.metric.eq('true_return')].pivot(index='decisions',columns='config',values=['mean','seed_min','seed_max']).dropna()
    compare_packet('training_return',[[t]+[row[(m,k)] for k in METHODS[:3] for m in ['mean','seed_min','seed_max']] for t,row in cur.iterrows()])
    runs=[read(f'runs/TRAIN_ECC_R4_s{i}/episodes.json') for i in (60,61,62)]
    for name,pred in [('early',lambda t:t<=200),('late',lambda t:t>7000)]:
        e=[r for run in runs for r in run if pred(r['decision_steps'])];x=behavior[name];assert len(e)==x['episodes']
        assert sum(r['event']=='success' for r in e)==x['captured']
        assert sum(r['decision_counts'].get('applicable',0) for r in e)==x['applicable_proposals']
        assert sum(r['decision_counts'].get('own_event',0) for r in e)==x['predicted_opportunities']
        assert sum(r['event']=='success' and r['decision_counts'].get('correct',0)+r['decision_counts'].get('launch',0)==0 for r in e)==x['unreplaced_captures']
    steps=pd.read_csv(ROOT/'training_behavior.csv').step.to_numpy();rows=[]
    for t in steps:
        own=[];inter=[]
        for run in runs:
            win=[e['decision_counts'] for e in run if e['decision_steps']<=t][-100:]
            n=sum(e.get('applicable',0) for e in win);assert n>0
            own.append(100*sum(e.get('own_event',0) for e in win)/n)
            inter.append(100*sum(e.get('correct',0)+e.get('launch',0) for e in win)/n)
        rows.append([t,np.mean(own),min(own),max(own),np.mean(inter),min(inter),max(inter)])
    compare_packet('training_behavior',rows)
    usage=pd.read_csv(base/'COORDINATION_USAGE.csv').query('arm == "ECC"');assert usage.decisions.sum()==behavior['test']['eligible_decisions']
    for k in ['keep','none','correct','launch']:assert round((usage.decisions*usage[k+'_share']).sum())==behavior['test'][k]
    def count(q):return {'n':len(q),'capture':int(q.event.eq('success').sum()),'unsafe':int(q.event.eq('unsafe').sum()),'seed':[[int(z.event.eq('success').sum()),len(z)] for _,z in q.groupby('seed')]}
    cond=json.loads((ROOT/'conditions.json').read_text())
    for k in ['ECC','SAC_MPC']:
        q=f[f.arm.eq(k)];assert [count(q[(q.deadline_s>=a)&(q.deadline_s<b)]) for a,b in zip([140,155,170,185],[155,170,185,200])]==cond[k]['deadline']
        q=f[f.arm.isin([k+'+gen_spin_low',k,k+'+gen_spin_high'])];bins=[1.5,1.8,2.1,2.4,2.7,3,3.3];assert [count(q[(q.spin_deg_s>=a)&(q.spin_deg_s<b)]) for a,b in zip(bins,bins[1:])]==cond[k]['spin']
        assert [count(f[f.arm.eq(a)]) for a in [k,k+'+gen_nutation']]==cond[k]['nutation']
    cases=json.loads((ROOT/'cases.json').read_text());files={'A':'traj_ECC_fine_303000','B':'traj_ECC_fine_303006','B_SAC':'traj_SAC_MPC_fine_303006','C':'traj_ECC_candidate_fine_303035'}
    for k,filename in files.items():
        tr=read('traj/'+filename+'.json');assert tr['event']==cases[k]['event'];same(tr['time_s'],cases[k]['time']);same(tr['delta_v'],cases[k]['delta_v'])
        rows=[]
        for r in tr['rows']:
            q=np.asarray(r['rot']).T@np.asarray(r['q']);rows.append([r['t'],*q,np.linalg.norm(q-np.array([-3.,0,0])),r['port_los_deg'],r['lat_err_deg'],r['phase_deg']])
        compare_packet('case_'+k,rows)
        if k=='A':
            groups={}
            for r in tr['trace']:groups.setdefault(int(np.ceil(r['t']-1e-8)),[]).append(r)
            rows=[]
            for t,rr in sorted(groups.items()):
                z=rr[-1]['terminal'];m=[min((r['margins'][v] for r in rr if r['margins'][v] is not None),default=np.nan) for v in MARGINS]
                rows.append([t,z['position_error_m'],z['speed_m_s'],np.rad2deg(z['attitude_error_rad']),z['angular_velocity_error_rad_s'],*m,max(max(abs(x) for x in r['force_n'])/2 for r in rr),max(max(abs(x) for x in r['torque_nm'])/.6 for r in rr)])
            for i in range(3):compare_packet(f'task_A_trace_{i}',rows[i*40:(i+1)*40])
    c=read('CANDIDATE_CASE.json')['decision'];assert c['coord']['a_exec']==cases['C']['decision']['a_exec'] and c['true_mode_event_t']==cases['C']['decision']['actual']
    print('Raw evidence audit: PASS')
if __name__=='__main__':main()
