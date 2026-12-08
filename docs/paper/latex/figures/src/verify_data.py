"""Verify the self-contained plotting dataset; optional full audit via extract_plot_data.py."""
import hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from unpack_plot_data import ROOT, decode

def load(name):return json.loads((ROOT/(name+'.json')).read_text())
for f in sorted(ROOT.glob('*.packet.json')):
    p=json.loads(f.read_text());a=np.asarray(decode(p),dtype=float)
    b=pd.read_csv(f.with_name(f.name.replace('.packet.json','.csv')))
    assert b.columns.tolist()==p['columns']
    np.testing.assert_allclose(a,b.to_numpy(),rtol=0,atol=1e-10,equal_nan=True)
    print(f.stem,':',len(a),'samples; packet and CSV agree')
if (ROOT/'SHA256SUMS').exists():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,n=line.split('  ',1);assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==sha,n
out=load('outcomes');cases=load('cases');beh=load('behavior_summary');pairs=load('paired');cond=load('conditions')
for arm,n,c,u in [('ECC',576,501,4),('SAC_MPC',576,398,0),('TD3_MPC',576,422,2),('geometry_mpc',192,90,0)]:
    x=out[arm];assert x['n']==n and x['events']['success']==c and x['events'].get('unsafe',0)==u
    assert sum(x['events'].values())==n and sum(x['seed'])==c
    t=pd.read_csv(ROOT/f'capture_{arm}.csv').time_s;assert len(t)==c and t.is_monotonic_increasing and t.max()<=200
    assert np.isclose(np.median(t),x['medTime'])
for name,x in pairs.items():
    assert x['both']+x['a_only']+x['b_only']<=x['n']
    assert np.isclose(x['capture']['estimate'],(x['a_only']-x['b_only'])/x['n'])
    assert all(v['ci95'][0]<=v['estimate']<=v['ci95'][1] for v in [x['capture'],x['time'],x['delta_v']])
assert sum(beh['test'][k] for k in ['keep','none','correct','launch'])==beh['test']['eligible_decisions']==1786
assert beh['early']['predicted_opportunities']==148 and beh['late']['predicted_opportunities']==1581
for m in ('ECC','SAC_MPC'):
    for key,ns in [('deadline',[132,165,138,141]),('spin',[306,270,306,270,306,270]),('nutation',[576,576])]:
        assert [r['n'] for r in cond[m][key]]==ns
        for r in cond[m][key]:
            assert sum(x[0] for x in r['seed'])==r['capture'] and sum(x[1] for x in r['seed'])==r['n']
for k in ('A','B','B_SAC','C'):
    a=pd.read_csv(ROOT/f'case_{k}.csv');assert a.t.is_monotonic_increasing and a.t.iloc[0]==0 and a.t.iloc[-1]==cases[k]['time']
    assert np.max(abs(np.linalg.norm(a[['x','y','z']].to_numpy()-[-3,0,0],axis=1)-a.ep))<.0015
    assert all(a.t.iloc[0]<=r[1]<r[2]<=a.t.iloc[-1] for r in cases[k]['modes'])
assert cases['A']['decisions'][1]['actual']==28 and cases['A']['decisions'][1]['t']+cases['A']['decisions'][1]['pred']==28
assert cases['B']['decisions'][0]['kind']=='launch' and cases['B']['decisions'][0]['candidate_events']==0
c=cases['C']['decision'];assert c['kind']=='correct' and c['a_exec']==[0,1] and c['actual']==c['t']+c['alt_t']==84
assert min((r for r in c['candidates'] if r[2] is not None),key=lambda r:np.linalg.norm(np.array(r[:2])-c['a']))[:2]==c['a_exec']
a=pd.concat([pd.read_csv(ROOT/f'task_A_trace_{i}.csv') for i in range(3)],ignore_index=True)
assert np.array_equal(a.t,np.arange(1,110))
for k,v in cases['A']['min_margins'].items():
    assert a[k].min()>=0;assert np.isclose(a[k].min(),v,rtol=0,atol=.0051 if 'deg' in k else .000051)
assert a[['force_util','torque_util']].max().max()<=1.0001
assert all(a.iloc[-1][k]<=lim for k,lim in [('ep',.25),('ev',.05),('eatt_deg',10),('ew',.02)])
for file in ['00_abstract.tex','06_conclusion.tex']:
    s=(ROOT.parents[2]/'sections'/file).read_text();assert r'87.0\%' in s and r'69.1\%' in s and '$7.5$' in s
print('Packaged plot data, point estimates, events and manuscript anchors: PASS')
