"""Decode checked, fixed-resolution plot packets extracted from frozen Git evidence.
The packets contain only numeric display data, never synthetic trajectories.
"""
import base64, csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'data'/'final'

def decode(p):
    raw=base64.b64decode(p['data'], validate=True)
    h=2166136261
    for b in raw: h=((h^b)*16777619)&0xffffffff
    assert f'{h:08x}'==p['hash'], (f'{h:08x}',p['hash'])
    pos=0; rows=[[] for _ in range(p['n'])]
    for scale in p['scales']:
        prev=0
        for row in rows:
            z=0; shift=0
            while True:
                b=raw[pos]; pos+=1; z|=(b&127)<<shift; shift+=7
                if b<128: break
            if z==0: row.append(None); continue
            q=z-1; prev+=q//2 if q%2==0 else -(q//2)-1
            row.append(prev/scale)
    assert pos==len(raw), (pos,len(raw))
    return rows

def main():
    for f in sorted(ROOT.glob('*.packet.json')):
        d=json.loads(f.read_text()); data=decode(d)
        target=f.with_name(f.name.replace('.packet.json','.csv'))
        with target.open('w',newline='') as out:
            w=csv.writer(out);w.writerow(d['columns']);w.writerows(data)
        print(target.name,len(data),d['hash'])
if __name__=='__main__':main()
