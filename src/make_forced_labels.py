"""Torch-free CP supervision of forced outsourcing on expert trajectory states."""
import argparse
import hashlib
import json
import pickle
import random
import time
from pathlib import Path
import numpy as np
from CP_critic import ResidualState,check_sat


def load_pickle_records(path):
    data=pickle.loads(Path(path).read_bytes())
    assert isinstance(data,dict) and 'records' in data and 'header' in data
    records=data['records']
    assert records and len({r['instance_id'] for r in records})==len(records)
    assert {r['split'] for r in records}=={data['header']['split']}
    assert {r['canonical'] for r in records}=={'semi_active'}
    assert not any('evaluation' in r['split'] for r in records)
    return records,data['header']


def collect_forced(records,states_per_instance=8,seed=42,cp_time=.2):
    table={};counts=dict(states=0,plan_unforced=0,cp_checks=0,FEASIBLE=0,INFEASIBLE=0,UNKNOWN=0)
    t0=time.perf_counter()
    for ri,rec in enumerate(records):
        # Stable per-record sampling makes shard boundaries irrelevant.
        rng=random.Random(int(hashlib.sha256((str(seed)+rec['instance_id']).encode()).hexdigest()[:16],16))
        picks=sorted(rng.sample(range(len(rec['states'])),min(states_per_instance,len(rec['states']))))
        for si in picks:
            state=rec['states'][si];U=set(state['unsched'])
            kept={k for k in U if rec['alloc'][k]>0}
            mask=np.zeros(rec['n'],dtype=bool);y=np.zeros(rec['n'],dtype=np.float32)
            for k in sorted(U):
                if k in kept:
                    mask[k]=True;counts['plan_unforced']+=1
                else:
                    residual=ResidualState.from_instance(rec['r'],rec['d'],rec['tau'],rec['cost'],rec['e'],q=state['q'],remaining=sorted(kept|{k}))
                    verdict,_=check_sat(residual,time_limit=cp_time,redundant_cumulative=True,workers=1)
                    counts['cp_checks']+=1;counts[verdict]+=1
                    if verdict!='UNKNOWN':mask[k]=True;y[k]=float(verdict=='INFEASIBLE')
            assert set(np.flatnonzero(mask))<=U
            table[(rec['instance_id'],si)]=dict(mask=mask,y=y,source='expert')
            counts['states']+=1
        if (ri+1)%10==0:print(f"Forced labels: {ri+1}/{len(records)} records, {counts['cp_checks']} checks",flush=True)
    return table,dict(counts,records=len(records),seconds=time.perf_counter()-t0,
                      unknown_share=counts['UNKNOWN']/max(1,counts['cp_checks']))


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--shard',default='0/1');ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--states-per-instance',type=int,default=8);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--cp-time',type=float,default=.2)
    args=ap.parse_args(argv)
    records,header=load_pickle_records(args.records)
    shard,total=map(int,args.shard.split('/'));assert 0<=shard<total
    if args.limit:records=records[:args.limit]
    records=records[shard::total]
    assert records
    table,stats=collect_forced(records,args.states_per_instance,args.seed,args.cp_time)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(labels=table,manifest=dict(stats,header=header,shard=args.shard,
        records_sha256=hashlib.sha256(Path(args.records).read_bytes()).hexdigest(),
        instance_ids=[r['instance_id'] for r in records],cp_time=args.cp_time,seed=args.seed))
    with out.open('wb') as f:pickle.dump(payload,f,protocol=pickle.HIGHEST_PROTOCOL)
    out.with_suffix('.json').write_text(json.dumps(payload['manifest'],indent=2),encoding='utf-8')
    print(json.dumps(payload['manifest'],indent=2))


if __name__=='__main__':main()
