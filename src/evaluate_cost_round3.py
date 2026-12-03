"""Single-thread policy+grow and separately audited head skipping on fixed val IDs."""
import json
import os
from pathlib import Path
import time
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from make_cost_labels import load_records
from cost_setdispatch_policy import record_instance
from diagnose_rollouts import TorchRanker
from pms_cost_env import PMSCostEnv
from cp_commitment_veto import Commitment,root_plan,rollout_with_veto,residual_state,check_sat_plan


def evaluate(checkpoint,records,ids,out,threshold=.95):
    torch.set_num_threads(1)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    lookup={r['instance_id']:r for r in records};assert set(ids)<=set(lookup)
    selected=[lookup[k] for k in ids]
    ranker=TorchRanker(str(checkpoint),'cpu')
    modes=['none','policy+grow']+(['policy+grow_head'] if ranker.model.forced_head else [])
    rows=[];audit=[]
    for mode in modes:
        for i,rec in enumerate(selected):
            inst=record_instance(rec);env=PMSCostEnv(**inst);counters=defaultdict(int);skipped=[]
            started=time.perf_counter();ranker.prepare(i,inst)
            ranking=lambda e:ranker.rankings([i],[e])[0]
            commitment=None;witness=None
            if mode!='none':
                kept,alloc,starts,_,witness=root_plan(env,'policy',2.,counters,inst=inst,ranking_fn=ranking,decode='nondelay')
                commitment=Commitment(env,kept,alloc,starts)
            def skip(e,k,comm):
                score=float(ranker.forced_probabilities[i][k])
                if score<threshold:return False
                state=residual_state(e,set(comm.remaining(e))|{k})
                skipped.append((state,k,e.t,score,dict(comm.alloc)))
                return True
            rollout_with_veto(env,ranking,commitment,'nondelay',1.,40,counters,
                grow_on_outsource=mode!='none',grow_skip_fn=skip if mode=='policy+grow_head' else None)
            wall=time.perf_counter()-started
            env.verify_solution()
            if commitment:assert all(env.alloc[k]>0 for k in commitment.initial|commitment.grown)
            band=next(b for b in ('loose','mid','tight') if '_'+b+'_' in rec['instance_id'])
            rows.append(dict(instance_id=rec['instance_id'],pair_id=rec['pair_id'],band=band,mode=mode,
                cost=env.total_cost,opt=rec['expert_cost'],gap_pct=100*(env.total_cost-rec['expert_cost'])/max(rec['expert_cost'],1),
                out_pol_not_opt=sum(env.alloc[k]==0 and rec['alloc'][k]>0 for k in range(env.n)),
                out_opt_not_pol=sum(rec['alloc'][k]==0 and env.alloc[k]>0 for k in range(env.n)),
                wall_s=wall,witness_cost=witness,**counters))
            # Offline audit is outside deployment wall time; UNKNOWN is explicitly
            # unresolved, never counted as a correct skip.
            for state,k,t,score,hint in skipped:
                verdict,_,_,elapsed=check_sat_plan(state,10.,hint=hint,first_solution=True)
                audit.append(dict(instance_id=rec['instance_id'],job=k,t=t,score=score,verdict=verdict,seconds=elapsed))
            print(f'{mode}: {i+1}/{len(selected)}',flush=True)
    frame=pd.DataFrame(rows).fillna(0);frame.to_csv(out/'per_instance.csv',index=False)
    pd.DataFrame(audit,columns=['instance_id','job','t','score','verdict','seconds']).to_csv(out/'skipped_check_audit.csv',index=False)
    metrics=['gap_pct','wall_s','cp_calls','cp_s','grow_outsource','grow_budget_skipped','out_pol_not_opt','out_opt_not_pol']
    for key in metrics:
        if key not in frame:frame[key]=0
    frame.groupby(['mode','band'])[metrics].mean().to_csv(out/'by_band.csv')
    base=frame[frame['mode']=='none'].set_index('instance_id').cost
    comparisons={}
    for mode in modes:
        f=frame[frame['mode']==mode].set_index('instance_id');delta=f.cost-base
        comparisons[mode]=dict(instances=len(f),gap_pct=float(f.gap_pct.mean()),wall_s=float(f.wall_s.mean()),
            wins=int((delta<0).sum()),ties=int((delta==0).sum()),losses=int((delta>0).sum()))
    bad=sum(r['verdict']=='FEASIBLE' for r in audit);unknown=sum(r['verdict']=='UNKNOWN' for r in audit)
    summary=dict(comparisons=comparisons,head_threshold=threshold,skipped_checks=len(audit),wrong_skips=bad,
        unresolved_skips=unknown,wrong_per_100_lower=100*bad/max(1,len(audit)),
        wrong_per_100_upper=100*(bad+unknown)/max(1,len(audit)),threads=1,device='cpu',
        note='Head skipping is secondary. Main deployable result is policy+grow, with its 40-call budget disclosed.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--records',required=True)
    ap.add_argument('--ids',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    evaluate(args.checkpoint,load_records(args.records),json.loads(Path(args.ids).read_text()),args.out)
