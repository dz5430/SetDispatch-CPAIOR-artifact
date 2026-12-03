"""Training-only DAgger collection at policy+grow states using proven residual MIPs."""
import argparse,copy,csv,hashlib,json,random,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from cost_setdispatch_policy import record_instance
from make_cost_labels import load_records,save_records
from pms_cost_env import PMSCostEnv,PlanDriver,OUTSOURCE,DISPATCH
from Solver_discrete_time_pms_cost import get_solver,solve_residual
from diagnose_rollouts import TorchRanker
from cp_commitment_veto import Commitment,root_plan,rollout_with_veto


def collect(records,checkpoint,seed=42,mip_time=60,threads=1,cp_time=1.,max_calls=40,device='cpu',progress=None):
    assert records and all(r['split']=='train_pooled' and r['canonical']=='semi_active' for r in records)
    torch.set_num_threads(1)
    ranker=TorchRanker(str(checkpoint),device=device)
    checkpoint_sha=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    solver=get_solver(name='gurobi_direct',time_limit=mip_time,threads=threads,verbose=False)
    dagger=[];rows=[];started=time.perf_counter();grow_verdicts=[]
    for ri,rec in enumerate(records):
        inst=record_instance(rec);env=PMSCostEnv(**inst);ranker.prepare(ri,inst)
        ranking=lambda e:ranker.rankings([ri],[e])[0]
        counters=defaultdict(int)
        kept,alloc,starts,_,_=root_plan(env,'policy',2.,counters,inst=inst,ranking_fn=ranking,decode='nondelay')
        commitment=Commitment(env,kept,alloc,starts)
        trajectory=[];pending=[]
        def observe_check(e,k,verdict):
            pending.append((k,verdict))
            grow_verdicts.append(dict(instance_id=rec['instance_id'],step=len(trajectory),job=k,verdict=verdict))
        def observe_state(e,action):
            trajectory.append(dict(snapshot=e.snapshot(),action=action,grow_labels=list(pending)))
            pending.clear()
        rollout_with_veto(env,ranking,commitment,'nondelay',cp_time,max_calls,counters,
            grow_on_outsource=True,state_observer=observe_state,check_observer=observe_check)
        env.verify_solution()
        assert all(env.alloc[k]>0 for k in commitment.initial|commitment.grown)
        rng=random.Random(int(hashlib.sha256((str(seed)+rec['instance_id']).encode()).hexdigest()[:16],16))
        outs=[i for i,s in enumerate(trajectory) if s['action'][0]==OUTSOURCE]
        dispatch=[i for i,s in enumerate(trajectory) if s['action'][0]==DISPATCH]
        sampled=sorted(rng.sample(outs,min(6,len(outs)))+rng.sample(dispatch,min(2,len(dispatch))))
        collected=[]
        for ti in sampled:
            state=trajectory[ti];env.restore(state['snapshot']);prefix_cost=env.total_cost
            t=time.perf_counter();result=solve_residual(env,mip_time,threads,solver)
            wall=time.perf_counter()-t
            row=dict(instance_id=rec['instance_id'],rollout_step=ti,t=env.t,n_remaining=len(env.unscheduled),
                mip_seconds=wall,mip_proven=result['proven_optimal'],policy_action=json.dumps(state['action']),
                policy_kind=state['action'][0],dropped=not result['proven_optimal'])
            if not result['proven_optimal']:
                rows.append(row);continue
            driver=PlanDriver(env,result['alloc_map'],result['starts_map'],canonical='semi_active',outsource_timing='latest')
            assert driver.valid,'Residual optimum cannot be replayed'
            positives=driver.positives(env)
            row.update(policy_action_in_P=tuple(state['action']) in positives,expert_positives=json.dumps(positives),
                dispatch_of_outsourced_job=state['action'][0]==OUTSOURCE and any(a[0]==DISPATCH and a[1]==state['action'][1] for a in positives))
            rows.append(row)
            depth=0
            while not env.is_done():
                action=driver.next_action(env);positives=driver.positives(env)
                assert action is not None and action in positives and all(env.is_legal(a) for a in positives)
                if depth<5:
                    st=dict(q=tuple(env.q),unsched=tuple(sorted(env.unscheduled)),action=tuple(action),positives=tuple(positives),
                        dagger_depth=depth,rollout_step=ti,residual_optimum=result['total_cost'],source='dagger')
                    if depth==0 and state['grow_labels']:
                        mask=np.zeros(env.n,bool);y=np.zeros(env.n,np.float32)
                        for k,verdict in state['grow_labels']:
                            if verdict in ['FEASIBLE','INFEASIBLE'] and k in env.unscheduled:
                                mask[k]=True;y[k]=float(verdict=='INFEASIBLE')
                        st['forced_label']=dict(mask=mask,y=y,source='grow')
                    collected.append(st)
                env.step(action);depth+=1
                assert depth<10000
            env.verify_solution()
            assert env.total_cost-prefix_cost==result['total_cost']
            assert all(env.alloc[k]==a for k,a in result['alloc_map'].items())
            assert {k for k in result['remaining'] if env.alloc[k]==0}=={k for k,a in result['alloc_map'].items() if a==0}
        if collected:
            result_record=copy.deepcopy(rec)
            result_record.update(states=collected,source='dagger',dagger_iter=0,checkpoint_sha256=checkpoint_sha,
                record_id=rec['instance_id']+'#dagger0',canonical='semi_active',split='train_pooled')
            dagger.append(result_record)
        print(f"DAgger {ri+1}/{len(records)}: {len(rows)} residual solves, {sum(len(r['states']) for r in dagger)} labels",flush=True)
        if progress is not None:progress(dagger,rows,grow_verdicts)
    solved=[r for r in rows if not r['dropped']];outs=[r for r in solved if r['policy_kind']==OUTSOURCE]
    times=np.array([r['mip_seconds'] for r in rows])
    stats=dict(input_records=len(records),labelled_records=len(dagger),states=sum(len(r['states']) for r in dagger),
        residual_solves=len(rows),dropped=sum(r['dropped'] for r in rows),seconds=time.perf_counter()-started,
        mip_seconds_median=float(np.median(times)) if len(times) else None,mip_seconds_p90=float(np.quantile(times,.9)) if len(times) else None,
        mip_seconds_max=float(times.max()) if len(times) else None,
        policy_action_in_P=float(np.mean([r['policy_action_in_P'] for r in solved])) if solved else None,
        outsource_action_in_P=float(np.mean([r['policy_action_in_P'] for r in outs])) if outs else None,
        outsource_states=len(outs),dispatch_of_outsourced_job=sum(r['dispatch_of_outsourced_job'] for r in outs),
        checkpoint_sha256=checkpoint_sha,mip_time=mip_time,seed=seed,threads=threads,source='dagger',dagger_iter=0)
    return dagger,rows,grow_verdicts,stats


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--shard',default='0/1');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--mip-time',type=float,default=60);ap.add_argument('--threads',type=int,default=1);ap.add_argument('--device',default='cpu')
    args=ap.parse_args(argv);records=load_records(args.records)
    assert all(r['split']=='train_pooled' for r in records),'DAgger only accepts training records'
    if args.limit:records=records[:args.limit]
    shard,total=map(int,args.shard.split('/'));assert 0<=shard<total
    records=records[shard::total];out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    def write_progress(dagger,rows,grows):
        if dagger:save_records(dagger,out)
        for suffix,items in [('.states.csv',rows),('.grow.csv',grows)]:
            if items:
                keys=sorted(set().union(*(r.keys() for r in items)))
                with out.with_suffix(suffix).open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(items)
    dagger,rows,grows,stats=collect(records,args.checkpoint,args.seed,args.mip_time,args.threads,device=args.device,progress=write_progress)
    stats.update(records_sha256=hashlib.sha256(Path(args.records).read_bytes()).hexdigest(),shard=args.shard,
        instance_ids=[r['instance_id'] for r in records])
    assert dagger,'No proven DAgger records collected'
    write_progress(dagger,rows,grows)
    out.with_suffix('.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':main()
