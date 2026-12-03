"""Round 3 end-to-end and real-training-state gates; run under Slurm on Della."""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch


def synthetic(directory,device,no_forced_head=False):
    import cost_features as cf
    import cost_setdispatch_policy as pol
    import train_cost_setdispatch as tr
    assert cf.FEATURE_VERSION=='v3slack'
    torch.set_num_threads(1)
    records=pol.synthetic_records(n_inst=10,shapes=((6,2),(8,3)),seed=21,split='synthetic_train',canonical='semi_active')
    val=pol.synthetic_records(n_inst=4,shapes=((6,2),),seed=22,split='synthetic_val',canonical='semi_active')
    def labels(recs):
        table={}
        for rec in recs:
            for si,st in enumerate(rec['states']):
                mask=np.zeros(rec['n'],bool);mask[list(st['unsched'])]=True
                # Synthetic auxiliary labels exercise plumbing; no research metric.
                table[(rec['instance_id'],si)]={'mask':mask,'y':np.arange(rec['n'])%2}
        return table
    dagger=copy.deepcopy(records[:2])
    for rec in dagger:
        rec.update(source='dagger',record_id=rec['instance_id']+'#dagger0')
        rec['states']=rec['states'][:5]
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'round3_synthetic.pth'
    result=tr.train(records,val,epochs=3,batch_size=32,lr=.001,lam_rank=.2,save_path=str(path),
        hidden=32,heads=4,num_workers=0,device=device,log_every=1,select_by='rollout_cost',
        forced_labels_train=None if no_forced_head else labels(records),
        forced_labels_val=None if no_forced_head else labels(val),
        forced_weight=0. if no_forced_head else .5,semantic_weight=0. if no_forced_head else .2,
        dagger_records=dagger)
    model,checkpoint=pol.load_checkpoint(path,device)
    # Baseline-compatible checkpoints omit the optional flag when it is false.
    assert checkpoint['config'].get('forced_head',False)==(not no_forced_head)
    assert model.forced_head==(not no_forced_head)
    assert checkpoint['feature_dims']['version']=='v3slack'
    assert checkpoint['meta']['dagger_states']==10
    assert all(np.isfinite(r['train_loss']) for r in result['history'])
    if not no_forced_head:assert all(np.isfinite(r['val_forced_auc']) for r in result['history'])
    assert result['history'][-1]['train_loss']<result['history'][0]['train_loss']
    ds=pol.TrajectoryDataset(val)
    batch=pol.raw_collate([ds[i] for i in range(min(10,len(ds)))])
    batch=cf.materialize_raw_features(tr._to_device(batch,torch.device(device)))
    with torch.no_grad():
        logits,forced=model(batch,return_forced=True)
        assert torch.isfinite(logits).all()
        if not no_forced_head:assert torch.isfinite(forced).all()
        else:assert forced is None
    outcomes=pol.rollout(model,[pol.record_instance(r) for r in val],torch.device(device))
    assert len(outcomes)==len(val)
    stats=dict(device=device,features=cf.FEATURE_VERSION,synthetic_dagger_states=10,epochs=3,
               finite=True,reloaded=True,completed_rollouts=len(outcomes),forced_head=not no_forced_head)
    (directory/'synthetic_preflight.json').write_text(json.dumps(stats,indent=2))
    print('ROUND3 SYNTHETIC PREFLIGHT PASSED',flush=True)


def expert_energy(records_path,directory):
    from make_cost_labels import load_records
    from cost_slack_features import slack_numpy
    records=load_records(records_path)[:50];rows=[]
    assert len(records)==50
    for rec in records:
        t=time.perf_counter();minimum=0.
        for st in rec['states']:
            U=np.zeros(rec['n'],bool)
            U[[k for k in st['unsched'] if rec['alloc'][k]>0]]=True
            job,mach,state=slack_numpy(rec['r'],rec['d'],rec['tau'],st['q'],U,rec['scales']['time_scale'])
            assert state[8]>=-1e-6 and state[10]>=-1e-6
            assert mach.min()>=-1e-6
            minimum=min(minimum,float(state[8]))
        rows.append(dict(instance_id=rec['instance_id'],states=len(rec['states']),minimum=minimum,seconds=time.perf_counter()-t))
    Path(directory).mkdir(parents=True,exist_ok=True)
    (Path(directory)/'expert_energy.json').write_text(json.dumps(rows,indent=2))
    print(f'EXPERT ENERGY PASSED: {len(rows)} instances, {sum(r["states"] for r in rows)} states',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--device',default='cpu')
    ap.add_argument('--no-forced-head',action='store_true')
    ap.add_argument('--expert-records');args=ap.parse_args()
    if args.expert_records:expert_energy(args.expert_records,args.out)
    else:synthetic(args.out,args.device,args.no_forced_head)
