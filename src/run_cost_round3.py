"""Full-data Round 3 CPU preparation/collection and five 200-epoch GPU arms.

Invoked by the existing Della launcher, selected through COST_R3_PHASE.
Every stage writes a completion manifest; later stages verify it before work.
"""
import json
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(os.environ.get('COST_R3_ROOT','outputs/cost_round3_wg_20260921/full200')).resolve()
CODE=Path(__file__).resolve().parent
TRAIN_SHARDS=240
VAL_SHARDS=60


def skip_forced():
    return os.environ.get('COST_R3_SKIP_FORCED','0')=='1'


def active_arms():
    arms=json.loads((CODE/'round3_arms.json').read_text())
    if skip_forced():
        arms=[a for a in arms if not a['forced_weight'] and not a['semantic_weight']]
        assert [a['arm'] for a in arms]==['B1_ref','WG1_slack','WG3_dagger']
    return arms


def cache_names():
    arms=[a for a in active_arms() if a['features']=='v3slack']
    return (['train','val']+(['dagger'] if any(a['dagger'] for a in arms) else [])) if arms else []


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def prepare():
    import pandas as pd
    from round3_data import full_partition,verify_dataset
    from cost_slack_cache import digest
    from prepare_cost_training_labels import prepare as prepare_labels
    from make_cost_labels import load_records,save_records
    dataset=Path(os.environ['COST_R3_DATASET'])
    original=Path(os.environ['COST_R3_ORIGINAL_INDEX'])
    pilot=Path(os.environ['COST_PILOT_SPLIT'])
    ROOT.mkdir(parents=True,exist_ok=True)
    assert not (ROOT/'prepared.json').exists(),'preparation already complete'
    verified=verify_dataset(dataset)
    partition,instances=full_partition(original,dataset/'instance_index.csv',dataset/'replacement_map.csv',pilot)
    partition.to_csv(ROOT/'full_split.csv',index=False)
    instances.to_csv(ROOT/'instance_split.csv',index=False)
    report=prepare_labels(str(dataset/'labels'),str(ROOT/'data'),groupings=('pooled',),
        index_csv=str(dataset/'instance_index.csv'),n_pairs=None,split_assignment_csv=str(ROOT/'full_split.csv'),
        canonical='semi_active',epochs=200,hidden=128,batch_size=256,lr=1e-4,
        select_by='rollout_cost',rollout_limit=300,outsource_timing='latest',verify=True)
    stats=report['groupings']['pooled']['pooled']
    assert stats['train']['n_records']==24000 and stats['val']['n_records']==6000
    assert stats['train']['n_unproven']==stats['val']['n_unproven']==0
    # Freeze the exact original 300 selection IDs, rather than resampling a
    # larger validation pool. They must still be present and exclusively val.
    selection=Path(os.environ['COST_R3_SELECTION_IDS'])
    ids=json.loads(selection.read_text())
    assert len(ids)==len(set(ids))==300
    assert set(ids)<=set(instances.loc[instances.split=='val','instance_id'])
    shutil.copyfile(selection,ROOT/'selection_instance_ids.json')
    shards=ROOT/'shards';shards.mkdir(exist_ok=True)
    data_hashes={}
    for split,count in [('train',TRAIN_SHARDS),('val',VAL_SHARDS)]:
        path=ROOT/'data'/f'pooled_{split}.pkl'
        records=load_records(path);data_hashes[split]=digest(path)
        for i in range(count):
            group=records[i::count]
            assert len(group)<=100 and group
            save_records(group,shards/f'{split}_{i:03}.pkl')
        del records
    write_json(ROOT/'data'/'label_stats.json',dict(canonical='semi_active',train=stats['train'],val=stats['val']))
    write_json(ROOT/'prepared.json',dict(dataset=str(dataset),verified=verified,data_sha256=data_hashes,
        split_sha256=digest(ROOT/'full_split.csv'),selection_ids_sha256=digest(ROOT/'selection_instance_ids.json'),
        checkpoint_sha256=digest(os.environ['COST_R3_TEACHER']),train_shards=TRAIN_SHARDS,val_shards=VAL_SHARDS,
        train_instances=24000,val_instances=6000,families=len(partition),epochs=200))
    print('ROUND3 FULL DATA PREPARED: 24000 train / 6000 val',flush=True)


def collect(kind):
    i=int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert (ROOT/'prepared.json').is_file()
    if kind=='dagger':
        args=['dagger_collect.py','--records',str(ROOT/'shards'/f'train_{i:03}.pkl'),
              '--checkpoint',os.environ['COST_R3_TEACHER'],'--out',str(ROOT/'collected'/f'dagger_{i:03}.pkl'),
              '--threads','4','--mip-time','60']
    else:
        split='train' if i<TRAIN_SHARDS else 'val'
        shard=i if split=='train' else i-TRAIN_SHARDS
        args=['make_forced_labels.py','--records',str(ROOT/'shards'/f'{split}_{shard:03}.pkl'),
              '--out',str(ROOT/'collected'/f'forced_{split}_{shard:03}.pkl'),
              '--cp-time',os.environ['COST_R3_FORCED_TIME']]
    subprocess.run([sys.executable,'-u',str(CODE/args[0])]+args[1:],check=True)


def merge():
    from make_cost_labels import load_records,save_records
    from round3_data import audit_forced,audit_dagger
    from cost_slack_cache import digest
    prepared=json.loads((ROOT/'prepared.json').read_text())
    train=load_records(ROOT/'data/pooled_train.pkl');val=load_records(ROOT/'data/pooled_val.pkl')
    assert digest(ROOT/'data/pooled_train.pkl')==prepared['data_sha256']['train']
    assert digest(ROOT/'data/pooled_val.pkl')==prepared['data_sha256']['val']
    out=ROOT/'supervision';out.mkdir(exist_ok=True)
    manifests=dict(skipped=skip_forced());all_checks=0;all_unknown=0
    forced_splits=[] if skip_forced() else [('train',train,TRAIN_SHARDS),('val',val,VAL_SHARDS)]
    for split,records,count in forced_splits:
        table={};seen=[];checks=0;unknown=0
        for i in range(count):
            source=ROOT/'shards'/f'{split}_{i:03}.pkl'
            path=ROOT/'collected'/f'forced_{split}_{i:03}.pkl'
            data=pickle.loads(path.read_bytes());manifest=data['manifest']
            assert manifest['records_sha256']==digest(source)
            assert manifest['instance_ids']==[r['instance_id'] for r in records[i::count]]
            assert not set(table)&set(data['labels'])
            table.update(data['labels']);seen+=manifest['instance_ids']
            checks+=manifest['cp_checks'];unknown+=manifest['UNKNOWN']
        assert len(seen)==len(set(seen))==len(records)
        assert set(seen)=={r['instance_id'] for r in records}
        audit_forced(table,records)
        assert len(table)==sum(min(8,len(r['states'])) for r in records)
        manifests[split]=dict(records=len(records),labelled_states=len(table),cp_checks=checks,UNKNOWN=unknown,
                              unknown_share=unknown/max(1,checks))
        all_checks+=checks;all_unknown+=unknown
        with (out/f'forced_{split}.pkl').open('wb') as f:pickle.dump(dict(labels=table,manifest=manifests[split]),f,pickle.HIGHEST_PROTOCOL)
        del table
    if not skip_forced():
        manifests['unknown_share']=all_unknown/max(1,all_checks)
        write_json(out/'forced_manifest.json',manifests)
        maximum=float(os.environ.get('COST_R3_MAX_UNKNOWN_SHARE','.02'))
        assert manifests['unknown_share']<maximum,'Forced CP UNKNOWN rate exceeds the approved gate; training blocked'
    dagger=[];seen=[];mip_rows=[]
    import pandas as pd
    for i in range(TRAIN_SHARDS):
        path=ROOT/'collected'/f'dagger_{i:03}.pkl'
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['records_sha256']==digest(ROOT/'shards'/f'train_{i:03}.pkl')
        assert meta['checkpoint_sha256']==prepared['checkpoint_sha256']
        assert meta['instance_ids']==[r['instance_id'] for r in train[i::TRAIN_SHARDS]]
        seen+=meta['instance_ids'];dagger+=load_records(path)
        mip_rows.append(pd.read_csv(path.with_suffix('.states.csv')))
    assert len(seen)==len(set(seen))==len(train)
    audit_dagger(dagger,train,val,prepared['checkpoint_sha256'])
    dagger.sort(key=lambda r:r['instance_id'])
    save_records(dagger,out/'dagger_train.pkl')
    frame=pd.concat(mip_rows,ignore_index=True);frame.to_csv(out/'dagger_states.csv',index=False)
    solved=frame[~frame.dropped];outs=solved[solved.policy_kind=='outsource']
    stats=dict(records=len(dagger),states=sum(len(r['states']) for r in dagger),solves=len(frame),dropped=int(frame.dropped.sum()),
        mip_seconds_median=float(frame.mip_seconds.median()),mip_seconds_p90=float(frame.mip_seconds.quantile(.9)),
        mip_seconds_max=float(frame.mip_seconds.max()),policy_action_in_P=float(solved.policy_action_in_P.mean()),
        outsource_action_in_P=float(outs.policy_action_in_P.mean()),dispatch_of_outsourced_job=int(outs.dispatch_of_outsourced_job.sum()))
    write_json(out/'dagger_manifest.json',stats)
    write_json(ROOT/'merged.json',dict(forced=manifests,dagger=stats,files={p.name:digest(p) for p in out.glob('*.pkl')}))
    print('ROUND3 SUPERVISION MERGED AND AUDITED',flush=True)


def cache():
    from make_cost_labels import load_records
    from cost_slack_cache import build_cache,digest
    assert (ROOT/'merged.json').is_file()
    i=int(os.environ['SLURM_ARRAY_TASK_ID'])
    names=cache_names();name=names[i]
    path=ROOT/'data'/f'pooled_{name}.pkl' if i<2 else ROOT/'supervision/dagger_train.pkl'
    build_cache(load_records(path),ROOT/'cache'/name,digest(path))


def preflight():
    from cost_slack_cache import digest
    # Preflight runs in a fresh process because feature widths are import-time.
    env=dict(os.environ,COST_FEATURES='v3slack',COST_SLACK_CACHE='')
    smoke_args=['--no-forced-head'] if skip_forced() else []
    subprocess.run([sys.executable,'-u',str(CODE/'round3_preflight.py'),'--out',str(ROOT/'gpu_preflight'),'--device','cuda']+smoke_args,env=env,check=True)
    subprocess.run([sys.executable,'-m','pytest','-q',str(CODE/'test_cost_features_slack.py'),str(CODE/'test_round3_training.py'),str(CODE/'test_round3_workflow.py')],env=env,check=True,cwd=CODE)
    write_json(ROOT/'preflight_passed.json',dict(skip_forced=skip_forced(),
        arms=[a['arm'] for a in active_arms()],source_sha256=digest(__file__)))


def finalize():
    import pandas as pd
    from cost_slack_cache import digest
    prepared=json.loads((ROOT/'prepared.json').read_text())
    merged=json.loads((ROOT/'merged.json').read_text())
    if skip_forced():
        assert merged['forced']=={'skipped':True}
        checked=json.loads((ROOT/'preflight_passed.json').read_text())
        assert checked==dict(skip_forced=True,arms=[a['arm'] for a in active_arms()],source_sha256=digest(__file__))
    else:
        assert not merged['forced'].get('skipped',False)
        assert merged['forced']['unknown_share']<float(os.environ.get('COST_R3_MAX_UNKNOWN_SHARE','.02'))
        preflight()
    for name,relative in [('train','data/pooled_train.pkl'),('val','data/pooled_val.pkl'),('dagger','supervision/dagger_train.pkl')]:
        if name not in cache_names():continue
        meta=json.loads((ROOT/'cache'/name/'ready.json').read_text())
        assert meta['source_sha256']==digest(ROOT/relative)
        assert meta['values_sha256']==digest(ROOT/'cache'/name/'values.npy')
    arms=active_arms();tasks=[]
    template=pd.read_csv(ROOT/'data/train_tasks.csv')
    for a in arms:
        assert a['epochs']>=200
        directory=ROOT/'arms'/a['arm'];directory.mkdir(parents=True,exist_ok=False)
        table=template.copy()
        for key in ['epochs','seed','wait_weight']:table[key]=a[key]
        table['save_path']=a['arm']+'.pth';table.to_csv(directory/'train_tasks.csv',index=False)
        shutil.copyfile(ROOT/'data/label_stats.json',directory/'label_stats.json')
        row=dict(task_id=len(tasks),arm=a['arm'],canonical='semi_active',n_pairs=prepared['families'],
            seed=a['seed'],epochs=a['epochs'],wait_weight=a['wait_weight'],features=a['features'],
            forced_weight=a['forced_weight'],semantic_weight=a['semantic_weight'],dagger_weight=1.,
            arm_dir=str(directory),data_dir=str(ROOT/'data'),tasks_sha256=digest(directory/'train_tasks.csv'))
        if a['dagger']:row['dagger_pkl']=str(ROOT/'supervision/dagger_train.pkl')
        if a['forced_weight']:
            for split in ['train','val']:row['forced_'+split+'_pkl']=str(ROOT/'supervision'/f'forced_{split}.pkl')
        if a['features']=='v3slack':
            names=['train','val']+(['dagger'] if a['dagger'] else [])
            row['slack_cache']=json.dumps([str(ROOT/'cache'/n) for n in names])
        tasks.append(row)
    pd.DataFrame(tasks).to_csv(ROOT/'experiment_tasks.csv',index=False)
    write_json(ROOT/'ready.json',dict(snapshot=prepared['dataset'],split_sha256=prepared['split_sha256'],
        selection_ids_sha256=prepared['selection_ids_sha256'],arms=tasks,epochs=200,train_instances=24000,val_instances=6000))
    print(f'ROUND3 READY: {len(tasks)} FULL-DATA 200-EPOCH ARMS',flush=True)


def main():
    assert os.environ.get('SLURM_JOB_ID'),'Della computation must run under Slurm'
    phase=os.environ['COST_R3_PHASE']
    if phase=='prepare':prepare()
    elif phase in ['forced','dagger']:collect(phase)
    elif phase=='merge':merge()
    elif phase=='cache':cache()
    elif phase=='preflight':preflight()
    elif phase=='finalize':finalize()
    elif phase=='train':
        import torch
        assert torch.cuda.is_available(),'GPU training requires CUDA'
        from run_cost_label_experiment import train
        train(ROOT)
    elif phase=='evaluate':
        i=int(os.environ['SLURM_ARRAY_TASK_ID'])
        arm=active_arms()[i]
        os.environ['COST_FEATURES']=arm['features']
        from evaluate_cost_round3 import evaluate
        from make_cost_labels import load_records
        evaluate(ROOT/'checkpoints'/f"{arm['arm']}.pth",load_records(ROOT/'data/pooled_val.pkl'),
                 json.loads((CODE/'round3_cp_ids.json').read_text()),ROOT/'cp_evaluation'/arm['arm'])
    else:raise ValueError(phase)


if __name__=='__main__':main()
