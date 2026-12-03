"""Exercise collector merges and leakage checks without a cluster or real labels."""
import copy
import json
import pickle
from pathlib import Path
import pandas as pd
import pytest
from cost_setdispatch_policy import synthetic_records
from make_cost_labels import save_records
from make_forced_labels import collect_forced
from cost_slack_cache import digest
from round3_data import audit_dagger


@pytest.mark.parametrize('without_forced',[False,True])
def test_merge_exact_shard_coverage_and_dagger_leakage(tmp_path,monkeypatch,without_forced):
    import run_cost_round3 as run
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setattr(run,'TRAIN_SHARDS',2);monkeypatch.setattr(run,'VAL_SHARDS',1)
    monkeypatch.setenv('COST_R3_SKIP_FORCED','1' if without_forced else '0')
    train=synthetic_records(4,((5,2),),seed=122,split='train_pooled',canonical='semi_active')
    val=synthetic_records(2,((5,2),),seed=123,split='val_pooled',canonical='semi_active')
    for sub in ['data','shards','collected']:(tmp_path/sub).mkdir()
    prepared={'data_sha256':{},'checkpoint_sha256':'teacher'}
    for split,recs,count in [('train',train,2),('val',val,1)]:
        save_records(recs,tmp_path/'data'/f'pooled_{split}.pkl')
        prepared['data_sha256'][split]=digest(tmp_path/'data'/f'pooled_{split}.pkl')
        for i in range(count):
            group=recs[i::count];source=tmp_path/'shards'/f'{split}_{i:03}.pkl';save_records(group,source)
            if not without_forced:
                labels,stats=collect_forced(group,cp_time=1.)
                stats.update(records_sha256=digest(source),instance_ids=[r['instance_id'] for r in group])
                (tmp_path/'collected'/f'forced_{split}_{i:03}.pkl').write_bytes(pickle.dumps(dict(labels=labels,manifest=stats)))
    for i in range(2):
        recs=copy.deepcopy(train[i::2])
        for r in recs:
            r.update(source='dagger',record_id=r['instance_id']+'#dagger0',checkpoint_sha256='teacher',dagger_iter=0)
            r['states']=r['states'][:1];r['states'][0]['dagger_depth']=0
        p=tmp_path/'collected'/f'dagger_{i:03}.pkl';save_records(recs,p)
        p.with_suffix('.json').write_text(json.dumps(dict(records_sha256=digest(tmp_path/'shards'/f'train_{i:03}.pkl'),
            checkpoint_sha256='teacher',instance_ids=[r['instance_id'] for r in train[i::2]])))
        pd.DataFrame([dict(dropped=False,policy_kind='outsource',mip_seconds=.1,policy_action_in_P=False,
                          dispatch_of_outsourced_job=True)]).to_csv(p.with_suffix('.states.csv'),index=False)
    (tmp_path/'prepared.json').write_text(json.dumps(prepared))
    run.merge()
    assert json.loads((tmp_path/'merged.json').read_text())['dagger']['records']==4
    if without_forced:
        assert json.loads((tmp_path/'merged.json').read_text())['forced']=={'skipped':True}
        assert not list((tmp_path/'supervision').glob('forced*'))
    bad=copy.deepcopy(recs);bad[0]['instance_id']=val[0]['instance_id']
    with pytest.raises(AssertionError):audit_dagger(bad,train,val,'teacher')


def test_no_forced_arm_and_cache_selection(monkeypatch):
    import run_cost_round3 as run
    monkeypatch.setenv('COST_R3_SKIP_FORCED','1')
    arms=run.active_arms()
    assert [a['arm'] for a in arms]==['B1_ref','WG1_slack','WG3_dagger']
    assert all(a['epochs']==200 and a['forced_weight']==a['semantic_weight']==0 for a in arms)
    assert run.cache_names()==['train','val']
    monkeypatch.setenv('COST_R3_SKIP_FORCED','0')
    assert len(run.active_arms())==5 and run.cache_names()==['train','val','dagger']


def test_head_skip_is_separate_from_cp_certificate():
    from collections import defaultdict
    from pms_cost_env import PMSCostEnv
    from cp_commitment_veto import Commitment,grow_on_outsource_check
    env=PMSCostEnv(rho=[0],eps=[10],tau=[[1]],cost=[[1]],out_cost=[10])
    commitment=Commitment(env,set(),{},{});counters=defaultdict(int);seen=[]
    assert not grow_on_outsource_check(env,commitment,0,1.,40,counters,
        grow_skip_fn=lambda e,k,c:seen.append(k) or True)
    assert seen==[0] and counters['grow_head_skipped']==1 and counters['cp_calls']==0
    assert grow_on_outsource_check(env,commitment,0,1.,40,counters)
    assert counters['cp_calls']==1 and commitment.grown=={0}
