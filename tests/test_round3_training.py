import copy
import json
import numpy as np
import pytest
import torch
import cost_setdispatch_policy as pol
from cost_slack_cache import build_cache,SlackCache


def test_semantic_gradient_and_empty_labels():
    batch={'pair_mask':torch.ones(1,2,1,dtype=torch.bool),'out_mask':torch.ones(1,2,dtype=torch.bool),
           'wait_mask':torch.tensor([True]),'forced_mask':torch.tensor([[True,False]]),'forced_y':torch.zeros(1,2)}
    z=torch.tensor([[0.,0.,4.,0.,0.]],requires_grad=True)
    loss,_=pol.forced_semantic_loss(z,None,batch,0.,1.)
    assert loss>2.;loss.backward();assert z.grad[0,2]>0 and z.grad[0,0]<0
    batch['forced_mask'][:]=False
    loss,_=pol.forced_semantic_loss(z,None,batch,0.5,0.2)
    assert loss.item()==0
    assert pol.binary_auc([0,1,0,1],[0.,1.,.1,.9])==1.
    assert pol.binary_auc([0,1],[.5,.5])==.5


def test_forced_dagger_record_key_and_weights():
    recs=pol.synthetic_records(n_inst=1,shapes=((4,2),),seed=52,split='train_pooled')
    rec=recs[0];d=copy.deepcopy(rec)
    d.update(source='dagger',record_id=rec['instance_id']+'#dagger0')
    labels={(rec['instance_id'],0):{'mask':np.ones(4,bool),'y':np.zeros(4)}}
    expert=pol.TrajectoryDataset([rec],forced_labels=labels)[0]
    dagger=pol.TrajectoryDataset([d],forced_labels=labels,dagger_weight=.3)[0]
    assert expert['forced_mask'].all() and not dagger['forced_mask'].any()
    assert dagger['weight']==.3


def test_slack_cache_matches_uncached(tmp_path):
    from cost_slack_features import slack_numpy
    records=pol.synthetic_records(n_inst=3,shapes=((4,2),(5,3)),seed=11)
    build_cache(records,tmp_path,'synthetic')
    cache=SlackCache([tmp_path])
    for rec in records:
        for si,st in enumerate(rec['states']):
            U=np.zeros(rec['n'],bool);U[list(st['unsched'])]=True
            expected=slack_numpy(rec['r'],rec['d'],rec['tau'],st['q'],U,rec['scales']['time_scale'])
            for a,b in zip(expected,cache.get(rec,si)):np.testing.assert_array_equal(a,b)


def test_materialized_cache_parity(tmp_path,monkeypatch):
    import cost_features as cf
    if cf.FEATURE_VERSION!='v3slack':pytest.skip('run in v3slack subprocess')
    records=pol.synthetic_records(n_inst=2,shapes=((5,2),),seed=16)
    build_cache(records,tmp_path,'synthetic')
    uncached=pol.TrajectoryDataset(records)
    before=cf.materialize_raw_features(pol.raw_collate([uncached[i] for i in range(4)]))
    monkeypatch.setenv('COST_SLACK_CACHE',json.dumps([str(tmp_path)]))
    ds=pol.TrajectoryDataset(records)
    after=cf.materialize_raw_features(pol.raw_collate([ds[i] for i in range(4)]))
    for key in ['job_x','mach_u','state']:torch.testing.assert_close(before[key],after[key],atol=1e-5,rtol=1e-5)


def test_full_partition_keeps_existing_validation():
    from pathlib import Path
    from round3_data import full_partition
    root=Path(__file__).resolve().parent
    dataset=root/'training_typeA_60_replaced_20260917'
    if not dataset.exists():pytest.skip('local dataset check')
    _,instances=full_partition(root/'instances_typeA_training_60/instance_index.csv',dataset/'instance_index.csv',
        dataset/'replacement_map.csv',root/'outputs/cost_label_experiment_20260920/downloaded/artifacts/arms/B1/split_assignment.csv')
    assert instances.groupby('split').size().to_dict()=={'train':24000,'val':6000}


def test_full_200_arm_configuration():
    from pathlib import Path
    arms=json.loads(Path('round3_arms.json').read_text())
    assert len(arms)==5 and all(a['epochs']>=200 and a['canonical']=='semi_active' for a in arms)
    assert {a['arm'] for a in arms}=={'B1_ref','WG1_slack','WG2_forced','WG3_dagger','WG4_wg'}
