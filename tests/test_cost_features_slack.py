import numpy as np
import torch
from cost_slack_features import slack_numpy,slack_torch,energetic_numpy


def test_slack_parity_permutation_and_served_jobs():
    rng=np.random.default_rng(57)
    for n,m in [(3,1),(9,3),(60,5)]:
        p=rng.integers(1,12,(n,m));r=rng.integers(0,30,n);d=r+p.max(1)+rng.integers(1,80,n)
        q=rng.integers(0,40,m);U=rng.random(n)>.25
        expected=slack_numpy(r,d,p,q,U,100.)
        actual=slack_torch(*[torch.tensor(x[None],dtype=torch.float32) for x in [r,d,p,q]],torch.tensor(U[None]),torch.tensor([100.]))
        for a,b in zip(expected,actual):np.testing.assert_allclose(a,b[0].numpy(),atol=1e-5,rtol=1e-5)
        perm=rng.permutation(n)
        changed=slack_numpy(r[perm],d[perm],p[perm],q,U[perm],100.)
        np.testing.assert_allclose(changed[0],expected[0][perm],atol=1e-5)
        for a,b in zip(changed[1:],expected[1:]):np.testing.assert_allclose(a,b,atol=1e-5)
        assert (expected[0][~U]==0).all()


def test_negative_energy_and_feasible_interval_bound():
    r=np.zeros(3);d=np.ones(3);p=np.ones((3,1));q=np.zeros(1);U=np.ones(3,bool)
    job,mach,state=slack_numpy(r,d,p,q,U,1.)
    assert state[8]==-2 and state[10]<0 and (job[:,2]==1).all()
    _,_,summary=energetic_numpy(np.array([0,1,2]),np.array([1,2,3]),np.ones(3),U,1,0,3,1)
    assert summary[0]>=0 and summary[2]==0


def test_empty_slack_is_finite_and_unpressured():
    r=np.zeros(4);d=np.ones(4);p=np.ones((4,2));q=np.zeros(2);U=np.zeros(4,bool)
    np_result=slack_numpy(r,d,p,q,U,1.)
    torch_result=slack_torch(*[torch.tensor(x[None],dtype=torch.float32) for x in [r,d,p,q]],torch.tensor(U[None]),torch.tensor([1.]))
    for a,b in zip(np_result,torch_result):np.testing.assert_array_equal(a,b[0].numpy())
    assert (np_result[1]==1).all() and (np_result[2][:8]==1).all()


def test_cuda_slack_parity():
    import pytest
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable on local host')
    rng=np.random.default_rng(57);n,m=60,5
    p=rng.integers(1,12,(4,n,m));r=rng.integers(0,30,(4,n));d=r+p.max(2)+rng.integers(1,80,(4,n))
    q=rng.integers(0,40,(4,m));U=rng.random((4,n))>.25
    actual=slack_torch(*[torch.tensor(x,dtype=torch.float32,device='cuda') for x in [r,d,p,q]],
                       torch.tensor(U,device='cuda'),torch.full((4,),100.,device='cuda'))
    for i in range(4):
        expected=slack_numpy(r[i],d[i],p[i],q[i],U[i],100.)
        for a,b in zip(expected,actual):np.testing.assert_allclose(a,b[i].cpu().numpy(),atol=1e-5,rtol=1e-5)
