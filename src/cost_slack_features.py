"""Energetic necessary-condition features; no solver or expert-plan inputs."""
import numpy as np
import torch


def energetic_numpy(est,lct,p,mask,capacity,t,end,time_scale):
    n=len(p)
    job=np.zeros((n,3),dtype=np.float32)
    profile=np.ones(8,dtype=np.float32)
    points=np.unique(np.concatenate([est[mask],lct[mask]]))
    ai,bi=np.triu_indices(len(points),1)
    if not len(ai):return job,profile,np.zeros(3,dtype=np.float32)
    a,b=points[ai],points[bi]
    width=b-a
    energy=np.maximum(0,np.minimum(np.minimum(p[None,:],width[:,None]),
        np.minimum(est[None,:]+p[None,:]-a[:,None],b[:,None]-lct[None,:]+p[None,:])))
    energy*=mask[None,:]
    total=energy.sum(1)
    slack=capacity*width-total
    for k in np.flatnonzero(mask):
        active=energy[:,k]>0
        if active.any():
            idx=np.argmin(np.where(active,slack,np.inf))
            job[k]=[slack[idx]/time_scale,energy[idx,k]/max(total[idx],1),energy[idx,k]/time_scale]
    bins=np.clip(np.floor(((a+b)/2-t)/max(end-t,1)*8),0,7).astype(int)
    for bin_id in range(8):
        chosen=slack[bins==bin_id]
        if chosen.size:profile[bin_id]=chosen.min()/time_scale
    return job,profile,np.array([slack.min()/time_scale,np.mean(slack<0.1*width),
        np.minimum(slack,0).sum()/time_scale],dtype=np.float32)


def slack_numpy(r,d,p,q,U,time_scale):
    r,d,p,q=np.asarray(r),np.asarray(d),np.asarray(p),np.asarray(q)
    U=np.asarray(U,dtype=bool)
    n,m=p.shape
    t=q.min()
    alive=U[:,None] & (np.maximum(r[:,None],q[None,:])+p<=d[:,None])
    end=np.max(np.where(alive,d[:,None]-p,t))
    job,profile,summary=energetic_numpy(np.maximum(r,t),d,p.min(1),U,m,t,end,time_scale)
    machines=[]
    for j in range(m):
        exclusive=alive[:,j] & (alive.sum(1)==1)
        _,values,_=energetic_numpy(np.maximum(r,q[j]),d,p[:,j],exclusive,1,t,end,time_scale)
        machines.append(values)
    return job,np.stack(machines),np.concatenate([profile,summary])


@torch.no_grad()
def energetic_torch(est,lct,p,mask,capacity,t,end,time_scale,chunk_size=1024):
    """Fixed-shape endpoint pairs with duplicate masking and interval chunking."""
    B,n=p.shape
    if not bool(mask.any()):
        return torch.zeros((B,n,3),device=p.device,dtype=p.dtype),torch.ones((B,8),device=p.device,dtype=p.dtype),torch.zeros((B,3),device=p.device,dtype=p.dtype)
    inf=torch.full_like(p,float('inf'))
    points=torch.cat([torch.where(mask,est,inf),torch.where(mask,lct,inf)],1).sort(1).values
    unique=torch.isfinite(points)
    unique[:,1:] &= points[:,1:]!=points[:,:-1]
    ai,bi=torch.triu_indices(2*n,2*n,offset=1,device=p.device)
    best=torch.full_like(p,float('inf'))
    shares=torch.zeros_like(p)
    relief=torch.zeros_like(p)
    profile=torch.full((B,8),float('inf'),device=p.device,dtype=p.dtype)
    global_min=torch.full((B,),float('inf'),device=p.device,dtype=p.dtype)
    tight=torch.zeros_like(t);negative=torch.zeros_like(t);count=torch.zeros_like(t)
    # Compact pairs that are unused by every member of this batch, particularly
    # important near the end of rollouts and for sparse exclusive-machine sets.
    used = (unique[:,ai] & unique[:,bi]).any(0)
    ai,bi = ai[used],bi[used]
    for offset in range(0,len(ai),chunk_size):
        ia,ib=ai[offset:offset+chunk_size],bi[offset:offset+chunk_size]
        a,b=points[:,ia],points[:,ib]
        valid=unique[:,ia]&unique[:,ib]&(a<b)
        a=torch.where(valid,a,torch.zeros_like(a));b=torch.where(valid,b,torch.zeros_like(b))
        width=b-a
        energy=torch.minimum(torch.minimum(p[:,None,:],width[:,:,None]),
            torch.minimum(est[:,None,:]+p[:,None,:]-a[:,:,None],b[:,:,None]-lct[:,None,:]+p[:,None,:])).clamp_min(0)
        energy*=mask[:,None,:]
        total=energy.sum(2)
        raw=capacity*width-total
        slack=raw.masked_fill(~valid,float('inf'))
        per_job=slack[:,:,None].expand_as(energy).masked_fill(energy<=0,float('inf'))
        minimum,idx=per_job.min(1)
        own=energy.gather(1,idx[:,None,:]).squeeze(1)
        denom=total.gather(1,idx).clamp_min(1)
        improved=minimum<best
        shares=torch.where(improved,own/denom,shares)
        relief=torch.where(improved,own,relief)
        best=torch.minimum(best,minimum)
        bins=(((a+b)/2-t[:,None])/(end-t).clamp_min(1)[:,None]*8).floor().long().clamp(0,7)
        profile.scatter_reduce_(1,bins,slack,reduce='amin',include_self=True)
        global_min=torch.minimum(global_min,slack.min(1).values)
        tight+=((raw<0.1*width)&valid).sum(1)
        negative+=torch.where(valid,raw.clamp_max(0),torch.zeros_like(raw)).sum(1)
        count+=valid.sum(1)
    best=torch.where(torch.isfinite(best),best,torch.zeros_like(best))
    profile=torch.where(torch.isfinite(profile),profile/time_scale[:,None],torch.ones_like(profile))
    global_min=torch.where(torch.isfinite(global_min),global_min,torch.zeros_like(global_min))
    return torch.stack([best/time_scale[:,None],shares,relief/time_scale[:,None]],2),profile,torch.stack([
        global_min/time_scale,tight/count.clamp_min(1),negative/time_scale],1)


@torch.no_grad()
def slack_torch(r,d,p,q,U,time_scale):
    t=q.min(1).values
    B,n,m=p.shape
    alive=U[:,:,None] & (torch.maximum(r[:,:,None],q[:,None,:])+p<=d[:,:,None])
    end=torch.where(alive,d[:,:,None]-p,t[:,None,None]).flatten(1).max(1).values
    job,profile,summary=energetic_torch(torch.maximum(r,t[:,None]),d,p.min(2).values,U,m,t,end,time_scale)
    machines=[]
    for j in range(m):
        exclusive=alive[:,:,j] & (alive.sum(2)==1)
        _,values,_=energetic_torch(torch.maximum(r,q[:,j,None]),d,p[:,:,j],exclusive,1,t,end,time_scale)
        machines.append(values)
    return job,torch.stack(machines,1),torch.cat([profile,summary],1)
