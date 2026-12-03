"""Immutable, memory-mapped energetic features of labelled states.

These are a computation cache, not extra supervision: only r,d,p,q,U enter
the calculation. Inference still computes them from the current state.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from cost_slack_features import slack_numpy


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def build_cache(records, directory, source_sha):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    assert not (directory/'ready.json').exists(),'cache already complete'
    n=max(r['n'] for r in records);m=max(r['m'] for r in records)
    size=sum(len(r['states']) for r in records)
    values=np.lib.format.open_memmap(directory/'values.npy',mode='w+',dtype='float32',shape=(size,3*n+8*m+11))
    offsets={};offset=0
    for ri,rec in enumerate(records):
        key=rec.get('record_id',rec['instance_id'])
        assert key not in offsets
        offsets[key]=[offset,len(rec['states']),rec['n'],rec['m']]
        for st in rec['states']:
            U=np.zeros(rec['n'],bool);U[list(st['unsched'])]=True
            job,mach,state=slack_numpy(rec['r'],rec['d'],rec['tau'],st['q'],U,rec['scales']['time_scale'])
            values[offset]=0
            values[offset,:3*rec['n']]=job.ravel()
            values[offset,3*n:3*n+8*rec['m']]=mach.ravel()
            values[offset,-11:]=state
            offset+=1
        if (ri+1)%500==0:print(f'Slack cache {ri+1}/{len(records)} records',flush=True)
    values.flush();del values
    meta=dict(version='v3slack-cache-1',source_sha256=source_sha,n=n,m=m,states=size,offsets=offsets,
              values_sha256=digest(directory/'values.npy'))
    (directory/'ready.json').write_text(json.dumps(meta))
    return meta


class SlackCache:
    def __init__(self,directories):
        self.locations={};self.maps={};self.metadata={}
        for directory in directories:
            directory=str(Path(directory).resolve())
            meta=json.loads((Path(directory)/'ready.json').read_text())
            assert meta['version']=='v3slack-cache-1'
            self.metadata[directory]=meta
            for key,value in meta['offsets'].items():
                assert key not in self.locations,'duplicate cache record'
                self.locations[key]=(directory,value)

    def get(self,rec,si):
        directory,(offset,count,n,m)=self.locations[rec.get('record_id',rec['instance_id'])]
        assert count==len(rec['states']) and n==rec['n'] and m==rec['m'] and si<count
        if directory not in self.maps:self.maps[directory]=np.load(Path(directory)/'values.npy',mmap_mode='r')
        value=self.maps[directory][offset+si];maxn=self.metadata[directory]['n']
        return value[:3*n].reshape(n,3).copy(),value[3*maxn:3*maxn+8*m].reshape(m,8).copy(),value[-11:].copy()
