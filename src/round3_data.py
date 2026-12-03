"""Full-stock split preserving the original family partition and validation set."""
import json
from pathlib import Path
import pandas as pd
from prepare_cost_training_labels import pair_partition
from cost_slack_cache import digest


def full_partition(original_index,revised_index,replacements,pilot_split):
    original=pd.read_csv(original_index,dtype={'pair_id':str})
    revised=pd.read_csv(revised_index,dtype={'pair_id':str})
    replace=pd.read_csv(replacements,dtype=str)
    universe=sorted(set(original.pair_id))
    tr,va,_=pair_partition(universe,.2,42)
    split={p:'train' for p in tr};split.update({p:'val' for p in va})
    pilot=pd.read_csv(pilot_split,dtype=str)
    assert all(split[r.pair_id]==r.split for r in pilot.itertuples()),'original pilot split changed'
    # True replacement families stay intact and inherit the partition of the
    # original slots they fill; reject any conflicting partition assignment.
    for r in replace.itertuples():
        destination=split[r.original_pair_id]
        assert split.get(r.replacement_pair_id,destination)==destination,'replacement crosses split boundary'
        split[r.replacement_pair_id]=destination
    assert set(revised.pair_id)==set(split)
    assert revised.instance_id.is_unique and len(revised)==len(original)==30000
    assert set(revised.n)=={60}
    per_instance=revised[['instance_id','pair_id','m','band','release_mode']].copy()
    per_instance['split']=per_instance.pair_id.map(split)
    assert per_instance.split.notna().all()
    counts=per_instance.groupby('split').size().to_dict()
    assert counts=={'train':24000,'val':6000},counts
    return pd.DataFrame({'pair_id':sorted(split),'split':[split[p] for p in sorted(split)]}),per_instance


def verify_dataset(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,sha in manifest['files_sha256'].items():
        assert digest(directory/name)==sha,f'dataset hash mismatch: {name}'
    index=pd.read_csv(directory/'instance_index.csv')
    assert len(index)==30000 and index.instance_id.is_unique and index.proven_optimal.all()
    return dict(manifest_sha256=digest(directory/'manifest.json'),instances=len(index),files=len(manifest['files_sha256']))


def audit_forced(table,records):
    lookup={r['instance_id']:r for r in records}
    assert len(lookup)==len(records)
    for (instance_id,si),value in table.items():
        assert instance_id in lookup,'forced labels outside the requested split'
        rec=lookup[instance_id];state=rec['states'][si]
        import numpy as np
        mask=np.asarray(value['mask'],bool);y=np.asarray(value['y'])
        assert mask.shape==y.shape==(rec['n'],)
        assert set(np.flatnonzero(mask))<=set(state['unsched'])
        assert set(y[mask])<={0,1}


def audit_dagger(records,train,val,checkpoint_sha):
    train_ids={r['instance_id']:r['pair_id'] for r in train}
    val_ids={r['instance_id'] for r in val};val_pairs={r['pair_id'] for r in val}
    assert records and len({r['instance_id'] for r in records})==len(records)
    for r in records:
        assert r['source']=='dagger' and r['split']=='train_pooled' and r['canonical']=='semi_active'
        assert r['checkpoint_sha256']==checkpoint_sha
        assert r['instance_id'] in train_ids and r['pair_id']==train_ids[r['instance_id']]
        assert r['instance_id'] not in val_ids and r['pair_id'] not in val_pairs
        assert r.get('record_id')==r['instance_id']+'#dagger0'
        assert all(0<=s['dagger_depth']<=4 for s in r['states'])
