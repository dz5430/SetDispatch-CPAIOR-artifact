from pathlib import Path
import hashlib,json,gzip
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def main():
    mf=json.loads((ROOT/'docs/evaluation_artifact_manifest.json').read_text())
    for e in mf['files']:
        p=ROOT/e['path']
        if p.stat().st_size!=e['bytes'] or sha(p)!=e['sha256']:raise ValueError(f'Artifact mismatch: {p}')
    sources=json.loads((ROOT/'docs/source_manifest.json').read_text())
    for e in sources:
        if 'sha256' in e and sha(ROOT/e['path'])!=e['sha256']:raise ValueError(f'Source mismatch: {e["path"]}')
    with gzip.open(ROOT/'data/evaluation.json.gz','rt',encoding='utf-8') as f:records=json.load(f)
    if len(records)!=12000 or len({(r['regime'],r['instance_id']) for r in records})!=12000:raise ValueError('Incomplete or duplicate input population')
    pairs={}
    for r in records:
        inst=r['inst'];h=hashlib.sha256(json.dumps([inst[k] for k in ['rho','eps','tau_im','cost_im','out_cost']],separators=(',',':')).encode()).hexdigest()
        if h!=r['payload_sha256']:raise ValueError('Input payload mismatch')
        uid=r['instance_id'].removeprefix('SWI1_')
        physical=(r['pair_id'],inst['rho'],inst['eps'],inst['tau_im'])
        if uid in pairs and pairs[uid]!=physical:raise ValueError('Old/new physical input mismatch')
        pairs[uid]=physical
    if len(pairs)!=6000:raise ValueError('Expected 6000 old/new pairs')
    print(f'PASS: {len(mf["files"])} artifacts, frozen source hashes, 12000 payloads, and 6000 physical pairs verified.')
if __name__=='__main__':main()
