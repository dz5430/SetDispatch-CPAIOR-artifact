"""Portable rerun using the exact frozen inference and search code."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['COST_FEATURE_VERSION']='v2'
os.environ['COST_FEATURES']='v2'
from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import protocol

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--regime',choices=['old','new','both'],default='both')
    p.add_argument('--size',type=int,choices=[80,100,120,200,300])
    p.add_argument('--methods',nargs='+',choices=['H','Baseline','Matched Baseline','DAgger','DAgger+LI','IG100'],default=['H','Baseline','Matched Baseline','DAgger','DAgger+LI','IG100'])
    p.add_argument('--limit',type=int,help='Number of instances per regime; omit for full evaluation')
    p.add_argument('--out',type=Path,default=ROOT/'rerun')
    p.add_argument('--quick', action='store_true', help='Use the fixed 20-case paired reproducibility panel')
    args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    import torch
    from diagnose_rollouts import TorchRanker
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    with gzip.open(ROOT/'data/evaluation.json.gz','rt',encoding='utf-8') as f:records=json.load(f)
    if args.quick:
        panel = json.loads((ROOT / 'docs/quick_panel.json').read_text())
        hashes = {(r['regime'], r['id']): r['payload_sha256'] for r in panel}
        records = [r for r in records if (r['regime'], r['instance_id']) in hashes]
        selected_hashes = {(r['regime'], r['instance_id']): r['payload_sha256'] for r in records}
        if len(records) != 20 or len(hashes) != 20 or hashes != selected_hashes:
            raise ValueError('Quick panel does not match the 20 expected released inputs')
    expected={}
    for name in ['per_instance.csv','matched_per_instance.csv']:
        with (ROOT/'results'/name).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):expected[(r['cost_structure'],r['instance_id'],r['method'])]=float(r['cost'])
    model_hashes={e['path']:e['sha256'] for e in json.loads((ROOT/'docs/source_manifest.json').read_text()) if e['path'].startswith('models/')}
    args.out.mkdir(parents=True,exist_ok=True);checks=[]
    for reg in (['old','new'] if args.regime=='both' else [args.regime]):
        selected=[r for r in records if r['regime']==reg and (not args.size or r['n']==args.size)]
        if args.limit:selected=selected[:args.limit]
        models={}
        for method,suffix in [('B1','baseline'),('DAgger','dagger'),('Matched Baseline','matched')]:
            needed=(method=='B1' and 'Baseline' in args.methods) or (method=='DAgger' and any(x.startswith('DAgger') for x in args.methods)) or method in args.methods
            if needed:
                name=f'models/{reg}_{suffix}.pth';path=ROOT/name
                if protocol.sha(path)!=model_hashes[name]:raise ValueError(f'Checkpoint hash mismatch: {name}')
                models[method]=TorchRanker(str(path),'cpu')
        for i,rec in enumerate(selected,1):
            if protocol.payload(rec['inst'])!=rec['payload_sha256']:raise ValueError('Input hash mismatch')
            results={}
            for method in args.methods:
                label='B1' if method in ['Baseline','Matched Baseline'] else method
                active={'B1':models['Matched Baseline']} if method=='Matched Baseline' else models
                value=protocol.solve(rec['inst'],label,active)
                cost=value['result']['total_cost'];reference=expected[(reg,rec['instance_id'],method)]
                exact=(cost==reference)
                if method!='DAgger+LI' and not exact:raise ValueError(f'Deterministic cost mismatch {reg}/{rec["instance_id"]}/{method}: {cost} != {reference}')
                # LI is stopped by a wall-clock budget; machines may visit different neighborhoods.
                if rec['mip_proven'] and cost<rec['mip_cost']:raise ValueError('Below proven optimum')
                results[method]=value;checks.append(dict(regime=reg,instance_id=rec['instance_id'],method=method,cost=cost,frozen_cost=reference,exact_cost_match=exact))
            folder=args.out/reg;folder.mkdir(exist_ok=True)
            (folder/(rec['instance_id']+'.json')).write_text(json.dumps(dict(payload_sha256=rec['payload_sha256'],results=results),indent=2))
            if i==1 or i%50==0:print(f'{reg}: {i}/{len(selected)} instances',flush=True)
    report=dict(status='PASS',schedules=len(checks),exact_cost_matches=sum(x['exact_cost_match'] for x in checks),torch=torch.__version__,python=sys.version,checks=checks)
    (args.out/'audit.json').write_text(json.dumps(report,indent=2));print(f'Validated {len(checks)} schedules; {report["exact_cost_matches"]} frozen costs reproduced.')
if __name__=='__main__':main()
