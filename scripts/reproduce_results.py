"""Recompute release tables with the Python standard library; fail on bad coverage."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, json, math

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(condition,message):
    if not condition:raise ValueError(message)
def summarize(rows, expected_methods, field):
    keys=[(r['cost_structure'],r['instance_id'],r['method']) for r in rows]
    require(len(keys)==len(set(keys)),'Duplicate instance/method rows')
    refs={(r['cost_structure'],r['instance_id']):float(r['cost']) for r in rows if r['method']=='MIP12h'}
    require(len(refs)==12000,'Expected 12000 reference instances')
    groups=defaultdict(list); strata=Counter()
    for r in rows:
        if r['method']=='MIP1h':continue
        ref=refs[(r['cost_structure'],r['instance_id'])]; cost=float(r['cost'])
        require(math.isfinite(cost) and ref>0,'Invalid cost/reference')
        gap=100*(cost-ref)/ref
        require(abs(gap-float(r[field]))<1e-8,'Stored metric does not match per-instance reference')
        group=(r['cost_structure'],int(r['n']),r['method']);groups[group].append((cost,gap))
        strata[group+(r['m'],r['band'],r['release_mode'])]+=1
    require(set(groups)=={(reg,n,m) for reg in ['old','new'] for n in [80,100,120,200,300] for m in expected_methods},'Incomplete groups')
    require(set(strata.values())=={50},'Expected 50 cases per stratum')
    result=[]
    for (reg,n,m),values in sorted(groups.items()):
        require(len(values)==1200,'Expected 1200 cases per group')
        result.append(dict(cost_structure=reg,n=n,method=m,instances=len(values),mean_cost=math.fsum(v[0] for v in values)/len(values),mean_difference_from_mip12h_pct=math.fsum(v[1] for v in values)/len(values)))
    return result
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'reproduced');args=parser.parse_args()
    mainrows=load('per_instance.csv');matched=load('matched_per_instance.csv')
    require(len(mainrows)==78000 and len(matched)==48000,'Unexpected row count')
    a=summarize(mainrows,{'H','Baseline','DAgger','DAgger+LI','IG100','MIP12h'},'reference_excess_pct')
    b=summarize(matched,{'Baseline','Matched Baseline','DAgger','MIP12h'},'percent_difference_from_mip12h')
    index={(r['cost_structure'],r['instance_id'],r['method']):r for r in mainrows}
    for r in matched:
        if r['method']!='Matched Baseline':
            old=index[(r['cost_structure'],r['instance_id'],r['method'])]
            require(float(old['cost'])==float(r['cost']),'Control reused cost mismatch')
    for r in mainrows:
        if r['method']=='DAgger+LI':require(float(r['cost'])<=float(index[(r['cost_structure'],r['instance_id'],'DAgger')]['cost']),'LI worsened cost')
    published={(r['cost_structure'],int(r['n']),r['method']):float(r['mean']) for r in load('published_graph_source.csv')}
    for r in a:require(abs(r['mean_difference_from_mip12h_pct']-published[(r['cost_structure'],r['n'],r['method'])])<1e-10,'Published graph mismatch')
    coverage=Counter()
    for r in mainrows:
        if r['method']=='MIP12h' and r['mip_proven'].lower()=='true':coverage[(r['cost_structure'],int(r['n']))]+=1
    for r in load('reference_coverage.csv'):require(coverage[(r['cost_structure'],int(r['n']))]==int(r['proven']),'Proof count mismatch')
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('quality_by_size.csv',a),('matched_training_by_size.csv',b)]:
        with (args.out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    audit=dict(status='PASS',main_rows=len(mainrows),control_rows=len(matched),instances=12000,quality_groups=len(a),control_groups=len(b),proven_references=sum(coverage.values()),metric='Mean per-instance 100*(method cost - MIP12h cost)/MIP12h cost',checks=['Unique IDs/methods','Complete method/size/regime coverage','50 per stratum','Stored ratios recomputed','Published means reproduced','Control reused costs match','LI never worsens','Reference proof counts match'])
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
