"""Optional fresh MIP runs; preserve the published references separately."""
from pathlib import Path
import argparse,gzip,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--regime',choices=['old','new'],required=True)
    p.add_argument('--size',type=int,choices=[80,100,120,200,300],required=True)
    p.add_argument('--limit',type=int,default=1);p.add_argument('--time-limit',type=float,default=43200)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.limit<1 or a.time_limit<=0 or a.threads<1:p.error('Limits and thread count must be positive')
    from pms_cost_solver_core import solve_core
    import pyomo.environ as pyo
    solver=pyo.SolverFactory('gurobi_direct')
    solver.options['MIPGap']=0
    solver.options['MIPGapAbs']=0
    with gzip.open(ROOT/'data/evaluation.json.gz','rt') as f:records=json.load(f)
    selected=[r for r in records if r['regime']==a.regime and r['n']==a.size][:a.limit]
    a.out.mkdir(parents=True,exist_ok=True)
    for r in selected:
        dest=a.out/(r['instance_id']+'.json')
        if dest.exists():raise FileExistsError(dest)
        result=solve_core(**r['inst'],solver=solver,time_limit=a.time_limit,threads=a.threads,objective='cost',formulation='time_indexed')
        dest.write_text(json.dumps(dict(instance_id=r['instance_id'],payload_sha256=r['payload_sha256'],time_limit=a.time_limit,threads=a.threads,result=result),indent=2,default=str))
        print(r['instance_id'],flush=True)
if __name__=='__main__':main()
