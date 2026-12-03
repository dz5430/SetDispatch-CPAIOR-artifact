"""Frozen paired test: three starting schedules, identical additional VND.

Executed through the existing Della launcher. References are only used for
auditing/scoring; solve_case accepts problem inputs and the policy ranker only.
"""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

from cost_heuristics import improve_schedule, parse_instance_row, solve_heuristic
from pms_cost_validation import validate_solution

ROOT = Path(os.environ.get('COST_COMPARE_ROOT', '.'))
METHODS = ['H', 'H+LI', 'P', 'P+LI', 'PG', 'PG+LI', 'IG']
CHECKPOINT_SHA = 'd2de6a559fdf6d3891bedff0dd855d438e6907d253050857640c63a64db23d93'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2)


def payload_sha(inst):
    return hashlib.sha256(json.dumps([inst[k] for k in
        ('rho','eps','tau_im','cost_im','out_cost')], separators=(',', ':')).encode()).hexdigest()


def audit(inst, result):
    metrics = validate_solution(inst['rho'], inst['eps'], inst['tau_im'], inst['cost_im'],
                                inst['out_cost'], result['alloc'], result['starts'])
    assert metrics['total_cost'] == result['total_cost']
    return metrics


def prepare():
    """Freeze all inputs, compatible references, source hashes and the split."""
    h = Path('/home/dz5430')
    train = h/'cost_policy_round3_wg_full200_20260921/no_forced_20260921/artifacts/instance_split.csv'
    training = list(csv.DictReader(train.open()))
    train_ids = {r['instance_id'] for r in training}
    train_pairs = {r['pair_id'] for r in training}
    assert len(training) == 30000
    checkpoint = ROOT/'WG3_dagger.pth'
    assert digest(checkpoint) == CHECKPOINT_SHA
    all_records, sources = [], {}
    for n in (60, 80, 100, 120, 200):
        revised = n in (100, 120)
        base = (h/f'typeA_benchmark_replacements_20260917/Cluster/revised_benchmark_by_size/n{n}'
                if revised else h/('typeA_cost_200_mip_20260915/Cluster' if n == 200
                                   else 'typeA_cost_full_mip_20260915/Cluster'))
        source_files = {}
        if revised:
            mf = json.loads((base/'manifest.json').read_text())
            for name, sha in mf['files_sha256'].items():
                assert digest(base/name) == sha, name
            version = mf['dataset_version']
            selected = json.loads((base/'provenance/selected_results.json').read_text())
            source_files['manifest.json'] = digest(base/'manifest.json')
        else:
            version = f'typeA-original-n{n}-20260915'
        source_files['instance_index.csv'] = digest(base/'instance_index.csv')
        index = [r for r in csv.DictReader((base/'instance_index.csv').open()) if int(r['n']) == n]
        assert len(index) == 1200
        inputs = {}
        for idx in index:
            uid = idx['instance_id']
            if idx['file'] not in inputs:
                path = base/idx['file'] if revised else base/'instances'/idx['file']
                inputs[idx['file']] = list(csv.DictReader(path.open()))
                source_files[str(path.relative_to(base))] = digest(path)
            raw = inputs[idx['file']][int(idx['row_index'])]
            assert raw['instance_id'] == uid and raw['split'] == 'evaluation'
            inst = parse_instance_row(raw)
            sha = payload_sha(inst)
            assert sha == idx['payload_sha256']
            assert uid not in train_ids and raw['pair_id'] not in train_pairs
            alternatives, refs = [], []
            if revised:
                wrapped = selected[uid]
                assert wrapped['input_sha256'] == sha
                alternatives.append(wrapped['result'])
                refs.append(dict(path=str(base/'provenance/selected_results.json'), result=wrapped))
            else:
                for path in [base/'results'/(uid+'.json'),
                             h/'typeA_cost_optimal_20260916/Cluster/results'/(uid+'.cost.json')]:
                    if path.exists():
                        wrapped = json.loads(path.read_text())
                        assert wrapped['input_sha256'] == sha
                        result = wrapped['result'] if 'result' in wrapped else wrapped['objectives']['cost']
                        alternatives.append(result)
                        refs.append(dict(path=str(path), sha256=digest(path), result=result))
            assert alternatives
            for r in alternatives:
                audit(inst, r)
                assert r['ub'] == r['total_cost'] and r['lb'] <= r['ub']
                assert bool(r['proven_optimal']) == (r['lb'] == r['ub'])
            best = min(alternatives, key=lambda r: r['ub'])
            lb, ub = max(r['lb'] for r in alternatives), best['ub']
            assert 0 < lb <= ub
            assert n == 200 or lb == ub
            all_records.append(dict(instance_id=uid, pair_id=raw['pair_id'], n=n, m=int(idx['m']),
                band=idx['band'], release_mode=idx['release_mode'], dataset_version=version,
                payload_sha256=sha, inst=inst, reference_cost=ub, reference_lb=lb,
                proven=lb == ub, reference_alloc=best['alloc'], reference_starts=best['starts'],
                reference_sources=refs))
        sources[str(n)] = dict(root=str(base), dataset_version=version, files_sha256=source_files)
    assert len(all_records) == len({r['instance_id'] for r in all_records}) == 6000
    assert len({r['payload_sha256'] for r in all_records}) == 6000
    cells = defaultdict(list)
    for r in all_records:
        cells[(r['n'], r['m'], r['band'], r['release_mode'])].append(r)
    assert len(cells) == 120 and all(len(v) == 50 for v in cells.values())
    data = ROOT/'data'; data.mkdir(exist_ok=True)
    shards = []
    for key, rows in sorted(cells.items()):
        rows.sort(key=lambda r: r['instance_id'])
        for start in (0, 25):
            path = data/f'shard_{len(shards):03d}.json'
            write_json(path, rows[start:start+25])
            shards.append(dict(shard=len(shards), file=path.name, sha256=digest(path), cell=key, count=25))
    write_json(ROOT/'manifest.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        instances=6000, checkpoint=str(checkpoint), checkpoint_sha256=CHECKPOINT_SHA,
        training_split_sha256=digest(train), train_and_validation_id_pair_disjoint=True,
        sources=sources, shards=shards, methods=METHODS, decode='nondelay', cpu_threads=1,
        heuristic='best of EDD, savings, density, regret; full construction',
        local_improvement='deterministic VND: regret refill, relocation, kept/out exchange, machine swap',
        local_improvement_seconds=2.0, cp_time_seconds=1.0, cp_max_calls=40,
        timing='PG includes initial P witness; +LI adds two-second maximum VND allowance; setup/model load excluded',
        iterated_greedy=dict(seconds=2.0, iterations=100, seed=42, role='separate contextual baseline'),
        proven_by_size=dict(Counter(str(r['n']) for r in all_records if r['proven']))))
    print('PREPARED: 6000 instances / 240 balanced shards', flush=True)


def solve_case(inst, ranker):
    """Generate seven audited schedules without access to labels/references."""
    from pms_cost_env import PMSCostEnv
    from cp_commitment_veto import Commitment, rollout_with_veto
    results = {}
    h = solve_heuristic(**inst, method='multistart', time_limit=None)
    results['H'] = dict(h, construction_s=h['wall_s'], local_s=0., cp_s=0., cp_calls=0)
    args = dict(rho=inst['rho'], eps=inst['eps'], tau=inst['tau_im'],
                cost=inst['cost_im'], out_cost=inst['out_cost'])
    started = time.perf_counter()
    ranker.prepare(0, args)
    env = PMSCostEnv(**args)
    ranking = lambda e: ranker.rankings([0], [e])[0]
    rollout_with_veto(env, ranking, None, 'nondelay', 0., 0, defaultdict(int))
    ptime = time.perf_counter()-started
    env.verify_solution()
    p = dict(alloc=list(env.alloc), starts=list(env.starts), total_cost=env.total_cost,
             wall_s=ptime, construction_s=ptime, local_s=0., cp_s=0., cp_calls=0)
    results['P'] = p
    # Reuse the exact P witness instead of recomputing an identical first pass.
    # Its full runtime is still charged to PG, matching root_plan(policy).
    started = time.perf_counter()
    env = PMSCostEnv(**args)
    kept = {k for k, a in enumerate(p['alloc']) if a > 0}
    commitment = Commitment(env, kept, {k:p['alloc'][k] for k in kept},
                            {k:p['starts'][k] for k in kept})
    counters = defaultdict(int)
    rollout_with_veto(env, ranking, commitment, 'nondelay', 1., 40, counters, grow_on_outsource=True)
    pgtime = ptime+time.perf_counter()-started
    env.verify_solution()
    assert all(env.alloc[k] > 0 for k in commitment.initial | commitment.grown)
    results['PG'] = dict(alloc=list(env.alloc), starts=list(env.starts), total_cost=env.total_cost,
        wall_s=pgtime, construction_s=pgtime, local_s=0., witness_cost=p['total_cost'],
        n_grown=len(commitment.grown), cp_s=counters['cp_s'], cp_calls=counters['cp_calls'], counters=dict(counters))
    for method in ('H', 'P', 'PG'):
        seed = results[method]
        improved = improve_schedule(**inst, alloc=seed['alloc'], starts=seed['starts'], time_limit=2.)
        results[method+'+LI'] = dict(improved, local_s=improved['wall_s'],
            wall_s=seed['wall_s']+improved['wall_s'], construction_s=seed['wall_s'],
            cp_s=seed['cp_s'], cp_calls=seed['cp_calls'])
    ig = solve_heuristic(**inst, method='iterated_greedy', time_limit=2., seed=42, iterations=100)
    results['IG'] = dict(ig, construction_s=ig['wall_s'], local_s=0., cp_s=0., cp_calls=0)
    for result in results.values():
        result.update(audit(inst, result), verified=True)
    return results


def preflight():
    import subprocess
    import torch
    from diagnose_rollouts import TorchRanker
    torch.set_num_threads(1)
    subprocess.run(['python', '-m', 'pytest', '-q', str(Path(__file__).with_name('test_cost_heuristics.py'))], check=True)
    assert digest(ROOT/'WG3_dagger.pth') == CHECKPOINT_SHA
    ranker = TorchRanker(str(ROOT/'WG3_dagger.pth'), 'cpu')
    inst = dict(rho=[0,1], eps=[10,2], tau_im=[[4,20],[1,20]], cost_im=[[2,7],[2,7]], out_cost=[10,10])
    result = solve_case(inst, ranker)
    assert set(result) == set(METHODS)
    for start in ('H','P','PG'):
        assert result[start+'+LI']['total_cost'] <= result[start]['total_cost']
    write_json(ROOT/'preflight.json', dict(passed=True, costs={m:r['total_cost'] for m,r in result.items()},
        torch=torch.__version__, checkpoint_sha256=CHECKPOINT_SHA))
    print('PREFLIGHT PASSED', flush=True)


def evaluate():
    import torch
    from diagnose_rollouts import TorchRanker
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    shard = int(os.environ['SLURM_ARRAY_TASK_ID'])
    mf = json.loads((ROOT/'manifest.json').read_text())
    spec = mf['shards'][shard]
    path = ROOT/'data'/spec['file']
    assert digest(path) == spec['sha256'] and digest(ROOT/'WG3_dagger.pth') == CHECKPOINT_SHA
    ranker = TorchRanker(str(ROOT/'WG3_dagger.pth'), 'cpu')
    rows = json.loads(path.read_text())
    dest = ROOT/'results'; dest.mkdir(exist_ok=True)
    with (dest/f'shard_{shard:03d}.jsonl').open('x') as f:
        for rec in rows:
            result = solve_case(rec['inst'], ranker)
            for method in METHODS:
                r = result[method]
                assert r['total_cost'] >= rec['reference_lb'], 'Cost violates a certified lower bound'
                metadata = {k:v for k,v in rec.items() if k not in
                            ('inst','reference_alloc','reference_starts','reference_sources')}
                output = dict(metadata, method=method, result=r, shard=shard,
                    node=os.environ.get('SLURMD_NODENAME'), slurm_job=os.environ.get('SLURM_JOB_ID'))
                f.write(json.dumps(output)+'\n')
            f.flush()
            print(rec['instance_id'], {m:r['total_cost'] for m,r in result.items()}, flush=True)
    write_json(dest/f'shard_{shard:03d}.done.json', dict(instances=len(rows), rows=len(rows)*len(METHODS),
        sha256=digest(dest/f'shard_{shard:03d}.jsonl')))


def aggregate():
    import pandas as pd
    mf = json.loads((ROOT/'manifest.json').read_text())
    records = []
    for spec in mf['shards']:
        stem = f"shard_{spec['shard']:03d}"
        done = json.loads((ROOT/'results'/(stem+'.done.json')).read_text())
        path = ROOT/'results'/(stem+'.jsonl')
        assert digest(path) == done['sha256'] and done['rows'] == 175
        expected = {r['instance_id'] for r in json.loads((ROOT/'data'/spec['file']).read_text())}
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        assert {(r['instance_id'],r['method']) for r in raw} == {(i,m) for i in expected for m in METHODS}
        assert len(raw) == 175
        for row in raw:
            result = row.pop('result')
            row.update({k:result.get(k,0) for k in ('total_cost','n_outsourced','wall_s','local_s','construction_s','cp_s','cp_calls')})
            row['gap_pct'] = 100*(row['total_cost']-row['reference_cost'])/row['reference_cost']
            records.append(row)
    df = pd.DataFrame(records)
    assert len(df) == 8400 and not df.duplicated(['instance_id','method']).any()
    costs = df.pivot(index='instance_id', columns='method', values='total_cost')
    for m in ('H','P','PG'):
        assert (costs[m+'+LI'] <= costs[m]).all()
    out = ROOT/'summary'; out.mkdir(exist_ok=True)
    df.to_csv(out/'per_instance.csv', index=False)
    df['vs_heuristic_pct'] = [100*(c-costs.loc[i,'H'])/costs.loc[i,'H'] for i,c in zip(df.instance_id,df.total_cost)]
    df['vs_heuristic_li_pct'] = [100*(c-costs.loc[i,'H+LI'])/costs.loc[i,'H+LI'] for i,c in zip(df.instance_id,df.total_cost)]
    aggregates = dict(instances=('instance_id','count'), gap_pct=('gap_pct','mean'),
        median_gap_pct=('gap_pct','median'), p90_gap_pct=('gap_pct',lambda x:x.quantile(.9)),
        wall_s=('wall_s','mean'), local_s=('local_s','mean'), cp_s=('cp_s','mean'),
        cp_calls=('cp_calls','mean'), n_outsourced=('n_outsourced','mean'),
        vs_heuristic_pct=('vs_heuristic_pct','mean'), vs_heuristic_li_pct=('vs_heuristic_li_pct','mean'))
    for suffix, subset in [('all',df),('proven_only',df[df.proven])]:
        for name, keys in [('size_band',['n','band']),('size_machine_band',['n','m','band']),
                           ('full_class',['n','m','band','release_mode']),('size',['n'])]:
            subset.groupby(keys+['method']).agg(**aggregates).to_csv(out/(name+'_'+suffix+'.csv'))
    paired = []
    for key, group in df.groupby(['n','band']):
        p = group.pivot(index='instance_id',columns='method',values='total_cost')
        for a,b in [('H','H+LI'),('P','P+LI'),('PG','PG+LI'),('H','P'),('H','PG'),
                    ('H+LI','P+LI'),('H+LI','PG+LI'),('P','PG'),('P+LI','PG+LI')]:
            delta = p[b]-p[a]
            paired.append(dict(n=key[0],band=key[1],reference=a,challenger=b,instances=len(p),
                wins=int((delta<0).sum()),ties=int((delta==0).sum()),losses=int((delta>0).sum()),
                mean_relative_cost_pct=float((100*delta/p[a]).mean())))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv', index=False)
    write_json(out/'complete.json', dict(instances=1200,rows=8400,feasible_schedules=8400,
        checkpoint_sha256=CHECKPOINT_SHA,proven_by_size=mf['proven_by_size'],all_local_improvements_nonworsening=True))
    print(df.groupby(['n','band','method']).gap_pct.mean().unstack().round(3).to_string())


if __name__ == '__main__':
    phase = os.environ['COST_COMPARE_PHASE']
    assert phase in ('preflight','prepare','evaluate','aggregate')
    globals()[phase]()
