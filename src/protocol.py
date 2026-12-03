"""Serial, single-instance CPU timing of unchanged frozen scheduling methods."""
import argparse
from collections import Counter, defaultdict
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
OLD = PROJECT / 'outputs/dagger_test_comparison_20260922/local_run'
NEW = PROJECT / 'outputs/n200_revised_comparison_20260922/WG3_dagger'
BASE = PROJECT / 'outputs/n200_revised_comparison_20260922/B1_ref'
METHODS = ['H', 'H+LI', 'B1', 'B1+LI', 'DAgger', 'DAgger+LI', 'IG100']
SEED = 20260923
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['COST_FEATURE_VERSION'] = 'v2'
sys.path.insert(0, str(ROOT / 'frozen_code'))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(temp, path)


def payload(inst):
    return hashlib.sha256(json.dumps([inst[k] for k in
        ('rho', 'eps', 'tau_im', 'cost_im', 'out_cost')], separators=(',', ':')).encode()).hexdigest()


def prepare():
    assert not (ROOT / 'manifest.json').exists(), 'Panel already frozen'
    for folder in ('frozen_code', 'results', 'sessions'):
        (ROOT / folder).mkdir(exist_ok=True)
    execution = json.loads((NEW / 'execution_manifest.json').read_text())
    for name, expected in execution['source_sha256'].items():
        assert sha(NEW / 'frozen_code' / name) == expected, name
        shutil.copy2(NEW / 'frozen_code' / name, ROOT / 'frozen_code' / name)
    for source, filename in [(NEW, 'WG3_dagger.pth'), (BASE, 'B1_ref.pth')]:
        mf = json.loads((source / 'manifest.json').read_text())
        assert sha(source / filename) == mf['checkpoint_sha256']
        shutil.copy2(source / filename, ROOT / filename)
    cells = defaultdict(list)
    sources = {}
    for source in (OLD, NEW):
        mf = json.loads((source / 'manifest.json').read_text())
        sources[str(source)] = sha(source / 'manifest.json')
        for shard in mf['shards']:
            if source == OLD and shard['cell'][0] == 200:
                continue
            path = source / 'data' / shard['file']
            assert sha(path) == shard['sha256']
            for rec in json.loads(path.read_text()):
                assert rec['proven'] and rec['reference_cost'] == rec['reference_lb']
                assert payload(rec['inst']) == rec['payload_sha256']
                key = (rec['n'], rec['m'], rec['band'], rec['release_mode'])
                cells[key].append(rec)
    assert len(cells) == 120 and set(map(len, cells.values())) == {50}
    # Select by salted ID hash, without reading method costs or historical runtimes.
    panel = [min(cells[k], key=lambda r: hashlib.sha256(
        f'{SEED}|{r["instance_id"]}'.encode()).hexdigest()) for k in sorted(cells)]
    assert len({r['instance_id'] for r in panel}) == 120
    write(ROOT / 'panel.json', panel)
    expected = defaultdict(dict)
    paths = [
        (OLD / 'summary/per_instance.csv', 'DAgger'),
        (NEW / 'summary/per_instance.csv', 'DAgger'),
        (PROJECT / 'outputs/starting_schedule_comparison_20260921/local_run/summary/per_instance.csv', 'B1'),
        (BASE / 'summary/per_instance.csv', 'B1')]
    selected = {r['instance_id']: r for r in panel}
    for path, label in paths:
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                uid = row['instance_id']
                if uid not in selected or row['payload_sha256'] != selected[uid]['payload_sha256']:
                    continue
                if row['method'] in ('H', 'P'):
                    name = 'H' if row['method'] == 'H' else label
                    value = int(row['total_cost'])
                    assert name not in expected[uid] or expected[uid][name] == value
                    expected[uid][name] = value
    for rec in panel:
        uid = rec['instance_id']
        assert set(expected[uid]) == {'H', 'B1', 'DAgger'}
        if rec['n'] == 200:
            path = PROJECT / 'outputs/n200_ig_full_20260922/results' / f'{uid}.json'
            result = json.loads(path.read_text())
            assert result['payload_sha256'] == rec['payload_sha256']
            expected[uid]['IG100'] = result['results']['IG100']['total_cost']
    write(ROOT / 'expected_costs.json', expected)
    schedule = []
    rng = random.Random(SEED)
    for rep in range(3):
        order = list(range(len(panel)))
        rng.shuffle(order)
        for index in order:
            methods = METHODS.copy()
            rng.shuffle(methods)
            for method in methods:
                schedule.append(dict(trial=len(schedule), panel_index=index,
                                     repetition=rep, method=method))
    write(ROOT / 'schedule.json', schedule)
    tracked = [ROOT / 'benchmark.py', ROOT / 'panel.json', ROOT / 'schedule.json',
               ROOT / 'expected_costs.json', ROOT / 'WG3_dagger.pth', ROOT / 'B1_ref.pth',
               *sorted((ROOT / 'frozen_code').glob('*.py'))]
    write(ROOT / 'manifest.json', dict(created_utc=now(), instances=120, trials=len(schedule),
        repetitions=3, methods=METHODS, selection_seed=SEED,
        selection='One salted-ID-hash-selected case per n/m/band/release cell; no outcome selection',
        sizes=[60,80,100,120,200], workers=1, threads=1, device='cpu',
        ig=dict(iterations=100, seed=42, time_limit=None, destroy_fraction=.15, rcl=3, temperature=.05),
        li_seconds=2., decode='nondelay', sources=sources,
        files_sha256={str(p.relative_to(ROOT)): sha(p) for p in tracked},
        timing='Outer wall and process CPU timer: input preparation, construction, optional LI, and final feasibility audit. '
               'Input file I/O, Python/library startup, resident checkpoint loading, and reporting excluded. '
               'Each +LI trial independently reruns and includes its own constructor. No batched throughput.' ))
    print('Frozen 120 balanced cases and 2520 trials', flush=True)


def verify():
    mf = json.loads((ROOT / 'manifest.json').read_text())
    for path, expected in mf['files_sha256'].items():
        assert sha(ROOT / path) == expected, path
    return mf


def load_models():
    import torch
    from diagnose_rollouts import TorchRanker
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models, times = {}, {}
    for name, file in [('B1','B1_ref.pth'), ('DAgger','WG3_dagger.pth')]:
        start = time.perf_counter()
        models[name] = TorchRanker(str(ROOT / file), 'cpu')
        times[name] = time.perf_counter() - start
    return models, dict(load_seconds=times, torch=torch.__version__, python=sys.version,
                       executable=sys.executable, threads=torch.get_num_threads(),
                       interop_threads=torch.get_num_interop_threads())


def system_ticks():
    values = [ctypes.c_ulonglong() for _ in range(3)]
    if os.name == 'nt' and ctypes.windll.kernel32.GetSystemTimes(*[ctypes.byref(v) for v in values]):
        return [v.value for v in values]  # idle, kernel (includes idle), user
    return None


def power():
    class Status(ctypes.Structure):
        _fields_ = [('ac',ctypes.c_ubyte),('flag',ctypes.c_ubyte),('percent',ctypes.c_ubyte),
                    ('reserved',ctypes.c_ubyte),('life',ctypes.c_ulong),('full',ctypes.c_ulong)]
    value = Status()
    if os.name == 'nt' and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(value)):
        return dict(ac=value.ac, battery_percent=value.percent)
    return {}


def solve(inst, method, models):
    from cost_heuristics import solve_heuristic, improve_schedule
    from pms_cost_env import PMSCostEnv
    from cp_commitment_veto import rollout_with_veto
    from pms_cost_validation import validate_solution
    start, cpu = time.perf_counter(), time.process_time()
    base = method.replace('+LI', '')
    if base in ('H', 'IG100'):
        result = solve_heuristic(**inst, method='multistart' if base == 'H' else 'iterated_greedy',
                                time_limit=None, seed=42, iterations=100,
                                destroy_fraction=.15, rcl=3, temperature=.05)
    else:
        ranker = models[base]
        args = dict(rho=inst['rho'], eps=inst['eps'], tau=inst['tau_im'],
                    cost=inst['cost_im'], out_cost=inst['out_cost'])
        ranker.prepare(0, args)
        env = PMSCostEnv(**args)
        ranking = lambda e: ranker.rankings([0], [e])[0]
        rollout_with_veto(env, ranking, None, 'nondelay', 0., 0, defaultdict(int))
        env.verify_solution()
        result = dict(alloc=list(env.alloc), starts=list(env.starts), total_cost=int(env.total_cost))
    construction_s = time.perf_counter() - start
    seed_cost = result['total_cost']
    local_s = 0.
    if method.endswith('+LI'):
        ls = time.perf_counter()
        result = improve_schedule(**inst, alloc=result['alloc'], starts=result['starts'], time_limit=2.)
        local_s = time.perf_counter() - ls
        assert result['total_cost'] <= seed_cost
    checked = validate_solution(inst['rho'], inst['eps'], inst['tau_im'], inst['cost_im'],
                                inst['out_cost'], result['alloc'], result['starts'])
    assert checked['total_cost'] == result['total_cost']
    wall, cpu_s = time.perf_counter()-start, time.process_time()-cpu
    return dict(result=result, wall_s=wall, cpu_s=cpu_s, construction_s=construction_s,
                local_s=local_s, seed_cost=seed_cost)


def audit(rec, method, measured, expected):
    result = measured['result']
    assert result['total_cost'] >= rec['reference_cost']
    base = method.replace('+LI', '')
    if base in expected[rec['instance_id']]:
        assert measured['seed_cost'] == expected[rec['instance_id']][base], (rec['instance_id'], method)
    if method == 'IG100':
        assert result['stats']['constructions'] == 4
        assert result['stats']['iterations'] == 100
        assert result['time_limit_s'] is None and not result['time_limit_reached']


def preflight():
    verify()
    panel = json.loads((ROOT / 'panel.json').read_text())
    expected = json.loads((ROOT / 'expected_costs.json').read_text())
    models, info = load_models()
    rows = []
    # Real-instance regression: both checkpoints and the heuristic must reproduce saved costs.
    for n in (60,80,100,120,200):
        rec = next(r for r in panel if r['n'] == n)
        for method in ('H', 'B1', 'DAgger'):
            out = solve(rec['inst'], method, models)
            audit(rec, method, out, expected)
            rows.append(dict(n=n, method=method, wall_s=out['wall_s'], cost=out['result']['total_cost']))
    tiny = dict(rho=[0,1], eps=[10,2], tau_im=[[4,20],[1,20]],
                cost_im=[[2,7],[2,7]], out_cost=[10,10])
    for method in METHODS:
        out = solve(tiny, method, models)
        if method == 'IG100':
            assert out['result']['stats']['iterations'] == 100
    write(ROOT / 'preflight.json', dict(passed=True, utc=now(), real_regressions=rows, runtime=info))
    print(json.dumps(rows), flush=True)


def summarize():
    panel = json.loads((ROOT / 'panel.json').read_text())
    rows = []
    for path in sorted((ROOT / 'results').glob('*.json')):
        out = json.loads(path.read_text())
        rec = panel[out['panel_index']]
        result = out['measured']['result']
        rows.append(dict(trial=out['trial'], instance_id=rec['instance_id'], n=rec['n'], m=rec['m'],
            band=rec['band'], release_mode=rec['release_mode'], method=out['method'], repetition=out['repetition'],
            wall_s=out['measured']['wall_s'], cpu_s=out['measured']['cpu_s'],
            construction_s=out['measured']['construction_s'], local_s=out['measured']['local_s'],
            total_cost=result['total_cost'], gap_pct=100*(result['total_cost']/rec['reference_cost']-1),
            quality_flag=out['quality_flag'], system_busy_pct=out['system_busy_pct']))
    if not rows:
        return
    with (ROOT / 'per_trial.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['instance_id'], row['method'])].append(row)
    complete = []
    for key, trials in grouped.items():
        assert len({r['repetition'] for r in trials}) == len(trials)
        if len(trials) != 3:
            continue
        row = {k:trials[0][k] for k in ('instance_id','n','m','band','release_mode','method')}
        row.update(median_wall_s=statistics.median(r['wall_s'] for r in trials),
            median_cpu_s=statistics.median(r['cpu_s'] for r in trials),
            mean_gap_pct=statistics.mean(r['gap_pct'] for r in trials),
            flagged_trials=sum(bool(r['quality_flag']) for r in trials),
            min_wall_s=min(r['wall_s'] for r in trials), max_wall_s=max(r['wall_s'] for r in trials))
        complete.append(row)
    if complete:
        with (ROOT / 'per_instance.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(complete[0])); writer.writeheader(); writer.writerows(complete)
    text = ['# Controlled serial CPU timing', '',
        f'Completed {len(rows)}/2520 trials; {len(complete)}/840 instance-method groups have all three repetitions.', '',
        'One worker, one CPU thread, resident models, independent single-instance calls. Timings include static '
        'features, decoding, optional local improvement, and final verification. Model loading and file I/O excluded. '
        'IG completes 100 iterations with seed 42 and no time cap. LI retains the existing additional two-second cap. '
        'Repeated timing uses the same search seed; this is not a search-seed robustness study.', '',
        'Values below are means of each instance\'s median of three wall times. Partial cells are omitted. '
        'The 120-case panel measures latency; retain the full benchmark for headline solution quality.', '']
    summaries = []
    for field, title in [('n','Job size'),('band','Deadline band'),('m','Machines')]:
        text += [f'## By {title.lower()}', '', '| Group | ' + ' | '.join(METHODS) + ' |',
                 '| --- | ' + ' | '.join(['---:']*len(METHODS)) + ' |']
        for value in sorted({r[field] for r in panel}):
            count = sum(r[field] == value for r in panel)
            cells = [[r for r in complete if r[field] == value and r['method'] == method] for method in METHODS]
            if any(len(cell) != count for cell in cells):
                continue
            text.append('| ' + str(value) + ' | ' + ' | '.join(
                f'{statistics.mean(r["median_wall_s"] for r in cell):.4f}' for cell in cells) + ' |')
            for method, cell in zip(METHODS, cells):
                summaries.append(dict(grouping=field, group=value, method=method, instances=count,
                    mean_median_wall_s=statistics.mean(r['median_wall_s'] for r in cell),
                    mean_median_cpu_s=statistics.mean(r['median_cpu_s'] for r in cell),
                    mean_gap_pct=statistics.mean(r['mean_gap_pct'] for r in cell),
                    flagged_trials=sum(r['flagged_trials'] for r in cell)))
        text.append('')
    text += [f'Flagged measurements retained: {sum(bool(r["quality_flag"]) for r in rows)}. '
             'Flags identify battery operation, system-wide CPU load above 20%, or CPU/wall below 0.65 '
             'on measurements longer than 0.5 s; they require review, not automatic deletion.', '']
    (ROOT / 'RESULTS.md').write_text('\n'.join(text), encoding='utf-8')
    if summaries:
        with (ROOT / 'grouped_results.csv').open('w', newline='', encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)


def run():
    mf = verify()
    assert json.loads((ROOT / 'preflight.json').read_text())['passed']
    panel = json.loads((ROOT / 'panel.json').read_text())
    schedule = json.loads((ROOT / 'schedule.json').read_text())
    expected = json.loads((ROOT / 'expected_costs.json').read_text())
    manifest_sha = sha(ROOT / 'manifest.json')
    lock = ROOT / 'driver.lock'
    with lock.open('x') as f:
        json.dump(dict(pid=os.getpid(), started_utc=now()), f)
    completed = 0
    start_run = time.perf_counter()
    session = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{os.getpid()}'
    def progress(state, active=None, error=None):
        write(ROOT / 'progress.json', dict(state=state, updated_utc=now(), completed=completed,
            total=mf['trials'], pid=os.getpid(), session=session, active=active,
            session_elapsed_s=time.perf_counter()-start_run, error=error))
    try:
        progress('loading')
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        models, info = load_models()
        info.update(utc=now(), host=platform.node(), platform=platform.platform(),
                    logical_cpus=os.cpu_count(), power=power(), pid=os.getpid())
        write(ROOT / 'sessions' / f'{session}.json', info)
        # Discard one real 60-job warmup for every method before timed trials.
        warm = next(r for r in panel if r['n'] == 60)
        for method in METHODS:
            audit(warm, method, solve(warm['inst'], method, models), expected)
        for task in schedule:
            path = ROOT / 'results' / f'{task["trial"]:04d}.json'
            rec = panel[task['panel_index']]
            if path.exists():
                saved = json.loads(path.read_text())
                assert saved['manifest_sha256'] == manifest_sha
                assert all(saved[k] == v for k,v in task.items())
                audit(rec, task['method'], saved['measured'], expected)
                completed += 1
                continue
            while power().get('ac') == 0:
                progress('waiting_for_ac_power', task)
                time.sleep(10)
            progress('running', dict(task, instance_id=rec['instance_id']))
            power_before = power()
            ticks_before = system_ticks()
            measured = solve(rec['inst'], task['method'], models)
            ticks_after = system_ticks()
            power_after = power()
            audit(rec, task['method'], measured, expected)
            busy = None
            if ticks_before and ticks_after:
                delta = [b-a for a,b in zip(ticks_before,ticks_after)]
                total = delta[1]+delta[2]
                busy = 100*(1-delta[0]/total) if total else None
            flags = []
            if power_before.get('ac') == 0 or power_after.get('ac') == 0:
                flags.append('battery')
            if busy is not None and busy > 20:
                flags.append('system_load')
            if measured['wall_s'] > .5 and measured['cpu_s']/measured['wall_s'] < .65:
                flags.append('cpu_wall_ratio')
            write(path, dict(task, instance_id=rec['instance_id'], payload_sha256=rec['payload_sha256'],
                manifest_sha256=manifest_sha, session=session, completed_utc=now(),
                measured=measured, power_before=power_before, power_after=power_after,
                system_busy_pct=busy, quality_flag=';'.join(flags)))
            completed += 1
            progress('running')
            if completed % 7 == 0:
                summarize()
                print(f'{now()} {completed}/{len(schedule)} complete', flush=True)
        summarize()
        progress('complete')
        write(ROOT / 'complete.json', dict(utc=now(), trials=completed, manifest_sha256=manifest_sha))
    except BaseException:
        progress('failed', error=traceback.format_exc())
        raise
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','preflight','run','summarize'])
    args = parser.parse_args()
    globals()[args.action]()
