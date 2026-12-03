"""Independent correctness checks; no CP, MIP, torch or sealed test data."""
import csv
import itertools
import json
import random

import pytest

from cost_heuristics import (Budget, METHODS, Problem, _exchange_kept_out, _place,
                             _profile, main, parse_instance_row, solve_heuristic)
from pms_cost_validation import validate_solution
from cost_heuristics import improve_schedule


def test_warm_start_exchange_and_no_mutation():
    inst = dict(rho=[0, 0], eps=[1, 1], tau_im=[[1], [1]],
                cost_im=[[7], [2]], out_cost=[10, 10])
    alloc, starts = [1, 0], [0, -1]
    result = improve_schedule(**inst, alloc=alloc, starts=starts, time_limit=None)
    assert result['initial_cost'] == 17 and result['total_cost'] == 12
    assert result['alloc'] == [0, 1]
    assert alloc == [1, 0] and starts == [0, -1]


def test_warm_start_zero_budget_preserves_idle_schedule():
    inst = dict(rho=[0], eps=[10], tau_im=[[2]], cost_im=[[2]], out_cost=[10])
    result = improve_schedule(**inst, alloc=[1], starts=[5], time_limit=0)
    assert result['alloc'] == [1] and result['starts'] == [5]
    assert result['improvement'] == 0


def test_warm_start_rejects_infeasible_seed():
    with pytest.raises(ValueError, match='overlap'):
        improve_schedule([0, 0], [5, 5], [[2], [2]], [[2], [2]], [10, 10],
                         [1, 1], [0, 1])


def test_warm_start_refill_recovers_deliberate_wait():
    result = improve_schedule(**WAIT, alloc=[0, 1], starts=[-1, 1], time_limit=None)
    assert result['total_cost'] == exact_enumeration(WAIT) == 4


WAIT = dict(rho=[0, 1], eps=[10, 2], tau_im=[[4, 20], [1, 20]],
            cost_im=[[2, 7], [2, 7]], out_cost=[10, 10])


def exact_enumeration(inst):
    """Tiny oracle: enumerate every assignment and per-machine permutation."""
    n, m = len(inst['rho']), len(inst['tau_im'][0])
    best = sum(inst['out_cost'])
    for alloc in itertools.product(range(m + 1), repeat=n):
        cost = sum(inst['out_cost'][i] if j == 0 else inst['cost_im'][i][j-1]
                   for i, j in enumerate(alloc))
        if cost >= best:
            continue
        feasible = True
        for j in range(m):
            jobs = [i for i, a in enumerate(alloc) if a == j + 1]
            for seq in itertools.permutations(jobs):
                end = 0
                for i in seq:
                    end = max(end, inst['rho'][i]) + inst['tau_im'][i][j]
                    if end > inst['eps'][i]:
                        break
                else:
                    break
            else:
                feasible = False
                break
        if feasible:
            best = cost
    return best


@pytest.mark.parametrize('method', METHODS)
def test_deliberate_idle_and_exact_deadline(method):
    result = solve_heuristic(**WAIT, method=method, time_limit=None, iterations=4)
    assert result['total_cost'] == exact_enumeration(WAIT) == 4
    assert result['starts'] == [2, 1]
    assert result['alloc'] == [1, 1]


def test_swap_kept_set_not_only_grow():
    problem = Problem.from_arrays([0, 0], [1, 1], [[1], [1]], [[7], [2]], [10, 10])
    result = _exchange_kept_out(problem, [[0]], Budget(0, None))
    assert result == [[1]]  # 17 -> 12; both cannot fit


def test_schedule_reachable_by_actual_policy_environment():
    from pms_cost_env import PMSCostEnv, replay_solution
    result = solve_heuristic(**WAIT, method='vnd', time_limit=None)
    env = PMSCostEnv(WAIT['rho'], WAIT['eps'], WAIT['tau_im'], WAIT['cost_im'], WAIT['out_cost'])
    report = replay_solution(env, result['alloc'], result['starts'], canonical='semi_active')
    assert report['cost'] == result['total_cost']
    assert report['assignment_exact'] and report['starts_exact']


@pytest.mark.parametrize('method', METHODS)
def test_bad_or_impossible_assignments_outsource(method):
    inst = dict(rho=[0, 3, 0], eps=[5, 2, 0], tau_im=[[1], [1], [1]],
                cost_im=[[11], [0], [0]], out_cost=[10, 2, 0])
    result = solve_heuristic(**inst, method=method, time_limit=None, iterations=3)
    assert result['alloc'] == [0, 0, 0]
    assert result['starts'] == [-1, -1, -1]
    assert result['total_cost'] == 12


def test_insertion_bounds_against_independent_full_sequence_check():
    rng = random.Random(713)
    checked = 0
    for _ in range(120):
        n = 7
        r = [rng.randrange(8) for _ in range(n)]
        d = [rng.randrange(4, 20) for _ in range(n)]
        p = [[rng.randrange(1, 5)] for _ in range(n)]
        problem = Problem.from_arrays(r, d, p, [[1]] * n, [10] * n)
        seq = rng.sample(range(n-1), rng.randrange(n))
        if _profile(problem, 0, seq) is None:
            continue
        feasible_positions = []
        for k in range(len(seq)+1):
            trial = seq[:k] + [n-1] + seq[k:]
            end = 0
            valid = True
            for i in trial:
                start = max(end, r[i])
                end = start + p[i][0]
                if end > d[i]:
                    valid = False
                    break
            if valid:
                feasible_positions.append(k)
        found = _place(problem, 0, seq, n-1)
        assert (found is not None) == bool(feasible_positions)
        if found:
            assert found[2] in feasible_positions
        checked += 1
    assert checked >= 30


def test_random_solutions_against_exhaustive_optima():
    rng = random.Random(419)
    for _ in range(12):
        n, m = 5, 2
        inst = dict(rho=[rng.randrange(5) for _ in range(n)],
                    eps=[rng.randrange(3, 13) for _ in range(n)],
                    tau_im=[[rng.randrange(1, 6) for _ in range(m)] for _ in range(n)],
                    cost_im=[[rng.randrange(0, 14) for _ in range(m)] for _ in range(n)],
                    out_cost=[rng.randrange(0, 15) for _ in range(n)])
        optimum = exact_enumeration(inst)
        costs = {}
        for method in METHODS:
            result = solve_heuristic(**inst, method=method, time_limit=None, iterations=5)
            audit = validate_solution(inst['rho'], inst['eps'], inst['tau_im'],
                                      inst['cost_im'], inst['out_cost'],
                                      result['alloc'], result['starts'])
            assert audit['total_cost'] == result['total_cost']
            assert optimum <= result['total_cost'] <= sum(inst['out_cost'])
            trace_costs = [x['total_cost'] for x in result['trace']]
            assert trace_costs == sorted(trace_costs, reverse=True)
            costs[method] = result['total_cost']
        assert costs['iterated_greedy'] <= costs['vnd'] <= costs['multistart']
        assert costs['multistart'] == min(costs[r] for r in ('edd', 'savings', 'density', 'regret'))


def test_fixed_work_seed_reproducibility_and_zero_budget():
    a = solve_heuristic(**WAIT, time_limit=None, iterations=5, seed=53)
    b = solve_heuristic(**WAIT, time_limit=None, iterations=5, seed=53)
    assert (a['alloc'], a['starts'], a['stats']) == (b['alloc'], b['starts'], b['stats'])
    stopped = solve_heuristic(**WAIT, time_limit=0)
    assert stopped['time_limit_reached'] and stopped['total_cost'] == 20
    assert stopped['verified'] and not stopped['proven_optimal']


def row_from_instance(inst):
    row = dict(I=len(inst['rho']), m=len(inst['tau_im'][0]), instance_id='synthetic')
    for field in ('rho', 'eps', 'out_cost'):
        row[field] = str(inst[field])
    for j in range(row['m']):
        row[f'tau_m{j+1}'] = str([p[j] for p in inst['tau_im']])
        row[f'cost_m{j+1}'] = str([c[j] for c in inst['cost_im']])
    return row


def test_cli_no_reference_leakage_and_output_protection(tmp_path):
    row = row_from_instance(WAIT)
    row.update(total_cost_pms='999999', machine_alloc_pms='deliberately malformed expert label')
    assert parse_instance_row(row) == WAIT
    source = tmp_path/'instances.csv'
    with source.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    result = tmp_path/'result.csv'
    args = [str(source), '--output', str(result), '--methods', 'edd', 'vnd', '--time-limit', '1']
    main(args)
    with result.open() as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 2 and all(r['total_cost'] == '4' for r in records)
    manifest = json.loads(result.with_suffix('.csv.manifest.json').read_text())
    assert manifest['instance_ids'] == ['synthetic']
    before = result.read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert result.read_bytes() == before


def test_strict_input_and_unsupported_setup():
    row = row_from_instance(WAIT)
    with pytest.raises(ValueError, match='Setup'):
        parse_instance_row(dict(row, setup_cost='[0,0]'))
    with pytest.raises(ValueError, match='same length'):
        parse_instance_row(dict(row, tau_m2='[1]'))
    bad = dict(WAIT, rho=[0, .5])
    with pytest.raises(ValueError):
        solve_heuristic(**bad)
    with pytest.raises(ValueError):
        solve_heuristic(**WAIT, time_limit=-1)
