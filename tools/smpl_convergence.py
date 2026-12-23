"""Cycle-level validation stopping rule; partial cycles never establish convergence."""
import csv
import json
import statistics


def record_phase(run, phase, n_shards, first_iteration, last_iteration, min_delta=.005, patience=3):
    path = run/'phase_history.json'
    phases = json.loads(path.read_text()) if path.exists() else []
    phases = [p for p in phases if p['phase'] != phase]
    phases.append(dict(phase=phase, first_iteration=first_iteration, last_iteration=last_iteration))
    path.write_text(json.dumps(phases, indent=2))
    if (phase + 1) % n_shards:
        return None
    cycle = phase // n_shards
    members = sorted([p for p in phases if p['phase']//n_shards == cycle], key=lambda p:p['phase'])
    if len(members) != n_shards:
        return None
    history = run/'evaluation_history.csv'
    rows = []
    if history.exists():
        with history.open() as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if members[0]['first_iteration'] < int(r['iteration']) <= last_iteration]
    # Require several distinct immutable checkpoints, not repeated evaluations.
    rows = sorted({int(r['iteration']):r for r in rows}.values(), key=lambda r:int(r['iteration']))
    if len(rows) < 3:
        return None
    coverage = json.loads((run/'coverage.json').read_text())['seen_fraction']
    result = dict(cycle=cycle, phase=phase, iteration=last_iteration, coverage=coverage,
                  median_return=statistics.median(float(r['norm_return']) for r in rows),
                  median_failures=statistics.median(int(r['n_failed']) for r in rows), evaluations=len(rows))
    path = run/'cycle_history.json'
    cycles = json.loads(path.read_text()) if path.exists() else []
    cycles = [c for c in cycles if c['cycle'] != cycle] + [result]
    path.write_text(json.dumps(cycles, indent=2))
    recent = cycles[-patience:]
    if len(recent) < patience or coverage < 1.0:
        return None
    if any(b['cycle'] != a['cycle'] + 1 for a,b in zip(recent,recent[1:])):
        return None
    returns = [c['median_return'] for c in recent]
    # A drop is a regression, not successful convergence.
    if max(returns) - min(returns) <= min_delta and recent[-1]['median_failures'] <= recent[0]['median_failures']:
        return dict(reason='validation_plateau', cycles=recent, min_delta=min_delta)
    return None
