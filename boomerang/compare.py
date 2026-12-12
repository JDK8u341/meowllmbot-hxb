"""Compare evaluate.py runs on identical maps, seeds, opponents and seats."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict


def load(tag, foes):
    fixtures = {}
    sources = set()
    for foe in foes:
        run = json.loads(Path('reports', f'{tag}-{foe}.json').read_text())
        sources.add(run['source'])
        for item in run['rows']:
            key = (item['map'], item['seed'], foe, item['seat'])
            if key in fixtures:
                raise ValueError(f'Duplicate fixture in {tag}: {key}')
            fixtures[key] = (run['opponent'], item)
    if not fixtures or len(sources) != 1:
        raise ValueError(f'{tag} must have a single source and at least one game')
    return fixtures


def report(old, new, foes):
    if old.keys() != new.keys():
        raise ValueError('Fixture lists differ. Match --seed, --rounds and opponents.')
    by_map = defaultdict(list)
    by_foe = defaultdict(list)
    for key, (opponent, _) in old.items():
        arena, seed, foe, seat = key
        if new[key][0] != opponent:
            raise ValueError(f'Opponent build changed for {foe}')
        if seat not in (0, 1) or (arena, seed, foe, 1 - seat) not in old:
            raise ValueError(f'Missing mirror for {key}')
        by_map[arena].append(key)
        by_foe[foe].append(key)
    if len({frozenset((m, seed) for m, seed, _, _ in keys) for keys in by_foe.values()}) != 1:
        raise ValueError('Each opponent should have the same set of maps and seeds')

    def summarize(name, keys):
        # Games sharing a map/seed are correlated even across different opponents.
        groups = defaultdict(list)
        for key in keys:
            groups[key[:2]].append(new[key][1]['score'] - old[key][1]['score'])
        delta = [mean(pairs) for pairs in groups.values()]
        uncertainty = f'{196 * stdev(delta) / len(delta)**.5:.2f}' if len(delta) > 1 else 'n/a'
        print(f'{name:14s} {len(keys):4d}', end='')
        for run in (old, new):
            scores = [run[k][1]['score'] for k in keys]
            record = '/'.join(str(scores.count(i)) for i in (1, .5, 0))
            print(f' {record:>13s} {100*mean(scores):6.2f}%', end='')
        print(f'  {100*mean(delta):+6.2f} ± {uncertainty} pp')

    print('group             n       old W/D/L   score       new W/D/L   score   change (approx. 95% CI)')
    for foe in foes:
        summarize(foe, by_foe[foe])
    for arena, keys in by_map.items():
        summarize(arena, keys)
    summarize('all', list(old))
    for label, run in [('old', old), ('new', new)]:
        games = [item for _, item in run.values()]
        print(label, 'faults', sum(len(g['faults']) for g in games),
              'opponent faults', sum(len(g['opp_faults']) for g in games),
              'max first (ms)', max(g['first'] for g in games),
              'max step (ms)', max(g['maximum'] for g in games))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('--foes', nargs='+', default=['o1', 'o2', 'o3', 'o4'])
    args = parser.parse_args()
    report(load(args.old, args.foes), load(args.new, args.foes), args.foes)
