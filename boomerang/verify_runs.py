"""Check local games serially after faults, replay mismatches or high CPU use."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile


def fixture(row):
    return row['map'], row['seed'], row['seat']


def failed(row):
    return bool(row['faults'] or row['opp_faults'])


def repeated(first, second, run, count, threshold):
    slow = threshold is not None and max(first['maximum'], second['maximum']) >= threshold
    if fixture(first) != fixture(second):
        raise ValueError('Fixtures differ. Use identical seeds, maps and seats.')
    if first['digest'] == second['digest'] and not (failed(first) or failed(second)):
        if first['score'] != second['score']:
            raise ValueError('Same replay digest with different scores')
        if not slow:
            return []
    return [run(*fixture(first)) for _ in range(count)]


def reconcile(first, second, run, count, threshold=None):
    single = second is None
    if single:
        second = first
    if count < 2:
        raise ValueError('Use at least two repeats')
    if len(first) != len(second) or not first:
        raise ValueError('Expected two complete nonempty schedules')
    if len({fixture(r) for r in first}) != len(first):
        raise ValueError('Duplicate fixtures in the first run')
    clean, checked, unresolved = [], [], []
    for a, b in zip(first, second):
        trials = repeated(a, b, run, count, threshold)
        if not trials:
            clean.append(a)
            continue
        checked.append(dict(first=a, second=None if single else b, attempts=trials))
        # A tied or inconsistent rerun is never resolved by selecting a favorable result.
        if any(failed(x) for x in trials) or len({x['digest'] for x in trials}) != 1:
            unresolved.append(fixture(a))
        else:
            clean.append(trials[0])
    return clean, checked, unresolved


def main():
    from evaluate import bot, build, config, one, summarize

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('player')
    ap.add_argument('foes', nargs='+')
    ap.add_argument('--runs', required=True, nargs='+', metavar='TAG',
                    help='One report tag to check, or two matching schedules to compare')
    ap.add_argument('--threshold-ms', type=float, help='Also repeat games at or above this step CPU time')
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeats', type=int, default=5)
    args = ap.parse_args()
    if not 1 <= len(args.runs) <= 2 or len(set([*args.runs, args.out])) != len(args.runs) + 1:
        ap.error('Use one or two input tags and a distinct output tag')
    if args.repeats < 2:
        ap.error('Use at least two repeats')
    if args.threshold_ms is not None and not 0 < args.threshold_ms < math.inf:
        ap.error('Expected a finite positive CPU threshold')
    total, retried, faults, problems, points = 0, 0, 0, 0, 0.
    with tempfile.TemporaryDirectory(prefix='jd-verify-') as temp:
        def stage(binary):
            target = Path(temp, binary.name)
            shutil.copy2(binary, target)
            if target.read_bytes() != binary.read_bytes():
                raise RuntimeError('Executable copy differs')
            return target

        ref = stage(build('kit/arena.cpp', 'ref'))
        player = stage(bot(args.player))
        for foe in args.foes:
            opponent = stage(bot(foe))
            tag = Path(foe).stem
            src = [Path('reports', f'{p}-{tag}.json') for p in args.runs]
            runs = [json.loads(p.read_text()) for p in src]
            if any((r['source'], r['opponent']) != (player.name, opponent.name) for r in runs):
                raise ValueError('Source, opponent or compiler flags changed')

            def run(arena, seed, seat):
                return one((player, opponent, ref, arena, seed, seat, None))

            other = runs[1]['rows'] if len(runs) == 2 else None
            rows, checks, unresolved = reconcile(runs[0]['rows'], other, run, args.repeats,
                                                args.threshold_ms)
            total += len(runs[0]['rows'])
            retried += len(checks)
            problems += len(unresolved)
            faults += sum(failed(x) for c in checks for x in c['attempts'])
            points += sum(r['score'] for r in rows)
            dest = Path('reports', f'{args.out}-{tag}.json')
            output = dict(source=player.name, opponent=opponent.name, parents=args.runs,
                          threshold_ms=args.threshold_ms, checks=checks, unresolved=unresolved)
            if not unresolved:
                maps = {row['map'] for row in rows}
                output.update(rows=rows, summary=summarize(rows),
                              bymap={m: summarize([x for x in rows if x['map'] == m])
                                     for m in config['maps'] if m in maps})
            dest.write_text(json.dumps(output))
    print('Games', total, 'rechecked', retried, 'attempts', retried*args.repeats,
          'faulted attempts', faults, 'unresolved', problems)
    if problems:
        raise SystemExit('Reruns disagree. Inspect the check records before using the results.')
    print('Verified score', points, '/', total, f'({100*points/total:.3f}%)')


if __name__ == '__main__':
    main()
