"""Archive the results for one version and check both seats of each ranked pair."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

GAME = 'boomerang-1v1'
MATCH = ('map_id', 'pair_id', 'seed', 'steps', 'created_at', 'end_reason')
SEAT = ('seat', 'score', 'p50_step_ms', 'p99_step_ms', 'max_step_ms', 'faults_count')


def page(version, number):
    # This is a public query. Leave the user's credentials out of the subprocess.
    env = os.environ.copy()
    env.pop('MEOW_TOKEN', None)
    cmd = [sys.executable, 'kit/rank_cli.py', 'matches', '--version', version,
           '--page-size', '100', '--page', str(number), '--json']
    return json.loads(subprocess.check_output(cmd, env=env))


def ingest(rows, data, version):
    if data['game_id'] != GAME:
        raise ValueError('Wrong game')
    for match in data['matches']:
        own = [s for s in match['seats'] if s['version_id'] == version]
        if len(own) != 1 or match['match_kind'] != 'ranked':
            raise ValueError('Expected a ranked match with this version in one seat')
        row = {k: match[k] for k in MATCH}
        row.update({k: own[0][k] for k in SEAT})
        if row['seat'] not in (0, 1) or row['score'] not in (0, .5, 1):
            raise ValueError('Unexpected seat or score')
        key = match['match_id']
        if rows.setdefault(key, row) != row:
            raise ValueError(f'Conflicting records for {key}')


def collect(path, version, offline=False):
    rows = {}
    if path.exists():
        cached = json.loads(path.read_text())
        if cached['version'] != version:
            raise ValueError('Cache and version differ')
        rows = cached['matches']
    if offline:
        if not path.exists():
            raise FileNotFoundError(path)
        return rows
    number = 1
    while True:
        if number > 1:
            time.sleep(2)
        data = page(version, number)
        if number == 1:
            target = data['total']
            print('Available on server', target, 'archived on server', data.get('archived_games', 0))
        ingest(rows, data, version)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(dict(version=version, matches=rows)))
        tmp.replace(path)
        # The server drops old rows after a day. Include archived games in
        # the target so old cached rows cannot hide gaps in recent pages.
        if not data['has_more'] or len(rows) >= target + data.get('archived_games', 0):
            break
        number += 1
    if len(rows) < target:
        print('Page contents changed during collection. Rerun after the games have settled.')
    return rows


def mirrors(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row['pair_id']].append(row)
    missing = 0
    for key, games in pairs.items():
        if len(games) == 1:
            missing += 1
        elif (len(games) != 2 or {g['seat'] for g in games} != {0, 1}
              or len({(g['map_id'], g['seed']) for g in games}) != 1):
            raise ValueError(f'Malformed pair {key}')
    return len(pairs) - missing, missing


def summary(games):
    scores = [game['score'] for game in games]
    return dict(games=len(scores), wdl=[scores.count(x) for x in (1, .5, 0)],
                points_pct=round(100 * sum(scores) / len(scores), 2),
                cpu_ms=max(g['max_step_ms'] for g in games),
                faults=sum(g['faults_count'] for g in games),
                steps=sum(g['steps'] for g in games))


def report(rows):
    if not rows:
        print('No matches in the local archive')
        return
    games = list(rows.values())
    complete, partial = mirrors(games)
    print('Complete pairs', complete, 'unpaired games', partial)
    print('group            N          W/D/L   score   max ms  faults    steps')
    groups = {'all': games}
    for m in sorted({g['map_id'] for g in games}):
        groups[m] = [g for g in games if g['map_id'] == m]
    for i in (0, 1):
        groups[f'seat {i}'] = [g for g in games if g['seat'] == i]
    for name, group in groups.items():
        if not group:
            continue
        s = summary(group)
        wdl = '/'.join(map(str, s['wdl']))
        print(f"{name:<12} {len(group):5} {wdl:>14} {s['points_pct']:6.2f}% "
              f"{s['cpu_ms']:7.2f} {s['faults']:7} {s['steps']:8}")
    slow = max(rows, key=lambda k: rows[k]['max_step_ms'])
    print('Slowest match', slow)
    if partial:
        print('Some mirrors are missing. The table includes every available game.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('version', help='the version ID shown by rank_cli.py status')
    ap.add_argument('--offline', action='store_true', help='read the local cache only')
    args = ap.parse_args()
    if not re.fullmatch(r'v_[A-Za-z0-9_-]+', args.version):
        ap.error('Expected a player version ID starting with v_')
    dest = Path('reports', 'ranked', f'{args.version}.json')
    report(collect(dest, args.version, args.offline))
