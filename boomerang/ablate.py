"""Measure a single disabled module at a time on a fixed mirrored schedule."""
import argparse
from pathlib import Path
import subprocess
import sys

from compare import load, report


# These switches affect inference only. All versions use exactly the same weights.
SWITCHES = {
    'focus': 'act=focus.adjust(board,memory,o,f,m,act,tune);',
    'nav': 'if(useNav)act=nav.guide(board,o,f,act);',
    'guard': 'return guard?safety.finish(board,o,f,act,start):act;',
}


def without(source, parts):
    for part in parts:
        expression = SWITCHES[part]
        if source.count(expression) != 1:
            raise ValueError(f'Unexpected {part} implementation in the release file')
        source = source.replace(expression, 'return act;' if part == 'guard' else '')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--seed', type=int, default=25123041)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--tag', default='abl')
    parser.add_argument('--stage', action='store_true', help='Use evaluate.py --stage')
    parser.add_argument('--source', type=Path, default=Path('player.cpp'))
    parser.add_argument('--foes', nargs='+', default=['o5', 'o6', 'o7', 'o8'],
                        choices=['weak', 'mid', 'strong'] + [f'o{i}' for i in range(1, 9)])
    args = parser.parse_args()
    if not 1 <= args.workers <= 20 or args.rounds < 1:
        parser.error('Use 1–20 workers and at least one round')
    source = args.source.read_text()
    root = Path('build')
    root.mkdir(exist_ok=True)
    variants = {name: [name] for name in SWITCHES}
    variants['all'] = list(SWITCHES)
    paths = {'full': args.source}
    for name, parts in variants.items():
        path = root / f'ablate_{name}.cpp'
        if path.resolve() == args.source.resolve():
            raise ValueError('The source file would be overwritten')
        variant = without(source, parts)
        if not path.exists() or path.read_text() != variant:
            path.write_text(variant)
        paths[name] = path
    extra = ['--stage'] if args.stage else []
    for name, path in paths.items():
        tag = f'{args.tag}-{name}'
        subprocess.run([sys.executable, 'evaluate.py', str(path), *args.foes,
                        '--workers', str(args.workers), '--seed', str(args.seed),
                        '--rounds', str(args.rounds), '--tag', tag, *extra], check=True)
        if name != 'full':
            print(f'Disabled {name} vs full (positive favors full)', flush=True)
            report(load(tag, args.foes), load(f'{args.tag}-full', args.foes), args.foes)


if __name__ == '__main__':
    main()
