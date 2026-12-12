"""Use fabricated match summaries. No network or credentials are required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import ranked


def match(seat, key='pair1'):
    own = dict(version_id='v_a', seat=seat, score=1 - .5*seat, p50_step_ms=.1,
               p99_step_ms=.2, max_step_ms=.6 + seat, faults_count=seat)
    return dict(match_id=f'{key}_{seat}', match_kind='ranked', pair_id=key,
                steps=120, map_id='ruins', seed=31, created_at=10, end_reason='ko',
                seats=[dict(version_id='v_b'), own])


def response(*matches, more=False, total=2):
    return dict(matches=list(matches), game_id=ranked.GAME, total=total,
                archived_games=0, has_more=more)


class MatchTests(unittest.TestCase):
    def test_merge_by_id(self):
        rows = {}
        ranked.ingest(rows, response(match(0), match(0)), 'v_a')
        self.assertEqual(ranked.mirrors(rows.values()), (0, 1))
        ranked.ingest(rows, response(match(1)), 'v_a')
        self.assertEqual(ranked.mirrors(rows.values()), (1, 0))
        self.assertEqual(ranked.summary(list(rows.values())),
                         dict(games=2, wdl=[1, 1, 0], points_pct=75,
                              cpu_ms=1.6, faults=1, steps=240))

    def test_bad_pairs(self):
        rows = {}
        ranked.ingest(rows, response(match(0), match(1)), 'v_a')
        row = rows['pair1_1']
        for key, value in [('seed', 32), ('map_id', 'yinyang'), ('seat', 0)]:
            with self.subTest(field=key):
                with self.assertRaises(ValueError):
                    ranked.mirrors([rows['pair1_0'], {**row, key: value}])

    def test_other_version_and_conflicting_result(self):
        rows = {}
        with self.assertRaises(ValueError):
            ranked.ingest(rows, response(match(0)), 'v_c')
        ranked.ingest(rows, response(match(0)), 'v_a')
        with self.assertRaises(ValueError):
            ranked.ingest(rows, response(dict(match(0), steps=29)), 'v_a')
        self.assertEqual(rows['pair1_0']['steps'], 120)

    @patch('ranked.time.sleep')
    @patch('ranked.page')
    def test_cache_and_pagination(self, page, sleep):
        page.side_effect = [response(match(0), more=True), response(match(0), match(1))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'v_a.json')
            rows = ranked.collect(path, 'v_a')
            self.assertEqual(len(rows), 2)
            self.assertEqual(ranked.collect(path, 'v_a', offline=True), rows)
            self.assertEqual(page.call_count, 2)
            sleep.assert_called_once_with(2)
            with self.assertRaises(ValueError):
                ranked.collect(path, 'v_b', offline=True)
            self.assertNotIn('v_b', path.read_text())
            self.assertEqual(json.loads(path.read_text())['version'], 'v_a')

    @patch('ranked.subprocess.check_output', return_value=b'{}')
    def test_public_query(self, run):
        with patch.dict(ranked.os.environ, {'MEOW_TOKEN': 'fake'}):
            ranked.page('v_a', 1)
        self.assertNotIn('MEOW_TOKEN', run.call_args.kwargs['env'])
        self.assertIn('--version', run.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
