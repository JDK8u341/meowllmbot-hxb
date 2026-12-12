"""Small schedule tests. No simulator data or network connections are used."""
import unittest
from unittest.mock import Mock

from verify_runs import reconcile


def game(seed=1, digest='a', score=1, faults=None):
    return dict(map='ruins', seed=seed, seat=0, digest=digest, score=score,
                faults=faults or [], opp_faults=[])


class Verification(unittest.TestCase):
    def test_matching_digests_skip_replay(self):
        run = Mock()
        self.assertEqual(reconcile([game()], [game()], run, 5), ([game()], [], []))
        run.assert_not_called()

    def test_changed_or_faulty_game_requires_clean_agreement(self):
        for second in [game(digest='b'), game(faults=['timeout'])]:
            with self.subTest(second=second):
                run = Mock(return_value=game(digest='c', score=0))
                clean, checked, unresolved = reconcile([game()], [second], run, 5)
                self.assertEqual(clean, [game(digest='c', score=0)])
                self.assertEqual(len(checked[0]['attempts']), 5)
                self.assertFalse(unresolved)
                self.assertEqual(run.call_count, 5)

    def test_disagreement_and_timeout_are_unresolved(self):
        for last in [game(digest='d'), game(faults=['timeout'])]:
            with self.subTest(last=last):
                run = Mock(side_effect=[game(), game(), last])
                clean, _, unresolved = reconcile([game()], [game(digest='b')], run, 3)
                self.assertEqual(clean, [])
                self.assertEqual(unresolved, [('ruins', 1, 0)])

    def test_single_report_threshold_and_faults(self):
        rows = [dict(game(1), maximum=4.4), dict(game(2), maximum=4.5),
                dict(game(3, faults=['timeout']), maximum=.3)]
        run = Mock(side_effect=lambda m, seed, seat: game(seed))
        clean, checked, unresolved = reconcile(rows, None, run, 2, threshold=4.5)
        self.assertEqual([r['seed'] for r in clean], [1, 2, 3])
        self.assertEqual([r['first']['seed'] for r in checked], [2, 3])
        self.assertTrue(all(r['second'] is None for r in checked))
        self.assertEqual(run.call_count, 4)
        self.assertEqual(unresolved, [])

    def test_reject_mismatched_schedules(self):
        for a, b in [([], []), ([game()], [game(2)]), ([game()], [game(score=0)]),
                     ([game(), game()], [game(), game()]), ([game()], [])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                reconcile(a, b, Mock(), 3)


if __name__ == '__main__':
    unittest.main()
