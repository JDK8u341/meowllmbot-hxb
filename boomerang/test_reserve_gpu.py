"""All allocation, waiting and logging are mocked. No Colab account is needed."""
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import reserve_gpu


class ReserveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stop = Path(temp.name) / 'stop'
        self.request = self.mock('reserve_gpu.request')
        self.pause = self.mock('reserve_gpu.time.sleep')
        self.mock('reserve_gpu.log')
        self.failed = CompletedProcess([], 1, stdout='backend returned HTTP 503')
        self.ready = CompletedProcess([], 0, stdout='created')

    def mock(self, name):
        stub = patch(name)
        self.addCleanup(stub.stop)
        return stub.start()

    def run_queue(self):
        return reserve_gpu.reserve('example', ['G4', 'H100'], 25, self.stop)

    def test_success_stops_retries(self):
        self.request.side_effect = [self.failed]*20 + [self.ready]
        self.assertEqual(self.run_queue(), 0)
        self.assertEqual([c.args[1] for c in self.request.call_args_list], ['G4', 'H100']*10 + ['G4'])
        self.assertEqual(self.pause.call_count, sum(min(35, 15+2*k) for k in range(20)))

    def test_stop_on_unexpected_error(self):
        for response in ['HTTP 429', 'unknown', 'HTTP 504 timed out', 'allocation refused HTTP 503']:
            with self.subTest(response=response):
                self.request.reset_mock()
                self.request.return_value = CompletedProcess([], 1, stdout=response)
                self.assertEqual(self.run_queue(), 1)
                self.request.assert_called_once()
                self.pause.assert_not_called()

    def test_exhaustion(self):
        self.request.return_value = self.failed
        self.assertEqual(self.run_queue(), 1)
        self.assertEqual(self.request.call_count, 25)
        self.assertEqual(self.pause.call_count, sum(min(35, 15+2*k) for k in range(24)))

    def test_cancel_between_attempts(self):
        self.request.return_value = self.failed
        self.pause.side_effect = lambda seconds: self.stop.touch()
        self.assertEqual(self.run_queue(), 2)
        self.request.assert_called_once()
        self.pause.assert_called_once_with(5)

    def test_cancel_before_start(self):
        self.stop.touch()
        self.assertEqual(self.run_queue(), 2)
        self.request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
