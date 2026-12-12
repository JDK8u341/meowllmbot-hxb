"""Make bounded Colab CLI allocation attempts, ending as soon as one succeeds."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import time


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), *args, flush=True)


def request(session, gpu):
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES='0', COLAB_CLI_REQUEST_TIMEOUT='100')
    return subprocess.run(['colab', 'new', '-s', session, '--gpu', gpu],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def reserve(session, devices, attempts, cancel):
    for i in range(attempts):
        if cancel.exists():
            log('Cancelled before allocation')
            return 2
        gpu = devices[i % len(devices)]
        log('Trying', gpu, i+1, '/', attempts)
        result = request(session, gpu)
        if result.returncode == 0:
            log('Ready', session, gpu)
            return 0
        # CLI diagnostics can contain account information. Keep them out of the log.
        error = result.stdout.lower()
        if ('allocation refused' in error or '429' in error or 'timed out' in error or
                not any(f'http {code}' in error for code in (502, 503, 504))):
            log('Stopped. Check colab sessions, quota and account status before retrying.')
            return 1
        if i+1 == attempts:
            break
        delay = min(175, 75 + 10*i)
        log('Capacity unavailable. Next attempt in', delay, 'seconds')
        for _ in range(delay // 5):
            if cancel.exists():
                break
            time.sleep(5)
    log('No runtime allocated after', attempts, 'attempts')
    return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', help='new name for this Colab runtime')
    parser.add_argument('--devices', nargs='+', choices=['G4', 'H100', 'A100'], default=['G4', 'H100'])
    parser.add_argument('--attempts', type=int, default=25)
    parser.add_argument('--cancel', type=Path, default=Path('build/cancel_request'))
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error('Use at least one attempt')
    raise SystemExit(reserve(args.session, args.devices, args.attempts, args.cancel))
