"""Require a clean simulator exit, affirmative checks and no fatal diagnostics."""
import re
import subprocess
import sys

FAILURE = re.compile(r'%Fatal|%Error|^(?:FATAL|ERROR|FAIL)\b', re.M | re.I)


def check_run(args):
    run = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors='replace')
    if run.returncode or FAILURE.search(run.stdout) or not re.search(r'^PASS\b', run.stdout, re.M):
        raise RuntimeError(f'RTL check failed ({run.returncode}) {args!r}\n{run.stdout}')
    return run.stdout


if __name__ == '__main__':
    try:
        print(check_run(sys.argv[1:]), end='')
    except RuntimeError as exc:
        sys.exit(str(exc))
