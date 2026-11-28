"""Standalone console launcher; merges progress streams for PowerShell 5.1."""
import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    args = sys.argv[1:]
    if '--help' in args or '-h' in args:
        return subprocess.call([sys.executable, str(ROOT / 'scripts' / 'pipeline.py'), '--help'])
    if '--run-dir' in args:
        pos = args.index('--run-dir')
        if pos + 1 >= len(args):
            raise SystemExit('--run-dir needs a path')
        run = Path(args[pos + 1]).resolve()
    elif '--resume' in args:
        pos = args.index('--resume')
        if pos + 1 >= len(args):
            raise SystemExit('--resume needs a checkpoint path')
        run = Path(args[pos + 1]).resolve().parent
        args += ['--run-dir', str(run)]
    else:
        now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
        run = ROOT / 'runs' / (now.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        args += ['--run-dir', str(run)]
    run.mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs' / 'latest_run.txt').write_text(str(run), encoding='utf-8')
    print('Results folder: ' + str(run), flush=True)
    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    env['MPLBACKEND'] = 'Agg'
    # The child receives Ctrl+C as well and saves its checkpoint. Keep reading
    # until it exits, so its final diagnostic is not lost.
    signal.signal(signal.SIGINT, lambda *_: print('Stopping: waiting for checkpoint save...', flush=True))
    with (run / 'console.log').open('a', encoding='utf-8') as log:
        with subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts' / 'pipeline.py'), *args],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', bufsize=1) as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
    print('Results folder: ' + str(run), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
