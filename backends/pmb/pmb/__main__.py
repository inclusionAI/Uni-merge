import argparse
import time
from pathlib import Path
from .common import METHODS, event, read, write


def main():
    parser = argparse.ArgumentParser(description='SVC / CSP / PoE-EBM: independently implemented Qwen full-VLM adapters')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--config', required=True)
    p.add_argument('--method', choices=sorted(METHODS), required=True); p.add_argument('--run', required=True)
    for command in ('doctor', 'smoke'):
        p = sub.add_parser(command); p.add_argument('--run', required=True); p.add_argument('--device', required=True)
    p = sub.add_parser('merge'); p.add_argument('--run', required=True); p.add_argument('--gpus', required=True)
    p = sub.add_parser('verify'); p.add_argument('--run', required=True)
    p = sub.add_parser('worker'); p.add_argument('--run', required=True)
    p.add_argument('--device', required=True); p.add_argument('--jobs', required=True)
    args = parser.parse_args()
    from .engine import prepare, doctor, merge, verify, worker
    if args.command == 'prepare':
        prepare(args.config, args.method, args.run)
    elif args.command == 'doctor':
        doctor(args.run, args.device)
    elif args.command == 'merge':
        if not args.gpus or any(not x.isdigit() for x in args.gpus.split(',')):
            raise ValueError('provide explicit logical GPU IDs, e.g. 3,4')
        merge(args.run, ['cuda:'+x for x in args.gpus.split(',')])
    elif args.command == 'verify':
        event('verified', **verify(args.run))
    elif args.command == 'worker':
        worker(args.run, args.device, read(args.jobs)['ids'])
    elif args.command == 'smoke':
        from .smoke import smoke
        smoke(args.run, args.device)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        event('BASELINE_STOP', error_type=type(error).__name__, error=str(error))
        raise
