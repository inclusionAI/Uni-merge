from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from .common import event


def main():
    parser = argparse.ArgumentParser(description='Expert Merging++: local Qwen3.5 adaptation, not a claimed paper-score reproduction')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--config', required=True); p.add_argument('--run', required=True)
    p = sub.add_parser('teacher'); p.add_argument('--run', required=True)
    p.add_argument('--role', required=True); p.add_argument('--device', required=True)
    p = sub.add_parser('doctor'); p.add_argument('--run', required=True); p.add_argument('--device', required=True)
    p = sub.add_parser('train'); p.add_argument('--run', required=True)
    p.add_argument('--stage', choices=['stage1', 'stage2'], required=True); p.add_argument('--device', required=True)
    for command in ('export', 'verify', 'smoke'):
        p = sub.add_parser(command); p.add_argument('--run', required=True); p.add_argument('--output', required=True)
        p.add_argument('--stage', choices=['stage1', 'stage2'], default='stage2')
        if command == 'smoke':
            p.add_argument('--device', required=True)
    p = sub.add_parser('verify-sources'); p.add_argument('--run', required=True)
    p = sub.add_parser('check'); p.add_argument('--run', required=True); p.add_argument('--config', required=True)
    args = parser.parse_args()
    from .prepare import prepare, verify_sources, load_run
    from .common import read
    from .runtime import teacher_cache
    from .train import doctor, train_stage
    from .export import export_model, verify_export, inference_smoke
    if args.command == 'prepare':
        prepare(args.config, args.run)
    elif args.command == 'teacher':
        teacher_cache(args.run, args.role, args.device)
    elif args.command == 'doctor':
        doctor(args.run, args.device)
    elif args.command == 'train':
        train_stage(args.run, args.stage, args.device)
    elif args.command == 'export':
        export_model(args.run, args.stage, args.output)
    elif args.command == 'verify':
        verify_export(args.run, args.output, args.stage)
    elif args.command == 'smoke':
        inference_smoke(args.run, args.output, args.stage, args.device)
    elif args.command == 'verify-sources':
        verify_sources(args.run)
    elif args.command == 'check':
        run = load_run(args.run)
        if run['config'] != read(args.config):
            raise ValueError('requested config differs from frozen run; use a new run')
        event('frozen_configuration_and_sources_verified', run_id=run['run_id'])


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        event('EMPP_STOP', error_type=type(error).__name__, error=str(error))
        raise
