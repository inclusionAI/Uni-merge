from .common import model_path
import argparse
import json
from pathlib import Path
from . import __version__
from .common import METHODS, ONLINE_ROOT, clean, event, read


def main():
    p=argparse.ArgumentParser(description='ESM / RegMean++: sample-dependent baselines, not E1/E2')
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare'); q.add_argument('--config',required=True); q.add_argument('--method',choices=METHODS,required=True, type=lambda name: 'calibflow' if name == 'cads-flow-v2' else name)
    q.add_argument('--run',required=True); q.add_argument('--confirm-profile',action='store_true',required=True)
    for command in ('doctor','merge','smoke'):
        q=sub.add_parser(command); q.add_argument('--run',required=True)
        if command=='merge':
            group=q.add_mutually_exclusive_group(required=True)
            group.add_argument('--device'); group.add_argument('--gpus')
        else: q.add_argument('--device',required=True)
    for command in ('verify','status','diagnostics'):
        q=sub.add_parser(command); q.add_argument('--run',required=True)
    args=p.parse_args(); root=clean(args.run)
    from .engine import prepare, doctor, merge, verify, smoke, load_run
    event('purpose',purpose='普通训练输入激活驱动的 ESM / RegMean++ 基线',stage='baseline_not_E1_or_E2',
          supports='与 rubric 定位指导合并做公平对照；本次不验证 insight',command=args.command)
    if args.command=='prepare': result=prepare(args.config,args.method,root)
    elif args.command=='doctor': result=doctor(root,args.device)
    elif args.command=='merge':
        if args.gpus is not None:
            from .parallel import merge as parallel_merge, parse_gpus
            result=parallel_merge(root,parse_gpus(args.gpus))
        else: result=merge(root,args.device)
    elif args.command=='verify': result=verify(root)
    elif args.command=='smoke': result=smoke(root,args.device)
    elif args.command=='diagnostics':
        from .diagnostics import summary
        result=summary(root)
    else:
        state=load_run(root,sources=False)
        result={'method':state['method'],'run':str(root),'total_blocks':len(state['blocks']),
            'block_markers':sum((root/'blocks'/b['id']/'_SUCCESS.json').is_file() for b in state['blocks']),
            'export_marker':(model_path(root)/'_SUCCESS.json').is_file(),
            'delivery_marker':(root/'DELIVERY.json').is_file(),
            'note':'marker inventory only, not checksum verification or elapsed-time percentage'}
    if args.command != 'prepare': print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    try: main()
    except Exception as e:
        event('SMB_STOP',error_type=type(e).__name__,error=str(e)); raise
