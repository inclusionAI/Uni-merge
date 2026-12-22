#!/usr/bin/env python3
"""Simple local launcher. Does not request resources or submit evaluations."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core import baseline
CONFIG=ROOT/'configs/launcher.json'

def calibration_option(key):
    return key.startswith('cads_') or key in (*baseline.CALIBFLOW_FLAGS, 'visual_policy', 'sample_seed_mode')

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def prepare(args):
    args.baseline = baseline.ALIASES.get(args.baseline.lower(), args.baseline.lower())
    cfg=json.loads(CONFIG.read_text());sources=[]
    budget = getattr(args, 'samples_per_expert', None)
    if budget is None:
        budget = cfg['samples_per_expert'].get(args.baseline)
    if budget is not None and (args.baseline not in baseline.SAMPLES or budget < 1):
        raise ValueError('--samples-per-expert requires a calibrated method and positive budget')
    def named(values,label):
        normalized=[]
        for value in values:
            name,sep,path=value.partition('=')
            if not sep or not name or not path:
                raise ValueError(label+' requires NAME=/absolute/path')
            normalized.append(name.lower()+'='+path)
        return baseline.pairs(normalized,label)
    experts=named(args.expert,'--expert')
    datasets=dict(named(getattr(args,'dataset',None) or [],'data'))
    unknown=set(datasets)-{name for name,_ in experts}
    if unknown:raise ValueError('--dataset has no matching --expert: '+', '.join(sorted(unknown)))
    pools = cfg.get('method_pools', {}).get(args.baseline, cfg['pools'])
    needs_data=args.baseline in baseline.SAMPLES
    if datasets and not needs_data:
        raise ValueError(args.baseline+' is data-free; remove --dataset')
    for name,path in experts:
        if needs_data:
            explicit=name in datasets
            if explicit:
                source=Path(datasets[name])
            else:
                if name not in pools:
                    raise ValueError('Missing dataset for expert '+name+'; pass --dataset '+name+'=/absolute/path.jsonl')
                source=Path(pools[name])/'train.jsonl'
            if not source.is_file():raise ValueError('Dataset must be an existing JSONL file: '+str(source))
            n=budget
            with source.open(encoding='utf-8') as f:count=sum(bool(line.strip()) for line in f)
            if count<n:raise ValueError(f'Dataset for {name} has {count} nonempty rows; {args.baseline} requires {n}')
            sources.append({'expert':name,'path':str(source),'pool_rows':count,'samples':n,
                            'sha256':digest(source),'source_kind':'explicit' if explicit else 'default_pool'})
    namespace=argparse.Namespace(prodistill_smoke=getattr(args,'prodistill_smoke',False),parameter_scope=getattr(args,"parameter_scope","with-vision"),method=args.baseline,base=args.base,expert=[f'{n}={p}' for n,p in experts],
        experts_json=None,output=args.output,data=[f"{x['expert']}={x['path']}" for x in sources],
        samples_per_expert=budget,seed=cfg['seed'],
        base_provenance='Caller supplies the common Base for these expert checkpoints',confirm_shared_base=True,
        wudi_output=None,regmean_alpha=None)
    for key in vars(args):
        if calibration_option(key):
            setattr(namespace, key, getattr(args, key))
    request=baseline.request(namespace);gpus=baseline.gpus(args.gpus)
    if request.get('general_data'):
        path = Path(request['general_data'])
        with path.open(encoding='utf-8') as f:
            rows = sum(bool(line.strip()) for line in f)
        if rows < request['general_samples']:
            raise ValueError(f'General dataset has {rows} nonempty rows; requires {request["general_samples"]}')
    baseline.package_identity()
    return request,sources,experts

def command(args,experts,sources,output):
    cfg=json.loads(CONFIG.read_text())
    cmd=[sys.executable,'-B',str(ROOT/'core/baseline.py'),'run','--method',args.baseline,'--base',args.base,
         '--output',str(output),'--gpus',args.gpus,'--parameter-scope',getattr(args,"parameter_scope","with-vision"),'--confirm-shared-base','--seed',str(cfg['seed'])]
    for name,path in experts:cmd+=['--expert',name+'='+path]
    for source in sources:cmd+=['--data',source['expert']+'='+source['path']]
    if getattr(args,'prodistill_smoke',False):cmd+=['--prodistill-smoke']
    for key, value in vars(args).items():
        if calibration_option(key) and value is not None:
            cmd += ['--'+key.replace('_','-'), str(value)]
    if sources:cmd+=['--samples-per-expert',str(sources[0]['samples'])]
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,choices=baseline.METHOD_CHOICES, type=lambda name: baseline.ALIASES.get(name.lower(), name.lower()))
    p.add_argument('--base',required=True);p.add_argument('--expert',action='append',required=True)
    p.add_argument('--gpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--dataset', '--data', dest='dataset',action='append',help='NAME=/absolute/path.jsonl; repeat for each expert; overrides default pool')
    p.add_argument('--parameter-scope',default='with-vision',help="Scope preset ('with-vision' or 'without-vision') or path to custom scope directory/JSON")
    p.add_argument('--prodistill-smoke',action='store_true',help='Real-input limited block/step check; output is a smoke checkpoint')
    p.add_argument('--samples-per-expert', type=int, help='Override the method calibration budget')
    baseline.add_calibration_options(p)
    p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    request,sources,experts=prepare(args)
    summary={'baseline':args.baseline,'base':request['base'],'experts':experts,'gpus':args.gpus,
             'output':request['output'],'calibration':sources,'seed':json.loads(CONFIG.read_text())['seed'],
             'parameter_scope':request['parameter_scope_policy'],'dry_run':args.dry_run}
    summary.update({k: v for k, v in request.items() if calibration_option(k)})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if args.dry_run:return
    for path in [args.base]+[x[1] for x in experts]:
        if not Path(path).is_dir():raise ValueError('Checkpoint directory missing: '+path)
    final = Path(request['output'])
    if final.exists():
        raise FileExistsError('Model output already exists: '+str(final))
    final.parent.mkdir(parents=True, exist_ok=True)
    records_root = Path(os.environ['MERGE_RECORDS_ROOT']) if 'MERGE_RECORDS_ROOT' in os.environ else (final.parent / 'records')
    records_root.mkdir(parents=True, exist_ok=True)
    records = Path(tempfile.mkdtemp(prefix='merge-'+args.baseline+'-', dir=records_root))
    scratch = Path(tempfile.mkdtemp(prefix='merge-'+args.baseline+'-', dir=Path(tempfile.gettempdir()).resolve()))
    run = scratch/'run'
    model = run/'model'
    cmd = command(args,experts,sources,model)
    summary.update(command=cmd, scratch=str(scratch), records=str(records),
                   package_sha256=baseline.package_identity())
    (records/'launcher.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('Run records: '+str(records),flush=True)
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for key in ['TMPDIR','HF_HOME','TORCH_HOME','XDG_CACHE_HOME']:
        dest = scratch/key
        dest.mkdir()
        env[key] = str(dest)
    staging = None
    try:
        with (records/'launcher.log').open('x') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (run/'DELIVERY.json').is_file():
            raise RuntimeError('Missing baseline delivery receipt')
        # Same filesystem: publish the verified directory by rename, without a second copy.
        if model.stat().st_dev == final.parent.stat().st_dev:
            model.rename(final)
        else:
            staging = Path(tempfile.mkdtemp(prefix='.'+final.name+'-copy-',dir=final.parent))
            checks = {}
            for source in sorted(model.rglob('*')):
                if source.is_file():
                    rel = source.relative_to(model)
                    output = staging/rel
                    output.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(source,output)
                    expected = digest(source)
                    if expected != digest(output):
                        raise OSError('Copy checksum mismatch: '+str(rel))
                    checks[str(rel)] = expected
            (records/'copy-checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
            staging.rename(final)
            staging = None
        if (run/'merge_manifest.json').is_file():
            manifest = final.parent / 'merge_manifest.json'
            if manifest.exists():
                manifest = final.with_name(final.name + '.merge_manifest.json')
            baseline.immutable(manifest, baseline.read(run/'merge_manifest.json'))
        (records/'COMPLETE.json').write_text(json.dumps({'model':str(final),'checkpoint_verified':True},indent=2)+'\n')
        print('Completed: '+str(final),flush=True)
    finally:
        try:
            for name in ('request.json','config.json','DELIVERY.json','merge_manifest.json'):
                if (run/name).is_file():
                    shutil.copy2(run/name,records/name)
            for name in ('logs','events'):
                if (run/name).is_dir():
                    shutil.copytree(run/name,records/name)
            for name in ('verified.json','calibration_selection.json'):
                if (run/'state'/name).is_file():
                    shutil.copy2(run/'state'/name,records/name)
        finally:
            if staging is not None:
                shutil.rmtree(staging)
            shutil.rmtree(scratch)

if __name__=='__main__':main()
