#!/usr/bin/env python3
"""Read-only checks for all seventeen baselines and runtime dependencies."""
import argparse, importlib.metadata, importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument('--report', default=str(ROOT/'runs/verification/dependencies.json'));p.add_argument('--strict-runtime',action='store_true');a=p.parse_args()
    from core import baseline as b
    b.package_identity()
    syntax=[]
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in {'__pycache__', '.git', '.pytest_cache', 'runs'}]
        for fn in filenames:
          if fn.endswith('.py'):
            f = Path(dirpath) / fn
            compile(f.read_text(encoding='utf-8'), str(f), 'exec');syntax.append(str(f.relative_to(ROOT)))
    entries=[]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    temp_root = Path(tempfile.gettempdir()).resolve()
    with tempfile.TemporaryDirectory(dir=temp_root) as td:
        td = Path(td).resolve()
        da = td/'a.jsonl'; db = td/'b.jsonl'
        da.write_text('{}\n', encoding='utf-8'); db.write_text('{}\n', encoding='utf-8')
        for scope_mode in ('with-vision', 'without-vision'):
            for method in b.METHODS:
                cmd=[sys.executable,'-B',str(ROOT/'core/baseline.py'),'plan','--method',method,
                    '--parameter-scope',scope_mode,
                    '--base','/models/base','--expert','A=/models/a','--expert','B=/models/b',
                    '--output',str(td/f'merge-plan-{scope_mode}-{method}/model'),'--gpus','0,1,2,3,4,5,6,7']
                if method in b.SAMPLES:cmd+=['--data',f'A={da}','--data',f'B={db}']
                if method == 'calibflow':
                    cmd += ['--general-data', str(da), '--lambda-gen', '0']
                result=subprocess.run(cmd,env=env,text=True,capture_output=True)
                entries.append({'method':method,'scope':scope_mode,'backend':b.backend_for(method),
                                'plan_ok':result.returncode==0,
                                'error':result.stderr[-1500:] if result.returncode else None})
    helps=[]
    for name,cmd,cwd in [
        ('pmb',[sys.executable,'-B','-m','pmb','--help'],ROOT/'backends/pmb'),
        ('smb',[sys.executable,'-B','-m','smb','--help'],ROOT/'backends/smb'),
        ('empp',[sys.executable,'-B','-m','empp','--help'],ROOT/'backends/empp'),
        ('wudi',[sys.executable,'-B',str(ROOT/'backends/pmb/wudi/runner.py'),'--help'],ROOT),
        ('regmean',[sys.executable,'-B',str(ROOT/'backends/smb/regmean/runner.py'),'--help'],ROOT)]:
        proc=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True)
        missing = next((module for module in ('torch', 'transformers', 'safetensors', 'PIL')
                        if importlib.util.find_spec(module) is None
                        and f"ModuleNotFoundError: No module named '{module}'" in proc.stderr), None)
        helps.append({'entry':name,'passed':proc.returncode==0,
                      'skipped': bool(missing), 'error':proc.stderr[-1500:] if proc.returncode else None})
    deps={}
    for module,package in [('torch','torch'),('transformers','transformers'),('safetensors','safetensors'),
        ('PIL','pillow'),('tqdm','tqdm'),('huggingface_hub','huggingface-hub'),('qwen_vl_utils','qwen-vl-utils'),('accelerate','accelerate')]:
        try:version=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:version=None
        deps[module]={'installed':importlib.util.find_spec(module) is not None,'version':version}
    try:
        from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config
        qwen=True;reason=None
    except Exception as e:qwen=False;reason=str(e)
    ready=all(x['installed'] for x in deps.values()) and qwen and deps['transformers']['version']=='5.5.4'
    # Runtime source and configs must remain portable without hardcoded internal NAS mounts.
    bad=[]
    py_files = [Path(dp)/fn for dp, dns, fns in os.walk(ROOT) if not dns.__setitem__(slice(None), [d for d in dns if d not in {'__pycache__', '.git', '.pytest_cache', 'runs'}]) for fn in fns if fn.endswith('.py')]
    for f in sorted(py_files + list((ROOT/'configs').rglob('*.json'))):
        if '__pycache__' in f.parts or 'reference' in f.parts or 'tests' in f.parts or f.name=='check_dependencies.py':continue
        for i,line in enumerate(f.read_text(encoding='utf-8').splitlines(),1):
            if '/mnt/' in line or '"profile": "test"' in line:bad.append([str(f.relative_to(ROOT)),i])
    result={'entrypoints':entries,'help_checks':helps,'syntax_files':len(syntax),'external_path_dependencies':bad,
            'dependencies':deps,'qwen35_available':qwen,'qwen35_error':reason,'runtime_ready':ready,
            'structural_passed':all(x['plan_ok'] for x in entries) and all(x['passed'] or x['skipped'] for x in helps) and not bad,
            'full_checkpoint_merge_executed':False}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(result,indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not result['structural_passed'] or (a.strict_runtime and not ready):raise SystemExit(1)
if __name__=='__main__':main()
