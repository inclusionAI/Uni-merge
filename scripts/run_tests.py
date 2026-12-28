#!/usr/bin/env python3
"""Unified test runner; reports Qwen-dependent suites explicitly if unavailable."""
import argparse,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--report',default=str(ROOT/'runs/verification/tests.json'));p.add_argument('--require-full',action='store_true');a=p.parse_args()
    report=Path(a.report);report.parent.mkdir(parents=True,exist_ok=True)
    suites={
      'interface':(ROOT,['test_interface','test_native_integration','test_shared_scope','test_launcher_datasets','test_scope_presets','test_calibflow_cli','test_regmean_inputs','test_smb_dispatch','test_three_test_baselines','test_native_variable_gpus','test_calibflow','test_external_head_parity','test_lora_and_qwen4_moe','test_qwen4_exp_and_sparse_delta','test_qwen_moe_generalized','test_gemma4_support','test_v11_ecosystem']),
      'pmb':(ROOT/'backends/pmb',['test_kernels','test_engine','test_multi','test_optmerge_snapshot']),
      'smb':(ROOT/'backends/smb',['test_kernels','test_numerics','test_data_safety']),
      'empp':(ROOT/'backends/empp',['test_algorithm','test_data_and_guards'])}
    skipped=[]
    try:
        import transformers
        from transformers import Qwen3_5ForConditionalGeneration,Qwen3_5Config
        qwen_ok=True;tf_ver=transformers.__version__;qwen_why=''
    except Exception as e:qwen_ok=False;tf_ver=None;qwen_why=str(e)
    for name,mods,pin in [('interface',['test_modulefit','test_cads_flow'],False),('pmb',['test_tiny_qwen'],False),
                          ('smb',['test_adapter_engine','test_multi','test_parallel'],True),
                          ('empp',['test_tiny_pipeline','test_tiny_pipeline_five'],True)]:
        if not qwen_ok:skipped.append({'suite':name,'modules':mods,'reason':qwen_why})
        elif pin and tf_ver!='5.5.4':skipped.append({'suite':name,'modules':mods,'reason':f'requires transformers==5.5.4 (found {tf_ver})'})
        else:suites[name][1].extend(mods)
    results=[]
    for name,(cwd,mods) in suites.items():
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                 PYTHONPATH=os.pathsep.join([str(cwd),str(cwd/'tests'),str(ROOT)]))
        if sys.platform == 'darwin':
            # macOS aliases /var and /tmp. The launcher requires canonical paths.
            env['TMPDIR'] = str(Path(tempfile.gettempdir()).resolve())
            # Keep local torchrun workers on loopback even without reverse DNS.
            env.setdefault('PET_LOCAL_ADDR', '127.0.0.1')
            env.setdefault('GLOO_SOCKET_IFNAME', 'lo0')
        log=report.parent/(report.stem+'-'+name+'.log');t=time.monotonic()
        suite_ok=True
        with log.open('w') as f:
            for mod in mods:
                f.write(f'=== {mod} ===\n');f.flush()
                pr=subprocess.run([sys.executable,'-B','-m','unittest','-v',mod],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
                if pr.returncode!=0:suite_ok=False
        row={'suite':name,'passed':suite_ok,'log':str(log),'seconds':time.monotonic()-t}
        results.append(row);print(json.dumps(row),flush=True)
    result={'passed':all(x['passed'] for x in results),'suites':results,'skipped':skipped,
            'full_validation':not skipped,'full_checkpoint_merge_executed':False}
    report.write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed'] or (a.require_full and skipped):raise SystemExit(1)
if __name__=='__main__':main()
