"""Read-only observed numerical status, not live process state or model quality."""
from collections import Counter
import json
from .common import clean,read


def summary(root):
    from .engine import load_run
    root=clean(root); state=load_run(root,sources=False)
    latest={}; logs=[]
    for path in sorted((root/'logs').glob('*/*.log')):
        logs.append(str(path))
        with path.open() as stream:
            for line in stream:
                if not line.startswith('{'): continue
                try: row=json.loads(line)
                except json.JSONDecodeError: continue
                if row.get('event')!='regmean_numerics': continue
                stage=path.stem
                latest[(stage,row.get('key'))]=row|{'log':str(path)}
    problems=[]; fallbacks=[]
    for (stage,key),row in latest.items():
        brief={k:row.get(k) for k in ('block','key','status','solver','diagnosis','original_device_fp32_relative_residual',
               'original_solution_cpu64_relative_residual','cpu64_reference_relative_residual',
               'fp32_cast_solution_cpu64_relative_residual','condition_2_cpu64','equilibrated_condition_2_cpu64',
               'error_type','error','log')}
        brief['stage']=stage
        if row['status']!='PASSED': problems.append(brief)
        elif row['solver']=='cpu_float64_diagonally_equilibrated_solve': fallbacks.append(brief)
    return {'status':'READ_ONLY_NUMERICAL_STATUS_NOT_LIVE_PROCESS_MONITOR',
            'stage':'external_baseline_not_E1_or_E2','run':str(root),
            'samples':dict(Counter(r['role'] for r in state['samples'])),
            'alpha':state['config']['settings']['regmean_alpha'],
            'numerics_policy':state.get('numerics_policy'),
            'migration':read(root/'migration.json') if (root/'migration.json').exists() else None,
            'doctor_marker':(root/'doctor/_SUCCESS.json').exists(),
            'completed_block_markers':sum((root/'blocks'/b['id']/'_SUCCESS.json').exists() for b in state['blocks']),
            'total_blocks':len(state['blocks']),'delivery_marker':(root/'DELIVERY.json').exists(),
            'latest_log_paths':logs[-8:],
            'solver_counts_in_latest_events':dict(Counter(r.get('solver','pending_or_failed') for r in latest.values())),
            'incomplete_or_failed_matrices':problems[-12:],
            'successful_fallback_count':len(fallbacks),'successful_fallback_examples':fallbacks[:12],
            'business_evaluated':False,'rubric_insight_validated':False}
