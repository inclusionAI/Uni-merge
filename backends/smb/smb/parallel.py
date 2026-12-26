"""Ordered blocks, parallel expert/operator work on explicitly selected GPUs.

Each lane owns a full model. Statistics for a given (expert, matrix) retain
all samples in their original order: no distributed Gram reduction or change
to the solver. When GPUs outnumber experts, split matrix hooks (and replay the
inputs for each split) rather than changing the accumulation order.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import os
import re
import torch
from . import adapter, cads_flow, engine, gram_cache
from .cads_settings import GENERAL_ROLE
from .fla_guard import protect_replicas
from .common import clean, event, lock, model_path, write
from core.checkpoint_audit.checkpoints import load_inputs


def parse_gpus(value):
    if not re.fullmatch(r'\d+(,\d+)*', value):
        raise ValueError('--gpus must be comma-separated physical GPU IDs')
    ids=[int(x) for x in value.split(',')]
    if len(set(ids))!=len(ids): raise ValueError('duplicate GPU IDs')
    return ['cuda:'+str(i) for i in ids]


def collection_plan(block, roles, lane_count):
    keys=block['linear_keys']
    if not keys or lane_count<1: raise ValueError('empty operator inventory/device list')
    splits=min(len(keys), max(1,(lane_count+len(roles)-1)//len(roles)))
    return [(role, keys[j::splits], j==0) for j in range(splits) for role in roles]


class Replicas:
    def __init__(self, cfg, devices):
        self.devices=list(devices); self.models=[]; self.executors=[]
        if not self.devices: raise ValueError('at least one device required')
        try:
            for device in devices:
                self.models.append(protect_replicas(adapter.load_model(cfg,device)))
                self.executors.append(ThreadPoolExecutor(max_workers=1))
        except BaseException:
            self.close(); raise

    def _call(self, lane, fn, item):
        device=self.devices[lane]
        context=torch.cuda.device(device) if device!='cpu' else nullcontext()
        with context, torch.no_grad():
            return fn(self.models[lane],device,item)

    def map(self, fn, items):
        futures=[self.executors[i%len(self.devices)].submit(self._call,i%len(self.devices),fn,item)
                 for i,item in enumerate(items)]
        try:
            return [f.result() for f in futures]
        except BaseException:
            for f in futures: f.cancel()
            for f in futures:
                if not f.cancelled():
                    try: f.result()
                    except BaseException: pass
            raise

    def each(self, fn):
        return self.map(lambda model,device,_:fn(model,device), range(len(self.devices)))

    def close(self):
        for executor in self.executors: executor.shutdown(wait=True,cancel_futures=True)
        self.executors.clear(); self.models.clear(); gc.collect()
        for device in self.devices:
            if device!='cpu':
                with torch.cuda.device(device): torch.cuda.empty_cache()


def capture_rows(pool,root,state,block,rows):
    shards=[rows[i::len(pool.devices)] for i in range(len(pool.devices))]
    results=pool.map(lambda model,device,part:engine.captured_rows(root,state,model,block,part),shards)
    return {row['id']:next(result[row['id']] for result in results if row['id'] in result) for row in rows}


def collect_parallel(pool, state, block, cached, readers, previous=False, *,
                     anchor=None, root=None, cache=None):
    roles, readers = engine.block_sources(state, block, readers)
    method = state['method']
    rows = engine.calibration_rows(state['samples'], block, method)
    source = dict(zip(roles, readers[1:]))
    if any(r['role'] == GENERAL_ROLE for r in rows):
        source[GENERAL_ROLE] = readers[0]
    by_role = {role: [r for r in rows if r['role'] == role] for role in source}
    stats, missing = {}, []
    for role, group in by_role.items():
        hit = cache.load(group) if cache else None
        if hit is None:
            missing.append(role)
            stats[role] = {}
        else:
            stats[role] = hit

    def carrier(role):
        return anchor if anchor is not None else source[role]

    if root is not None:
        # Only a miss needs hidden states. If the preceding block was a hit,
        # recapture at this exact entrance on the frozen prefix for this role.
        def entrance(model, device, role):
            adapter.install_source(model, carrier(role))
            return engine.captured_rows(root, state, model, block, by_role[role])

        needed = [role for role in missing if any(r['id'] not in cached for r in by_role[role])]
        for part in pool.map(entrance, needed):
            cached.update(part)
    if previous:
        def replay(model, device, role):
            with adapter.active_block(model, block['name']):
                adapter.install_source(model, carrier(role), block['name'])
                return {r['id']: adapter.replay(model, block, cached[r['id']]) for r in by_role[role]}
        outputs = pool.map(replay, missing)
        return [], {k: v for out in outputs for k, v in out.items()}

    def task(model, device, item):
        role, keys, keep = item
        small = dict(block, linear_keys=keys)
        event('parallel_collect', device=device, block=block['name'], role=role, operators=keys)
        settings = state['config']['settings']
        stat, out = engine.collect(model, small, cached, by_role[role], source[role], readers[0], method,
                                   len(roles), keep_outputs=keep and method in ('esm', *cads_flow.METHODS),
                                   gram_tail_tokens=settings.get('gram_tail_tokens'),
                                   settings=settings, anchor=anchor)
        return role, stat, out

    plan = collection_plan(block, missing, len(pool.devices)) if missing else []
    outputs = {}
    for role, part, out in pool.map(task, plan):
        if set(stats[role]) & set(part):
            raise ValueError('duplicate operator statistics')
        stats[role].update(part)
        outputs.update(out)
    if any(set(part) != set(block['linear_keys']) for part in stats.values()):
        raise ValueError('missing operator statistics')
    if cache:
        for role in missing:
            cache.store(by_role[role], stats[role])
    # The optional final group is a statistic only. It never adds a reader.
    return [stats[role] for role in source], outputs


def combine_parallel(pool,state,block,stats,readers):
    roles, readers = engine.block_sources(state, block, readers)
    gen_stats = None
    if len(stats) != len(roles):
        if state['method'] != 'calibflow' or len(stats) != len(roles) + 1:
            raise ValueError('expert statistics count mismatch')
        stats, gen_stats = stats[:-1], stats[-1]
    def task(model,device,key):
        event('parallel_solve',device=device,block=block['name'],key=key)
        return engine.combine(dict(block,linear_keys=[key]),stats,readers,state['method'],
                              state['config']['settings'],device,gen_stats=gen_stats)
    parts=pool.map(task,block['linear_keys'])
    return ({k:v for values,_ in parts for k,v in values.items()},
            {k:v for _,metrics in parts for k,v in metrics.items()})


def run_native_blocks(root, state, pool, readers, limit=None):
    """Ordered CADS/ESM replay, shared by the serial and multi-lane drivers."""
    rows, method = state['samples'], state['method']
    anchor = engine.load_anchor(state['config'], readers[0])
    completed = 0
    last = None
    cached = {}
    for block in state['blocks']:
        b_rows = engine.calibration_rows(rows, block, method)
        previous = engine.checked_block(root, state, block)
        cache = gram_cache.for_block(state, block, anchor)
        if cache and previous is not None:
            # Resume without materializing already committed activations.
            cached.clear()
            last = None
            continue
        counts = cache.counts if cache else None
        if block.get('table'):
            if previous is None:
                def solve_table(model, device, _):
                    return engine.table_block(root, state, model, block, b_rows, readers, anchor=anchor, cache=cache)
                values, metrics = pool.map(solve_table, [None])[0]
                engine.store_block(root, state, block, values, metrics, cache_counts=counts)
                del values
                completed += 1
        else:
            # A custom scope may omit entire intermediate vision blocks. A
            # fresh native entrance then includes those missing transformations.
            if last and block['family'] == 'merger' and block.get('input_block') == last['name']:
                cached = {k: {'h': v['h'], 'kw': {}} for k, v in cached.items()}
            elif last is None or not _consecutive(last, block):
                cached.clear()
            stats, cached = collect_parallel(pool, state, block, cached, readers,
                                             previous is not None, anchor=anchor, root=root, cache=cache)
            if previous is None:
                values, metrics = combine_parallel(pool, state, block, stats, readers)
                engine.store_block(root, state, block, values, metrics, cache_counts=counts)
                del values, stats
                completed += 1
            last = block
        event('block_complete', block=block['name'], reused=previous is not None)
        if limit is not None and completed >= limit:
            return False
    return True


def _consecutive(last, block):
    before, _, i = last['name'].rpartition('.')
    after, _, j = block['name'].rpartition('.')
    return before == after and i.isdigit() and j.isdigit() and int(j) == int(i) + 1


def run_blocks(root,state,pool,readers,limit=None):
    rows=state['samples']; completed=0
    if state['method'] == 'esm' or state['method'] in cads_flow.METHODS:
        return run_native_blocks(root,state,pool,readers,limit)
    else:
        from . import modulefit as mf
        scope_policy=state['config'].get('parameter_scope_policy')
        mf_cfg=mf.resolve_settings(state['config']['settings'],scope_policy) if state['method']=='modulefit' else None
        vis_readers = engine.visual_fallback_readers(state, readers)
        pool.each(lambda model,device:adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers))
        first=0
        for i,block in enumerate(state['blocks']):
            previous=engine.checked_block(root,state,block)
            if previous is None: first=i; break
            pool.each(lambda model,device:adapter.install_values(model,previous[0])); first=i+1
        if state['method']=='modulefit' and first>0:
            pool.each(lambda model,device:mf.configure_fast_prefix_attention(model,device,state['blocks'][:first],scope_policy))
        if any(engine.checked_block(root,state,b) is not None for b in state['blocks'][first:]):
            raise ValueError('noncontiguous RegMean++ block receipts')
        cached=None
        cached_row_ids=None
        teacher_cached=None
        teacher_family=None
        token_meta=None
        for i in range(first,len(state['blocks'])):
            block=state['blocks'][i]
            b_roles, b_readers = engine.block_sources(state, block, readers)
            raw_b_rows = engine.calibration_rows(rows,block,state['method'])
            block_rows = [r for r in raw_b_rows if r['role'] in set(b_roles)]
            block_row_ids = tuple(r['id'] for r in block_rows)
            if block.get('table'):
                tbl_cache = cached if cached_row_ids == block_row_ids else None
                values,metrics=pool.map(lambda model,device,_:engine.table_block(root,state,model,block,block_rows,readers,tbl_cache),[None])[0]
                pool.each(lambda model,device:adapter.install_values(model,values))
                engine.store_block(root,state,block,values,metrics)
                del values
                cached=None
                cached_row_ids=None
                teacher_cached=None
                teacher_family=None
                completed+=1
                if limit is not None and completed>=limit: return False
                continue
            if block['family'] in engine.VISUAL and len(b_roles) == 1:
                values,metrics=engine.single_donor_block(block,b_roles,b_readers,block_rows)
                def _install_donor(model,device,bname=block['name'],vals=values):
                    adapter.install_fallbacks(model,state['scope'],readers,prefix=bname,visual_readers=vis_readers)
                    adapter.install_values(model,vals)
                pool.each(_install_donor)
                engine.store_block(root,state,block,values,metrics); del values
                cached=None
                cached_row_ids=None
                teacher_cached=None
                teacher_family=None
                completed+=1; event('block_complete',block=block['name'],reused=False,parallel=True,single_donor=b_roles[0])
                if limit is not None and completed>=limit: return False
                continue
            if cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or cached_row_ids != block_row_ids:
                cached=capture_rows(pool,root,state,block,block_rows)
                cached_row_ids=block_row_ids
                teacher_cached=None
                teacher_family=None
            if block['family']=='merger': cached={k:{'h':v['h'],'kw':{}} for k,v in cached.items()}
            use_mf=(state['method']=='modulefit' and mf.is_modulefit_block(block,scope_policy))
            if use_mf:
                if token_meta is None:
                    token_meta=mf.build_token_metadata(rows,lambda r:engine.input_value(root,state,r),state['config']['base_path'],pool.models[0].config)
                if block['family']=='merger' and teacher_cached is not None and teacher_family=='vision':
                    teacher_cached={k:{'h':v['h'],'kw':{}} for k,v in teacher_cached.items()}
                    teacher_family='merger'
                elif teacher_cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or teacher_family!=block['family']:
                    teacher_cached=mf.capture_teacher_entrances(pool.models,pool.devices,pool.executors,block,block_rows,b_roles,b_readers,lambda r:engine.input_value(root,state,r))
                    if block['family']=='merger':
                        teacher_cached={k:{'h':v['h'],'kw':{}} for k,v in teacher_cached.items()}
                    teacher_family=block['family']
                    def _restore_student(model,device,done=state['blocks'][:i]):
                        adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers)
                        for pb in done:
                            adapter.install_values(model,engine.checked_block(root,state,pb)[0])
                        mf.configure_fast_prefix_attention(model,device,done,scope_policy)
                    pool.each(_restore_student)
                need_sub = ('attention' in mf_cfg['stages'] or 'ffn' in mf_cfg['stages'])
                t_targets=mf.step_teacher_block(pool.models,pool.devices,pool.executors,block,teacher_cached,block_rows,b_roles,b_readers,need_subtargets=need_sub)
                pool.each(lambda model,device,bname=block['name']:adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,prefix=bname,visual_readers=vis_readers))
                values,mf_metrics=mf.refine_block(pool.models,pool.devices,pool.executors,block=block,student_cached=cached,teacher_targets=t_targets,token_meta=token_meta,rows=block_rows,roles=b_roles,mf_cfg=mf_cfg,regmean_alpha=state['config']['settings']['regmean_alpha'],readers=b_readers)
                metrics={'modulefit':mf_metrics}
                del t_targets
            else:
                teacher_cached=None
                teacher_family=None
                stats,_=collect_parallel(pool,state,block,cached,readers)
                values,metrics=combine_parallel(pool,state,block,stats,readers)
                def install(model,device):
                    adapter.install_fallbacks(model,state['scope'],readers,prefix=block['name'],visual_readers=vis_readers)
                    adapter.install_values(model,values)
                pool.each(install)
                del stats
            engine.store_block(root,state,block,values,metrics); del values
            shards=[block_rows[j::len(pool.devices)] for j in range(len(pool.devices))]
            def _replay_part(model, device, part):
                with adapter.active_block(model, block['name']):
                    return {r['id']: adapter.replay(model, block, cached[r['id']]) for r in part}
            pieces=pool.map(_replay_part, shards)
            cached={k:v for piece in pieces for k,v in piece.items()}
            completed+=1; event('block_complete',block=block['name'],reused=False,parallel=True)
            if limit is not None and completed>=limit: return False
    return True


def _run_modulefit_torchrun(root, devices, limit=None):
    import json, os, socket, subprocess, sys, tempfile
    from pathlib import Path
    from .common import ROOT as SMB_ROOT
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    fd, res_file = tempfile.mkstemp(prefix='modulefit-dist-result-', suffix='.json', dir='/tmp')
    os.close(fd)
    res_path = Path(res_file)
    try:
        cmd = [
            sys.executable, '-B', '-m', 'torch.distributed.run',
            '--nnodes=1',
            f'--nproc-per-node={len(devices)}',
            '--rdzv-backend=c10d',
            f'--rdzv-endpoint=127.0.0.1:{port}',
            '--module', 'smb.modulefit_dist',
            '--state-dir', str(root),
            '--devices', ','.join(devices),
            '--parent-locked',
            '--export-final',
            '--result-json', str(res_path),
        ]
        if limit is not None:
            cmd += ['--block-limit', str(limit)]
        env = dict(os.environ)
        pypath = os.pathsep.join([str(SMB_ROOT), str(SMB_ROOT.parents[1])])
        if env.get('PYTHONPATH'):
            pypath = pypath + os.pathsep + env['PYTHONPATH']
        env['PYTHONPATH'] = pypath
        subprocess.run(cmd, cwd=SMB_ROOT, env=env, check=True)
        return json.loads(res_path.read_text(encoding='utf-8'))
    finally:
        res_path.unlink(missing_ok=True)


def merge(root,devices,limit=None):
    if len(devices)==1: return engine.merge(root,devices[0],limit)
    if len(set(devices))!=len(devices): raise ValueError('duplicate devices')
    root=clean(root); state=engine.load_run(root,inputs=True)
    with lock(root/'.run.lock'):
        model_type = state['sources'][0].get('config', {}).get('model_type', 'qwen3_5')
        if (state['method']=='modulefit'
                and all(str(d).startswith('cuda:') for d in devices)
                and model_type not in adapter.QWEN_MOE_MODEL_TYPES
                and os.environ.get('SMB_MODULEFIT_NO_TORCHRUN') != '1'):
            return _run_modulefit_torchrun(root,devices,limit)
        environments=[adapter.environment(d,state['config']['seed'],state['config']['settings']['cpu_threads'],True,model_type=model_type) for d in devices]
        for env in environments: engine.checked_doctor(root,state,env)
        write(root/'execution-runtime.json',environments[0])
        write(root/'parallel-runtime.json',{'devices':devices,'mode':'ordered_blocks_expert_operator_parallel',
                                          'sample_reduction':False,'runtime':environments})
        if (model_path(root)/'_SUCCESS.json').exists(): return engine.verify(root)
        readers=load_inputs(state['config'])
        if not all(engine.checked_block(root,state,b) is not None for b in state['blocks']):
            if state['method'] == 'esm':
                from .tuner_guard import install
                install()
            pool=Replicas(state['config'],devices)
            try: complete=run_blocks(root,state,pool,readers,limit)
            finally: pool.close()
            if not complete: return {'status':'PARTIAL_BLOCK_RUN_NOT_EXPORTED'}
        return engine.export(root,state,readers)
