"""Variable-device, layer-partitioned RegMean calibration and merge.
Each worker runs the same 256 examples, recording only its owned input Grams.
This avoids keeping a full set of Gram matrices on every worker. Explicitly records redundant
forward computation in timing. No evaluation framework files are modified.
"""
import argparse,contextlib,hashlib,json,os,re,shutil,struct,time,traceback
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[3])]
from core.parameter_scope import checkpoint_manifest, mean_delta, embedding_average_scope, equal_embedding_mean
import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file
from regmean_tables import TOKEN, HEAD, frequencies, head_solve, token_ids
from regmean_data import inputs, load_sample_records
from regmean_position_embedding import PositionGramCollector


def dump(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def filename(name):return name.replace('.','_')+'.pt'


def index(path):return json.load(open(Path(path)/'model.safetensors.index.json'))['weight_map']


def tensor(path,idx,name):
    with safe_open(str(Path(path)/idx[name]),framework='pt',device='cpu') as f:
        return f.get_tensor(name)


def shrink(g,alpha):return alpha*g+(1-alpha)*torch.diag(g.diag())


def solve(tables,grams,alpha,transpose=True,device='cuda',base=None):
    size=grams[0].shape[0]
    rhs_shape=tables[0].T.shape if transpose else tables[0].shape
    with torch.autocast(device_type=torch.device(device).type,enabled=False):
        lhs=torch.zeros(size,size,device=device,dtype=torch.float32)
        rhs=torch.zeros(rhs_shape,device=device,dtype=torch.float32)
        for w,g in zip(tables,grams):
            g=shrink(g.to(device=device,dtype=torch.float32),alpha)
            w=w.to(device=device,dtype=torch.float32)
            if not bool(torch.isfinite(g).all()) or not bool(torch.isfinite(w).all()):raise ValueError('Non-finite inputs')
            lhs.add_(g);rhs.add_(g@(w.T if transpose else w))
        active=lhs.diag()!=0
        dead=~active
        if bool(dead.any()):
            if base is None:raise ValueError('Base weights required for unobserved dimensions')
            if bool((lhs[dead]!=0).any()) or bool((lhs[:,dead]!=0).any()) or bool((rhs[dead]!=0).any()):
                raise ValueError('Zero diagonal with nonzero row/column/RHS')
            result=(base.T if transpose else base).to(device=device,dtype=torch.float32).clone()
            reduced=lhs[active][:,active]
            reduced_rhs=rhs[active]
        else:
            reduced=lhs;reduced_rhs=rhs
        if bool(active.any()):
            c,info=torch.linalg.cholesky_ex(reduced)
            if int(info)!=0:raise ValueError('Observed subspace not positive definite; no automatic ridge')
            solved=torch.cholesky_solve(reduced_rhs,c)
            if bool(dead.any()):result[active]=solved
            else:result=solved
        if not bool(torch.isfinite(result).all()):raise ValueError('Non-finite solve')
        result=result.T if transpose else result
        return result.to(dtype=torch.bfloat16).cpu().contiguous()


def partitions(base, scope_manifest=None, num_gpus=1):
    if num_gpus < 1: raise ValueError("At least one GPU required")
    idx=index(base);shapes={}
    for f in set(idx.values()):
        with open(Path(base)/f,'rb') as h:meta=json.loads(h.read(struct.unpack('<Q',h.read(8))[0]))
        shapes.update({k:v['shape'] for k,v in meta.items() if k!='__metadata__'})
    manifest=checkpoint_manifest(base) if scope_manifest is None else json.loads(Path(scope_manifest).read_text())
    names=embedding_average_scope(manifest)['solver_names']
    if not names or len(set(names))!=len(names):
        raise ValueError('Expected a nonempty unique solver scope')
    for n in names:
        if n not in idx or n not in shapes or len(shapes[n])!=2:
            raise ValueError(f'Invalid solver parameter: {n}')
    if any(n.startswith('mtp.') for n in names):
        raise ValueError('Unexpected solver scope')
    size=lambda n:shapes[n][0 if n.endswith('pos_embed.weight') else 1]
    buckets=[[] for _ in range(num_gpus)];cost=[0]*num_gpus
    for n in sorted(names,key=lambda n:-(size(n)**2)):
        rank=min(range(num_gpus),key=lambda i:cost[i]);buckets[rank].append(n);cost[rank]+=size(n)**2
    return names,buckets


def worker(rank,cfg,bucket):
    if not bucket: return
    torch.set_num_threads(4);torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    work=Path(cfg['work']);started=time.perf_counter()
    from transformers import AutoConfig,AutoProcessor
    import transformers
    processor=AutoProcessor.from_pretrained(cfg['base'],trust_remote_code=True,local_files_only=True)
    records=[]
    for expert,path in enumerate([] if cfg.get('resume_from_grams',False) else cfg['experts']):
        stage=time.perf_counter()
        cls=getattr(transformers,AutoConfig.from_pretrained(path,trust_remote_code=True,local_files_only=True).architectures[0])
        model=cls.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':rank},
                 attn_implementation='sdpa',trust_remote_code=True,local_files_only=True).eval().requires_grad_(False)
        modules=dict(model.named_modules());params=dict(model.named_parameters())
        grams={};counts={};handles=[]
        def hook_for(name):
            def hook(module,args):
                x=args[0].detach().reshape(-1,args[0].shape[-1])
                if not len(x):return
                # Single-example, no padding. Input tokens only; reference answers are not consumed.
                if name not in grams:
                    grams[name]=torch.zeros(x.shape[1],x.shape[1],dtype=torch.float32)
                    counts[name]=0
                with torch.autocast(device_type='cuda',enabled=False):
                    # One dxd transfer per layer/call. Token chunks bound temporary FP32 input memory.
                    g=torch.zeros(x.shape[1],x.shape[1],device=x.device,dtype=torch.float32)
                    for a in range(0,len(x),2048):
                        z=x[a:a+2048].float();g.addmm_(z.T,z)
                    grams[name].add_(g.cpu())
                counts[name]+=len(x)
            return hook
        for name in bucket:
            if name in (TOKEN, HEAD) or name.endswith('pos_embed.weight'):continue
            module=modules[name[:-7]]
            if not isinstance(module,torch.nn.Linear):raise TypeError(f'Not Linear: {name} {type(module)}')
            handles.append(module.register_forward_pre_hook(hook_for(name)))
        pos=PositionGramCollector(model.model.visual) if 'model.visual.pos_embed.weight' in bucket else None
        rows=load_sample_records(work/'samples'/f'expert_{expert}.jsonl')
        load_seconds=time.perf_counter()-stage;forward_started=time.perf_counter();token_total=0
        with torch.inference_mode(), (pos if pos is not None else contextlib.nullcontext()):
            for number,record in enumerate(rows):
                batch=inputs(processor,record['row'])
                token_total+=batch['input_ids'].numel()
                batch={k:v.to(rank) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
                # Backbone avoids constructing unused vocabulary logits, same layer activations.
                output=model.model(**batch,use_cache=False,return_dict=True)
                if HEAD in bucket:
                    hook_for(HEAD)(None,(output.last_hidden_state,))
                if TOKEN in bucket:
                    ids=token_ids(batch,model.config).cpu()
                    if TOKEN not in grams:
                        grams[TOKEN]=torch.zeros(modules[TOKEN[:-7]].num_embeddings,dtype=torch.int64)
                        counts[TOKEN]=0
                    grams[TOKEN].scatter_add_(0,ids,torch.ones_like(ids))
                    counts[TOKEN]+=ids.numel()
                del output
                print(f'CALIB rank={rank} expert={expert} sample={number+1}/256 tokens={token_total}',flush=True)
                del batch
        for h in handles:h.remove()
        dest=work/'grams'/f'expert_{expert}';dest.mkdir(parents=True,exist_ok=True)
        if pos is not None:
            grams['model.visual.pos_embed.weight']=pos.sum_gram;counts['model.visual.pos_embed.weight']=pos.count
        if set(grams)!=set(bucket):raise ValueError('Some assigned modules did not execute')
        for name,g in grams.items():
            if not counts[name] or not bool(torch.isfinite(g).all()):raise ValueError(f'Bad Gram {name}')
            torch.save({'gram':g/counts[name],'count':counts[name]},dest/filename(name))
        report=dict(rank=rank,expert=expert,examples=len(rows),input_tokens=token_total,
                    load_seconds=load_seconds,calibration_and_save_seconds=time.perf_counter()-forward_started,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated())
        dump(work/f'calibration_{rank}_{expert}.json',report);records.append(report)
        del model,params,modules,grams,pos
        import gc;gc.collect();torch.cuda.empty_cache()
    solve_start=time.perf_counter();indices=[index(p) for p in cfg['experts']];base_index=index(cfg['base'])
    merged=work/'merged';merged.mkdir(exist_ok=True)
    for name in bucket:
        matrix_start=time.perf_counter()
        tables=[tensor(p,i,name) for p,i in zip(cfg['experts'],indices)]
        gs=[torch.load(work/'grams'/f'expert_{j}'/filename(name),map_location='cpu',weights_only=True)['gram'] for j in range(len(cfg['experts']))]
        if name==TOKEN:
            result=frequencies(tables,gs)
            dead=[]
        else:
            dead=(sum(g.diag() for g in gs)==0).nonzero().flatten().tolist()
        base=tensor(cfg['base'],base_index,name) if dead else None
        if name==HEAD:
            result=head_solve(tables,gs,cfg['alpha'],'cuda',base=base)
        elif name!=TOKEN:
            result=solve(tables,gs,cfg['alpha'],transpose=not name.endswith('pos_embed.weight'),base=base)
        if dead:
            dump(work/'merged'/(filename(name)+'.nullspace.json'),dict(parameter=name,indices=dead,policy='preserve_base_exact_zero_dimensions'))
            print(f'BASE_PRESERVED {name} count={len(dead)} indices={dead}',flush=True)
        torch.save(result,merged/(filename(name)+'.tmp'));(merged/(filename(name)+'.tmp')).replace(merged/filename(name));print(f'SOLVED rank={rank} {name} load_solve_save_seconds={time.perf_counter()-matrix_start:.3f}',flush=True)
    dump(work/f'worker_{rank}_complete.json',dict(rank=rank,matrices=len(bucket),
         total_seconds=time.perf_counter()-started,solve_seconds=time.perf_counter()-solve_start))


def worker_entry(rank,cfg,bucket):
    log=Path(cfg['work'])/f'worker_{rank}.log'
    with open(log,'a',buffering=1,encoding='utf-8') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        try:worker(rank,cfg,bucket)
        except BaseException:
            traceback.print_exc();raise


def assemble(cfg,names):
    source=Path(cfg['base']);idx=index(source);out=Path(cfg['output'])
    scope=embedding_average_scope(checkpoint_manifest(source));average=set(scope['average_names'])
    expert_mean_set=set(scope.get('policy', {}).get('expert_mean_keys', ()))
    expert_indices=[index(p) for p in cfg['experts']]
    out.mkdir(exist_ok=False);weight_map={};total=0
    files=sorted(set(idx.values()))
    for j,srcfile in enumerate(files):
        shard={}
        with safe_open(str(source/srcfile),framework='pt',device='cpu') as f:
            for name in f.keys():
                if name in names:
                    value=torch.load(Path(cfg['work'])/'merged'/filename(name),map_location='cpu',weights_only=True)
                    if tuple(value.shape)!=tuple(f.get_slice(name).get_shape()):raise ValueError('Shape mismatch '+name)
                elif name in expert_mean_set and name in average:
                    value=equal_embedding_mean(tensor(p,i,name) for p,i in zip(cfg['experts'],expert_indices))
                elif name in average:
                    value=mean_delta(f.get_tensor(name), (tensor(p,i,name) for p,i in zip(cfg['experts'],expert_indices)))
                else:
                    value=f.get_tensor(name)
                    if value.is_floating_point() and not name.startswith('mtp.'):value=value.to(torch.bfloat16)
                if not bool(torch.isfinite(value).all()):raise ValueError('Non-finite output '+name)
                shard[name]=value.contiguous();total+=value.numel()*value.element_size()
        filename_out=f'model-{j+1:05d}-of-{len(files):05d}.safetensors'
        save_file(shard,str(out/filename_out),metadata={'format':'pt'})
        weight_map.update({name:filename_out for name in shard});del shard
    for f in Path(cfg['base']).iterdir():
        if f.is_file() and f.suffix in ['.json','.txt','.jinja','.model','.py'] and f.name!='model.safetensors.index.json':shutil.copy2(f,out/f.name)
    dump(out/'model.safetensors.index.json',dict(metadata={'total_size':total},weight_map=weight_map))
    dump(out/'regmean_run_manifest.json',cfg)
    (out/'MERGE_COMPLETE').write_text('Validated finite tensor values, shapes and full weight index.\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--num-gpus',type=int,default=None);a=p.parse_args()
    cfg=json.load(open(a.config));work=Path(cfg['work']);start=time.perf_counter()
    num_gpus=torch.cuda.device_count() if a.num_gpus is None else a.num_gpus
    if num_gpus < 1 or num_gpus > torch.cuda.device_count():
        raise RuntimeError('Requested GPU count must be positive and no greater than visible GPUs')
    cfg['num_gpus']=num_gpus
    names,buckets=partitions(cfg['base'],num_gpus=num_gpus)
    scope=embedding_average_scope(checkpoint_manifest(cfg['base']));cfg['parameter_scope']=scope
    dump(work/'parameter_scope.json',scope)
    dump(work/'partitions.json',buckets)
    if Path(cfg['output']).exists():raise FileExistsError(cfg['output'])
    mp.set_start_method('spawn',force=True)
    procs=[mp.Process(target=worker_entry,args=(r,cfg,b)) for r,b in enumerate(buckets)]
    for p in procs:p.start()
    try:
        while any(p.is_alive() for p in procs):
            if any(p.exitcode not in (None,0) for p in procs):raise RuntimeError('RegMean worker failed; see worker logs')
            time.sleep(5)
        for p in procs:p.join()
        if any(p.exitcode!=0 for p in procs):raise RuntimeError('RegMean worker failure')
    except BaseException:
        for p in procs:
            if p.is_alive():p.terminate()
        for p in procs:p.join()
        raise
    solve_done=time.perf_counter();assemble(cfg,set(names))
    dump(work/'COMPLETE.json',dict(total_seconds=time.perf_counter()-start,
         calibration_and_solve_seconds=solve_done-start,assemble_seconds=time.perf_counter()-solve_done))
    print('REGMEAN COMPLETE',flush=True)

if __name__=='__main__':main()
