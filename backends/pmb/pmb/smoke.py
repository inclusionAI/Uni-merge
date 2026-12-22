from .common import model_path
"""Synthetic image+text inference only; never used to choose merge settings."""
from pathlib import Path
from .common import clean, event, lock, read, runtime, sha, write
from .engine import load_run, verify


def smoke(root, device):
    import torch
    import transformers
    from PIL import Image, ImageDraw
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
    from .kernels import finite
    root = clean(root); state = load_run(root); verify(root)
    with lock(root/'smoke/.lock'):
        runtime(device)
        if device != 'cpu':
            free, _ = torch.cuda.mem_get_info(int(device.split(':')[1]))
            if free < state['output_bytes'] + 16 * 1024**3:
                raise ValueError('inference smoke requires model-size plus 16 GiB free GPU memory')
        config = AutoConfig.from_pretrained(model_path(root), local_files_only=True, trust_remote_code=False)
        if config.model_type != 'qwen3_5':
            raise ValueError('smoke supports Qwen3.5 only')
        config.text_config.mtp_num_hidden_layers = 0
        config._attn_implementation = 'eager'
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path(root), config=config, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={'': device}, attn_implementation='eager', output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise ValueError('inference model loading reported missing/mismatched/error keys')
        if any(not k.startswith('mtp.') for k in info.get('unexpected_keys', [])):
            raise ValueError('unexpected non-MTP output weights')
        model.eval().requires_grad_(False)
        processor = AutoProcessor.from_pretrained(state['config']['base_path'], trust_remote_code=False,
                                                  local_files_only=True, max_pixels=65536)
        img = Image.new('RGB', (112,112), (255,255,255))
        ImageDraw.Draw(img).rectangle((24,24,88,88), fill=(220,20,20))
        messages = [{'role':'user', 'content':[{'type':'image'}, {'type':'text','text':'Describe the visible shape briefly.'}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[img], return_tensors='pt')
        inputs = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits
            finite(logits, 'synthetic smoke logits')
            result = model.generate(**inputs, do_sample=False, max_new_tokens=8)
        new = result[0, inputs['input_ids'].shape[1]:].cpu().tolist()
        if not new:
            raise ValueError('smoke produced no new tokens')
        report = {'run_id':state['run_id'], 'method':state['method'], 'torch':torch.__version__,
                  'transformers':transformers.__version__, 'device':device,
                  'output_manifest_sha256':sha(model_path(root)/'merge_manifest.json'),
                  'generated_token_ids':new, 'synthetic_input_only':True,
                  'status':'SYNTHETIC_INFERENCE_PASSED_NOT_BUSINESS_EVALUATED'}
        # Receipts may differ with runtime; keep attempts rather than overwrite.
        import time
        write(root/'smoke'/f'report-{time.time_ns()}.json', report)
        event('synthetic_inference_passed', **report)
