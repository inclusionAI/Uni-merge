"""Real CPU tiny random Qwen3.5: all three methods -> export -> HF load -> image forward.

The online processor/PPU runtime and semantic accuracy are NOT tested here.
"""
import copy
import gc
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import patch
import torch
from safetensors.torch import save_file, load_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from pmb.common import ROOT, read, write
from pmb.engine import prepare, doctor, merge, verify


def tiny_config():
    return Qwen3_5Config(
        image_token_id=60, vision_start_token_id=61, vision_end_token_id=62, video_token_id=59,
        text_config={'vocab_size':64,'hidden_size':32,'intermediate_size':64,'num_hidden_layers':2,
          'num_attention_heads':2,'num_key_value_heads':1,'head_dim':16,
          'layer_types':['linear_attention','full_attention'],'linear_conv_kernel_dim':4,
          'linear_key_head_dim':8,'linear_value_head_dim':8,'linear_num_key_heads':2,'linear_num_value_heads':2,
          'max_position_embeddings':128,'partial_rotary_factor':1.,'bos_token_id':1,'eos_token_id':2,'pad_token_id':0,
          'rope_parameters':{'rope_type':'default','rope_theta':10000.,'mrope_section':[2,3,3],
                             'mrope_interleaved':True,'partial_rotary_factor':1.}},
        vision_config={'depth':1,'hidden_size':16,'intermediate_size':32,'num_heads':2,'out_hidden_size':32,
                       'patch_size':2,'temporal_patch_size':1,'spatial_merge_size':2,'num_position_embeddings':16})


class TinyQwen(unittest.TestCase):
    def test_three_methods_real_hf_load_and_multimodal_forward(self):
        torch.manual_seed(41); torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix='pmb-tiny-qwen-') as tmp:
            root=Path(tmp).resolve(); cfg=read(ROOT/'configs/online_pair.json'); cfg['compatibility']=None
            cfg['settings']['poe'] |= {'block_rows':16,'steps':3,'jitter':.01,'tol':.01}
            model=Qwen3_5ForConditionalGeneration(tiny_config()).eval()
            for index,name in enumerate(('base','perception','ocr')):
                expert=copy.deepcopy(model)
                if index:
                    with torch.no_grad():
                        for p in expert.parameters(): p.add_(torch.randn_like(p)*.01*index)
                path=root/name; path.mkdir()
                expert.config.architectures=['Qwen3_5ForConditionalGeneration']
                expert.config.save_pretrained(path); expert.generation_config.save_pretrained(path)
                save_file({k:v.detach().contiguous() for k,v in expert.state_dict().items()},str(path/'model.safetensors'))
                if index==0: cfg['base_path']=str(path)
                else: cfg['experts'][index-1]['path']=str(path)
            write(root/'config.json',cfg)
            for method in ('svc','csp','poe-ebm'):
                with self.subTest(method=method), patch('pmb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                    run=root/method; prepare(root/'config.json',method,run)
                    doctor(run,'cpu'); merge(run,['cpu'],subprocesses=False); verify(run)
                    loaded,info=Qwen3_5ForConditionalGeneration.from_pretrained(
                        run/'merged-model',dtype=torch.bfloat16,local_files_only=True,
                        attn_implementation='eager',output_loading_info=True)
                    self.assertFalse(info.get('missing_keys')); self.assertFalse(info.get('unexpected_keys'))
                    self.assertFalse(info.get('mismatched_keys')); self.assertFalse(info.get('error_msgs'))
                    actual=loaded.state_dict(); index=read(run/'merged-model/model.safetensors.index.json')
                    for key,name in index['weight_map'].items():
                        torch.testing.assert_close(actual[key].cpu(),load_file(run/'merged-model'/name)[key],rtol=0,atol=0)
                    inputs={'input_ids':torch.tensor([[5,61,60,62,8]]),
                        'mm_token_type_ids':torch.tensor([[0,0,1,0,0]]),
                        'attention_mask':torch.ones(1,5,dtype=torch.long),
                        'pixel_values':torch.arange(48).reshape(4,12).to(torch.bfloat16)/48,
                        'image_grid_thw':torch.tensor([[1,2,2]])}
                    with torch.inference_mode(): result=loaded(**inputs,use_cache=False).logits
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertEqual(tuple(result.shape),(1,5,64))
                    # HF CPU loading can retain mmap-backed safetensors storage.
                    # Close all model/state views before TemporaryDirectory
                    # removes files; otherwise NFS can leave .nfs* open-file names.
                    refs=[weakref.ref(loaded)]+[weakref.ref(t) for t in actual.values()]
                    del actual, loaded, info, inputs, result
                    gc.collect()
                    self.assertTrue(all(ref() is None for ref in refs),
                                    'loaded weights remain alive before temporary-directory cleanup')


if __name__=='__main__': unittest.main()
