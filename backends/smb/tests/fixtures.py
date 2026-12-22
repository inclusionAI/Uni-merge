import copy
from pathlib import Path
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from smb.common import ROOT, read, write, sha


def tiny_config():
    return Qwen3_5Config(image_token_id=60,vision_start_token_id=61,vision_end_token_id=62,video_token_id=59,
        text_config={'vocab_size':64,'hidden_size':32,'intermediate_size':64,'num_hidden_layers':2,
          'num_attention_heads':2,'num_key_value_heads':1,'head_dim':16,
          'layer_types':['linear_attention','full_attention'],'linear_conv_kernel_dim':4,
          'linear_key_head_dim':8,'linear_value_head_dim':8,'linear_num_key_heads':2,'linear_num_value_heads':2,
          'max_position_embeddings':128,'partial_rotary_factor':1.,'bos_token_id':1,'eos_token_id':2,'pad_token_id':0,
          'rope_parameters':{'rope_type':'default','rope_theta':10000.,'mrope_section':[2,3,3],
                             'mrope_interleaved':True,'partial_rotary_factor':1.}},
        vision_config={'depth':2,'hidden_size':16,'intermediate_size':32,'num_heads':2,'out_hidden_size':32,
                       'patch_size':2,'temporal_patch_size':1,'spatial_merge_size':2,'num_position_embeddings':16})


def inputs():
    return {'input_ids':torch.tensor([[5,61,60,60,60,60,62,8]]),
            'mm_token_type_ids':torch.tensor([[0,0,1,1,1,1,0,0]]),
            'attention_mask':torch.ones(1,8,dtype=torch.long),
            'pixel_values':torch.arange(192).reshape(16,12).float()/192,
            'image_grid_thw':torch.tensor([[1,4,4]])}


def fixture(root):
    torch.manual_seed(818); torch.set_num_threads(1)
    cfg=read(ROOT/'configs/esm.json'); cfg['compatibility']=None
    cfg['samples_per_domain']=1; cfg['sampling_pool_per_domain']=1; cfg['settings']['cpu_threads']=1
    model=Qwen3_5ForConditionalGeneration(tiny_config()).eval()
    for i,name in enumerate(('base','perception','ocr')):
        expert=copy.deepcopy(model)
        if i:
            with torch.no_grad():
                for p in expert.parameters(): p.add_(torch.randn_like(p)*.005*i)
        path=root/name; path.mkdir()
        expert.config.architectures=['Qwen3_5ForConditionalGeneration']
        expert.config.save_pretrained(path); expert.generation_config.save_pretrained(path)
        save_file({k:v.detach().contiguous() for k,v in expert.state_dict().items()},str(path/'model.safetensors'))
        if not i: cfg['base_path']=str(path)
        else: cfg['experts'][i-1]['path']=str(path)
    rows = []
    for i, role in enumerate(('perception', 'ocr')):
        image = root / (role + '.png')
        Image.new('RGB', (8, 8), (i, 0, 0)).save(image)
        rows.append({'id': role + '_1', 'role': role, 'images': [str(image)],
                     'image_sha256': {str(image): sha(image)}, 'reference_answer_consumed': False})
    values={r['id']:inputs() for r in rows}
    write(root/'config.json',cfg)
    return cfg,(rows,values)
