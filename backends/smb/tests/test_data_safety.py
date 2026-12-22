import copy
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
import torch
from smb.common import ROOT,clean,read,write,save,tensors,lock
from smb.data import input_record,sample_source,check_images,OCR_PLAIN
from smb.engine import validate_config


class DataSafety(unittest.TestCase):
    def test_answer_is_not_read(self):
        class Answer(dict):
            def get(self,key,*args):
                if key=='content': raise AssertionError('read reference answer')
                return super().get(key,*args)
        raw={'messages':[{'role':'user','content':'<image>选什么？\nA. 甲\nB. 乙'},Answer(role='assistant')], 'images':['/image.png']}
        row=input_record(raw,'perception','/training.jsonl',7)
        self.assertFalse(row['reference_answer_consumed']); self.assertNotIn('target',row)

    def test_ocr_instruction_preserved_without_answer(self):
        raw={'messages':[{'role':'user','content':'<image>识别图中的文字，把思考过程放在<analyze></analyze>中，把识别的到文字放在<answer></answer>中。'},
                         {'role':'assistant','content':'private answer must not enter'}],'images':['/a.png']}
        row=input_record(raw,'ocr','/train',1)
        self.assertEqual(row['question'],raw['messages'][0]['content'].removeprefix('<image>'))
        self.assertNotIn('private',json.dumps(row))

    def test_generic_ocr_prompt_preserved(self):
        raw={'messages':[{'role':'user','content':'<image>other'},{'role':'assistant','content':'a'}],'images':['/a']}
        row=input_record(raw,'ocr','/t',1)
        self.assertEqual(row['question'],'other')
        self.assertFalse(row['reference_answer_consumed'])

    def test_sampling_deterministic_and_image_tamper_rejected(self):
        with tempfile.TemporaryDirectory(prefix='smb-data-') as tmp:
            root=Path(tmp).resolve(); source=root/'train.jsonl'
            rows=[]
            for i in range(12):
                path=root/f'{i}.png'; Image.new('RGB',(16,16),(i*17,20,40)).save(path)
                rows.append({'messages':[{'role':'user','content':f'<image>问题{i}\nA. 甲\nB. 乙'},
                                         {'role':'assistant','content':'answer secret'}],'images':[str(path)]})
            source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            first,info=sample_source(source,'perception',8,42)
            second,_=sample_source(source,'perception',8,42)
            self.assertEqual(first,second); self.assertEqual(info['physical_lines'],12)
            self.assertNotIn('answer secret',json.dumps(first))
            Image.new('RGB',(16,16),(0,0,0)).save(first[0]['images'][0])
            with self.assertRaises(ValueError): check_images(first)

    def test_short_dataset_does_not_silently_reduce_budget(self):
        with tempfile.TemporaryDirectory(prefix='smb-short-') as tmp:
            path=Path(tmp)/'empty.jsonl'; path.write_text('')
            with self.assertRaises(ValueError): sample_source(path,'perception',32,42)

    def test_unknown_configuration_and_nonfinite_rejected(self):
        cfg=read(ROOT/'configs/esm.json')
        for mutate in (lambda c:c['settings'].update(extra=1),lambda c:c.update(unreviewed=True),
                       lambda c:c['settings'].update(regmean_alpha=float('nan')),lambda c:c['settings'].update(esm_scale=0)):
            bad=copy.deepcopy(cfg); mutate(bad)
            with self.assertRaises(ValueError): validate_config(bad)

    def test_default_budgets(self):
        esm=read(ROOT/'configs/esm.json'); reg=read(ROOT/'configs/regmean-plusplus.json')
        self.assertEqual(esm['samples_per_domain'],32); self.assertEqual(reg['samples_per_domain'],256)
        for field in ('sampling_pool_per_domain','training_sources','seed','base_path','experts'):
            self.assertEqual(esm[field],reg[field])

    def test_immutable_json_conflict(self):
        with tempfile.TemporaryDirectory(prefix='smb-atomic-') as tmp:
            path=Path(tmp).resolve()/'value.json'; write(path,{'v':1}); write(path,{'v':1})
            with self.assertRaises(FileExistsError): write(path,{'v':2})
            self.assertEqual(read(path),{'v':1})

    def test_immutable_tensor_conflict_and_tamper(self):
        with tempfile.TemporaryDirectory(prefix='smb-tensors-') as tmp:
            path=Path(tmp).resolve()/'value.safetensors'; checksum=save(path,{'v':torch.ones(2)})
            save(path,{'v':torch.ones(2)})
            with self.assertRaises(FileExistsError): save(path,{'v':torch.zeros(2)})
            with self.assertRaises(ValueError): tensors(path,'not-a-checksum')
            self.assertEqual(tensors(path,checksum)['v'].sum(),2)

    def test_symlink_write_rejected(self):
        with tempfile.TemporaryDirectory(prefix='smb-link-') as tmp:
            root=Path(tmp).resolve(); (root/'real').mkdir(); (root/'alias').symlink_to(root/'real')
            with self.assertRaises(ValueError): write(root/'alias/x.json',{})

    def test_lock_prevents_double_writer(self):
        with tempfile.TemporaryDirectory(prefix='smb-lock-') as tmp:
            path=Path(tmp).resolve()/'lock'
            with lock(path):
                with self.assertRaises(RuntimeError):
                    with lock(path): pass


if __name__=='__main__': unittest.main()
