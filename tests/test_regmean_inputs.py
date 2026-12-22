import importlib.util,json,os,subprocess,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('regmean_data',ROOT/'backends/smb/regmean/regmean_data.py')
data=importlib.util.module_from_spec(spec);spec.loader.exec_module(data)
class RegMeanInputs(unittest.TestCase):
 def test_utf8_calibration_in_ascii_locale(self):
  code = r"""
import json,tempfile
from pathlib import Path
from core.baseline import prepare_inputs
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    pool=root/'pool.jsonl'
    row={'query':'chart \u00b0 \u8868'}
    pool.write_text(json.dumps(row,ensure_ascii=False)+'\n',encoding='utf-8')
    req=dict(method='regmean',base='/base',experts=[dict(name='chart',path='/expert')],
             data={'chart':str(pool)},seed=42,samples_per_expert=1,wudi_output=None,
             output='/output',regmean_alpha=0.9)
    prepare_inputs(req,root)
    from regmean_data import load_sample_records
    result=load_sample_records(root/'work/samples/expert_0.jsonl')
    assert [x['row'] for x in result]==[row]
"""
  env=dict(os.environ,LC_ALL='C',PYTHONUTF8='0',PYTHONCOERCECLOCALE='0',PYTHONDONTWRITEBYTECODE='1')
  subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,env=env,check=True)
 def test_question_only_and_optional_placeholders(self):
  a=data.messages({'question':'<image>\nwhat?','images':['/tmp/a.png']})
  b=data.messages({'question':'what?','images':['/tmp/a.png']})
  self.assertEqual(a,b);self.assertEqual([m['role'] for m in a],['user'])
 def test_answers_never_used(self):
  for row in [dict(query='<image>\nwhat?',response=['SECRET'],images=['/tmp/a.png']),
              dict(messages=[dict(role='user',content='<image>\nwhat?'),dict(role='assistant',content='SECRET')],images=['/tmp/a.png'])]:
   self.assertNotIn('SECRET',json.dumps(data.messages(row)))
 def test_bad_media_and_multiturn(self):
  for row in [dict(question='<image>what?',images=[]),dict(question='<image><image>',images=['/tmp/a.png']),
              dict(messages=[dict(role='assistant',content='no question')])]:
   with self.assertRaises(ValueError):data.messages(row)
 def test_first_user_only(self):
  turns=[dict(role='system',content='sys'),dict(role='user',content='first'),
         dict(role='assistant',content='private'),dict(role='user',content='second')]
  self.assertEqual(data.messages(dict(messages=turns)),data.messages(dict(system='sys',query='first')))
 def test_prompt_generation_without_answer(self):
  class Processor:
   image_processor=types.SimpleNamespace(patch_size=2)
   def apply_chat_template(self,msg,**kw):
    self.msg=msg;self.kw=kw;return 'PROMPT'
   def __call__(self,**kw):return kw
  proc=Processor()
  with patch.dict(sys.modules,{'qwen_vl_utils':types.SimpleNamespace(process_vision_info=lambda *a,**k:([],[],{}))}):
   out=data.inputs(proc,dict(question='hello'))
  self.assertTrue(proc.kw['add_generation_prompt']);self.assertFalse(proc.kw['enable_thinking'])
  self.assertEqual(out['text'],['PROMPT'])
if __name__=='__main__':unittest.main()
