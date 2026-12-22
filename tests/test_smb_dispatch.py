import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core import baseline
class Dispatch(unittest.TestCase):
 def test_all_requested_gpus_reach_smb_merge(self):
  for method in ('esm','regmean-plusplus','calibflow'):
   with self.subTest(method=method),tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp).resolve();tmp=str(root);(root/'state').mkdir();(root/'state/_PREPARED.json').touch()
    req={'method':method,'run':tmp,'output':tmp+'/model'}
    with patch.object(baseline,'stage') as stage,patch.object(baseline.subprocess,'run'),patch.object(baseline,'immutable'),patch.object(baseline,'sha'),patch.object(baseline,'package_identity'):
     baseline.execute(req,[3,1,7])
    calls={c.args[1]:c.args for c in stage.call_args_list}
    self.assertEqual(calls['merge'][-1],['--gpus','3,1,7'])
    self.assertEqual(calls['doctor'][-1],['--device','cuda:3'])
if __name__=='__main__':unittest.main()
