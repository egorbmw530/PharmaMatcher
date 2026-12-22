"""Contracts that affect molecular candidate breadth and inference safety."""
import unittest
import numpy as np
import torch
from src.entity_matching.multiencoder import MultiEncoder,identity_topk,masks,multi_positive_infonce
from src.entity_matching.multiencoder_inference import NameOnlyIndex

class MultiEncoderContracts(unittest.TestCase):
 def test_aliases_are_aggregated_before_topk(self):
  result=identity_topk([.99,.98,.97,.9],['A','A','A','B'],2)
  self.assertEqual([r[0] for r in result],['A','B'])

 def test_related_identity_not_negative_or_positive(self):
  p,n=masks(['A','B','C'],['parent','parent','other'],['A'*14+'-AAAAAAAAAA-A','B'*14+'-AAAAAAAAAA-A','A'*14+'-BBBBBBBBBB-B'])
  self.assertFalse(p[0,1]);self.assertFalse(n[0,1]);self.assertFalse(n[0,2])

 def test_missing_positive_is_excluded_without_nan_gradients(self):
  z=torch.nn.functional.normalize(torch.randn(5,768),dim=1).requires_grad_()
  p,n=masks(['A','A','B','B','C'],['a','a','b','b','c'],['A'*14+'-AAAAAAAAAA-A']*2+['B'*14+'-AAAAAAAAAA-A']*2+['C'*14+'-AAAAAAAAAA-A'])
  loss,stats=multi_positive_infonce(z,p,n);loss.backward()
  self.assertTrue(torch.isfinite(z.grad).all());self.assertEqual(stats['skipped_anchors'],1)

 def test_untrained_languages_and_ambiguous_language_are_blocked(self):
  model=MultiEncoder()
  for language in ['zh','ru']:
   with self.assertRaises(RuntimeError):model(torch.randn(1,384),language)
  with self.assertRaises(ValueError):model(torch.randn(1,384),'auto')

 def test_low_score_still_returns_unique_suggestions(self):
  model=MultiEncoder();model.freeze('en');calls=[]
  def encode(names,language):
   calls.append((names,language));out=np.zeros((len(names),768),'float32');out[:,0]=1;return out
  names=[dict(original_name=n,normalized_name=n.lower(),language='en',molecule_id=m) for n,m in [('Drug-A','A'),('Drug A','A'),('Alternate','A'),('Other','B')]]
  vectors=np.zeros((4,768),'float32');vectors[:,0]=[1,1,.9,.8];vectors[:,1]=np.sqrt(1-vectors[:,0]**2)
  index=NameOnlyIndex(model,names,vectors,encode)
  result=index.search('Drug-A','en',hidden=True,k=5,mode='neural',threshold=1.1)
  self.assertFalse(result['accepted']);self.assertEqual([r['molecule_id'] for r in result['suggestions']],['A','B'])
  self.assertFalse(result['automatic_merge']);self.assertEqual(calls,[(['drug-a'],'en')])
  with self.assertRaises(TypeError):index.search('x','en',true_molecule_id='A')

 def test_failed_validation_guard_requires_experimental_opt_in(self):
  with self.assertRaises(RuntimeError):NameOnlyIndex(MultiEncoder(),[],np.empty((0,768)),lambda a,b:None,guard_passed=False)

if __name__=='__main__':unittest.main()
