"""Regression tests for full-corpus conversion, partitioning and reference indexing."""
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import torch

from prepare_full_smpl import convert
from full_smpl_campaign import make_shards
from instanttrack.smpl import read_human, load_humans
from instanttrack.motion import MotionLib


class FullCorpusTests(unittest.TestCase):
    def test_reset_from_singleton_tail_bin_has_a_valid_next_frame(self):
        from instanttrack.env import TrackingSim
        # The failed full-corpus shard ended in a 301-frame clip. Force its
        # final bin rather than relying on a rare random draw to expose this.
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for length in (2, 51, 101, 301):
                starts = torch.arange(0, length, 50, device=device)
                motion = SimpleNamespace(num_bins=len(starts), bin_start=starts,
                    clip_end=torch.tensor([length-1], device=device),
                    bin_clip=torch.zeros(len(starts), dtype=torch.long, device=device))
                env = SimpleNamespace(motion=motion, device=device, G_max=1.,
                    bin_G=torch.zeros(len(starts), device=device),
                    bin_w_avg=torch.ones(len(starts), device=device),
                    fail_reset=0., focus_static=False, focus_q=None)
                last_bin=torch.full((128,),len(starts)-1,dtype=torch.long,device=device)
                with patch('torch.multinomial',return_value=last_bin):
                    frames,_=TrackingSim.sample_frames(env,128)
                self.assertTrue(bool(((frames>=0)&(frames+1<length)).all()))
                # Exercise the actual following reference lookup too.
                torch.arange(length,device=device)[frames+1]

    def test_compact_human_equals_original(self):
        rng=np.random.default_rng(8)
        original={'pose_aa':rng.normal(0,.2,(9,72)), 'smpl_joints':rng.normal(size=(9,24,3)),
                  'fps':50., 'original_pose_aa':np.zeros((5,72)), 'original_fps':30.}
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);p=tmp/'clip.pkl';joblib.dump(original,p)
            result=convert('human','clip',p.read_bytes(),str(tmp),None)
            self.assertNotIn('error',result)
            before=read_human(p);after=read_human(tmp/'clip.npz')
            for a,b in zip(before[:2],after[:2]):np.testing.assert_allclose(a,b,atol=1e-6)
            p.unlink()
            j,r=load_humans(tmp,['clip'],[9],'cpu')
            # Float32 20 ms timestamps can interpolate a sample by < 1e-6.
            np.testing.assert_allclose(j.numpy(),before[0],atol=2e-6,rtol=3e-6)
            self.assertEqual(r.shape,(9,3,3))
            # SONIC omits the final resampled endpoint: observed source example
            # original=292 at 30 Hz, human=485 at 50 Hz, robot=1168 at 120 Hz.
            j,_=load_humans(tmp,['clip'],[11],'cpu')
            torch.testing.assert_close(j[-1],j[-2])
            with self.assertRaises(ValueError):load_humans(tmp,['clip'],[13],'cpu')

    def test_shards_cover_training_once_and_exclude_validation(self):
        rows=[{'clip':f'clip{i}','frames50':n,'split':'train'} for i,n in enumerate([4,5,3,2])]
        rows += [{'clip':'heldout','frames50':3,'split':'validation'}]
        manifest={'robot':'g1','paired':rows,'splits':{'train':[r['clip'] for r in rows[:-1]],'eval128':['heldout']}}
        with tempfile.TemporaryDirectory() as tmp:
            shards=make_shards(manifest,Path(tmp),8)
        flat=sum(shards,[])
        self.assertCountEqual(flat,manifest['splits']['train'])
        self.assertEqual(len(set(flat)),len(flat))
        lengths={r['clip']:r['frames50'] for r in rows}
        self.assertTrue(all(sum(lengths[n] for n in shard)<=8 for shard in shards))

    def test_reference_bins_and_contact_match_clipwise_definition(self):
        class Kin:
            tracked_idx=[0]
            def forward(self,p,R,v,w,q,qd):return p[:,None],R[:,None],v[:,None],w[:,None]
        def loader(name):
            n=int(name);p=np.zeros((n,3),dtype='float32');p[:,2]=np.arange(n)*.001
            return p,np.tile([1.,0.,0.,0.],(n,1)),np.zeros((n,2)),50.
        motion=MotionLib(['61','7'],Kin(),'cpu',loader)
        self.assertEqual(motion.bin_start.tolist(),[0,50,61])
        self.assertEqual(motion.bin_clip.tolist(),[0,0,1])
        self.assertEqual(motion.frame_bin.tolist(),[0]*50+[1]*11+[2]*7)
        motion.set_ref_contact([0])
        expected=[]
        for n in [61,7]:
            z=torch.arange(n)*.001
            expected.append((z < z.quantile(.05)+.015).float())
        torch.testing.assert_close(motion.ref_contact[:,0],torch.cat(expected))
        for start,n in zip(motion.clip_starts_cpu,motion.clip_lengths_cpu):
            torch.testing.assert_close(motion.body_p[start:start+n,0],motion.root_p[start:start+n])


if __name__=='__main__':unittest.main()
