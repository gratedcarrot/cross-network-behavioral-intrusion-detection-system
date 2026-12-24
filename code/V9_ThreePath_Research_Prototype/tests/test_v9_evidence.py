#!/usr/bin/env python3
"""Synthetic V9 invariants. These are software checks, not accuracy evidence."""
from pathlib import Path
import sys,unittest
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v9.evidence_guard import CausalS0Verifier

def frame(rows):
    return pd.DataFrame(rows,columns=['ts','id.orig_h','id.resp_h','id.resp_p','proto','conn_state'])

class TestThreePath(unittest.TestCase):
    def test_horizontal(self):
        x=frame([(1.,'src','a','10','tcp','S0'),(2.,'src','b','11','tcp','S0')])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False,True])
    def test_rapid_vertical(self):
        x=frame([(1+i*.01,'src','a',str(i),'tcp','S0') for i in range(8)])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False]*7+[True])
    def test_repeated_service(self):
        x=frame([(1+i*30,'src','a','1177','tcp','S0') for i in range(5)])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False]*4+[True])
    def test_benign_vertical_like_remains_unapproved(self):
        x=frame([(1+i*3,'src','a',str(10000+i),'tcp','S0') for i in range(100)])
        self.assertFalse(CausalS0Verifier().allow(x).any())
    def test_non_s0_not_suppressed(self):
        x=frame([(1,'src','a','9','tcp','REJ'),(2,'src','a','9','udp','S0'),
                 (3,'src','a','9','tcp','SF')])
        self.assertTrue(CausalS0Verifier().allow(x).all())
    def test_window_expiration(self):
        x=frame([(0,'src','a','77','tcp','S0'),(305,'src','b','78','tcp','S0'),
                 (610,'src','c','79','tcp','S0')])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False,False,False])
    def test_separate_sources(self):
        x=frame([(1,'first','a','1','tcp','S0'),(2,'second','b','1','tcp','S0')])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False,False])
    def test_same_port_diff_dest_not_repeat(self):
        x=frame([(i*30,'src',str(i),'1234','tcp','S0') for i in range(5)])
        self.assertEqual(CausalS0Verifier().allow(x).tolist(),[False,True,True,True,True])
    def test_chunk_invariance(self):
        x=frame([(1+i*.1,'src',str(i%3),str(i%5),'tcp','S0') for i in range(60)])
        a=CausalS0Verifier().allow(x)
        v=CausalS0Verifier();b=np.r_[v.allow(x.iloc[:7]),v.allow(x.iloc[7:12]),v.allow(x.iloc[12:])]
        self.assertTrue(np.array_equal(a,b))
    def test_added_ground_truth_label_cannot_affect_gate(self):
        x=frame([(1+i*10,'src','a','9','tcp','S0') for i in range(9)])
        x['label']=[0,1,0,1,0,1,0,1,0]
        a=CausalS0Verifier().allow(x)
        x['label']=1-x['label']
        b=CausalS0Verifier().allow(x)
        self.assertTrue(np.array_equal(a,b))
    def test_no_backfill(self):
        x=frame([(1,'src','a','1','tcp','S0'),(2,'src','b','2','tcp','S0')])
        z=CausalS0Verifier().allow(x)
        self.assertFalse(z[0]);self.assertTrue(z[1])
    def test_backward_time_rejected(self):
        x=frame([(2,'src','a','1','tcp','S0'),(1,'src','a','1','tcp','S0')])
        with self.assertRaises(ValueError):CausalS0Verifier().allow(x)
    def test_incremental_backward_rejected(self):
        v=CausalS0Verifier()
        v.allow(frame([(2,'src','a','1','tcp','S0')]))
        with self.assertRaises(ValueError):
            v.allow(frame([(1,'src','b','2','tcp','S0')]))

if __name__=='__main__':unittest.main(verbosity=2)
