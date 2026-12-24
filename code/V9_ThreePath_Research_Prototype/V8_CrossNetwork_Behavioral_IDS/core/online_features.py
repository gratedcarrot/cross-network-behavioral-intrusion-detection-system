"""O(N) five-minute Zeek history, usable on 11.55 million IoT-SFC connections.
No source, IP or port identifier is used directly as an ML predictor.
"""
from collections import Counter,defaultdict,deque
import numpy as np
import pandas as pd

class Causal300:
 def __init__(self):
  self.q=deque();self.pairs=Counter();self.sources=Counter()
  self.targets=defaultdict(Counter);self.last=-float('inf')
  self.total=0;self.peak=0
 def update(self,d):
  ts=np.asarray(pd.to_numeric(d.ts,errors='raise'),dtype=float)
  if len(ts) and (ts[0]<self.last or np.any(np.diff(ts)<0)):
   raise ValueError('Nonchronological flow chunk')
  src=d['id.orig_h'].astype(str).to_numpy();dst=d['id.resp_h'].astype(str).to_numpy()
  port=d['id.resp_p'].astype(str).to_numpy();proto=d.proto.astype(str).str.lower().to_numpy()
  state=d.conn_state.astype(str).to_numpy()
  pair=np.zeros(len(d),np.int32);srate=np.zeros(len(d),np.int32)
  fanout=np.zeros(len(d),np.int32)
  for i,now in enumerate(ts):
   cutoff=now-300.
   while self.q and self.q[0][0]<cutoff:
    _,ss,dd,pk,is_s0=self.q.popleft()
    self.pairs[pk]-=1
    if self.pairs[pk]==0:del self.pairs[pk]
    self.sources[ss]-=1
    if self.sources[ss]==0:del self.sources[ss]
    if is_s0:
     old=self.targets[ss];old[dd]-=1
     if old[dd]==0:del old[dd]
     if not old:del self.targets[ss]
   ss=src[i];dd=dst[i];pk=(ss,dd,port[i],proto[i])
   is_s0=proto[i]=='tcp' and state[i]=='S0'
   self.pairs[pk]+=1;self.sources[ss]+=1
   if is_s0:
    self.targets[ss][dd]+=1;fanout[i]=len(self.targets[ss])
   pair[i]=self.pairs[pk];srate[i]=self.sources[ss]
   self.q.append((now,ss,dd,pk,is_s0))
  if len(ts):self.last=ts[-1]
  self.total+=len(ts);self.peak=max(self.peak,len(self.q))
  return pair,srate,fanout

def build_features(d,counts):
 pair,src_count,fanout=counts
 proto=d.proto.astype(str).str.lower(); state=d.conn_state.astype(str)
 svc=d.service.fillna('-').astype(str).str.lower()
 hist=d.history.fillna('-').astype(str)
 s0=(proto.eq('tcp')&state.eq('S0')).to_numpy()
 def arr(col):
  val=pd.to_numeric(d[col].replace('-',np.nan),errors='coerce').fillna(0).to_numpy(float)
  return np.log1p(np.clip(val,0,1e12)).astype(np.float32)
 orig=pd.to_numeric(d.orig_ip_bytes.replace('-',np.nan),errors='coerce').fillna(0).to_numpy(float)
 resp=pd.to_numeric(d.resp_ip_bytes.replace('-',np.nan),errors='coerce').fillna(0).to_numpy(float)
 return pd.DataFrame({
  'is_tcp':proto.eq('tcp').to_numpy(np.uint8),
  'is_udp':proto.eq('udp').to_numpy(np.uint8),
  'is_s0':s0.astype(np.uint8),
  'is_sf':state.eq('SF').to_numpy(np.uint8),
  'is_rej':state.eq('REJ').to_numpy(np.uint8),
  'is_rsto':state.eq('RSTO').to_numpy(np.uint8),
  'is_rstos0':state.eq('RSTOS0').to_numpy(np.uint8),
  'is_other_state':(~state.isin(['S0','SF','REJ','RSTO','RSTOS0'])).to_numpy(np.uint8),
  'svc_http':svc.isin(['http','http,ssl']).to_numpy(np.uint8),
  'svc_dns':svc.eq('dns').to_numpy(np.uint8),
  'svc_ssl':svc.isin(['ssl','tls','https']).to_numpy(np.uint8),
  'svc_ssh':svc.eq('ssh').to_numpy(np.uint8),
  'svc_ftp':svc.isin(['ftp','ftp-data']).to_numpy(np.uint8),
  'svc_unknown':svc.isin(['-','unknown','']).to_numpy(np.uint8),
  'hist_s':hist.str.contains('S',regex=False).to_numpy(np.uint8),
  'hist_h':hist.str.contains('h',regex=False).to_numpy(np.uint8),
  'hist_r':hist.str.contains('R',regex=False).to_numpy(np.uint8),
  'ln_duration':arr('duration'),
  'ln_orig_bytes':arr('orig_bytes'),
  'ln_resp_bytes':arr('resp_bytes'),
  'ln_orig_pkts':arr('orig_pkts'),
  'ln_resp_pkts':arr('resp_pkts'),
  'ln_missed_bytes':arr('missed_bytes'),
  'ln_ip_bytes_sum':np.log1p(np.clip(orig+resp,0,1e12)).astype(np.float32),
  'ln_pair_rate300':np.log1p(pair).astype(np.float32),
  'ln_src_rate300':np.log1p(src_count).astype(np.float32),
  'ln_s0_fanout300':np.log1p(fanout).astype(np.float32),
  'pair_rate_ge70':(pair>=70).astype(np.uint8),
  's0_fanout_ge20':(fanout>=20).astype(np.uint8)
 })
