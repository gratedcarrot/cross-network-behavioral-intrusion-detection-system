"""V8: causal multiscale host/service behavior + flow morphology.

All learned predictors are independent of literal IP, UID, exact ports, timestamps,
dataset identifiers, labels and attack session metadata. Identifiers group previous
traffic only. Features for an event use only current and earlier events.

The long normality rate is an unlabeled, protected EMA; it is NOT supervised target
adaptation and is deliberately not trusted as proof a flow is benign.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from v7_behavior import CausalBehavior300, FEATURES as B_FEATURES

AUTH_PORTS=frozenset(('21','22','23','25','110','143','445','3389','5900'))
WEB_PORTS=frozenset(('80','443','8080','8443','8000','8008'))
DNS_PORTS=frozenset(('53','5353'))
IOT_PORTS=frozenset(('1883','8883','5683','5684'))

def port_role(port, service):
    p=str(port); s=str(service).lower()
    if p in AUTH_PORTS or s in ('ftp','ssh','smtp','pop3','imap','smb','ntlm'):return 'auth'
    if p in WEB_PORTS or s in ('http','https','ssl','tls'):return 'web'
    if p in DNS_PORTS or s=='dns':return 'dns'
    if p in IOT_PORTS or s.startswith('mqtt') or s=='coap':return 'iot'
    return 'other'

@dataclass
class EMA:
    last:float=0.
    short:float=0.
    long:float=0.
    fail_short:float=0.
    fail_long:float=0.
    good_short:float=0.
    protected_updates:int=0
    n:int=0

EXTRA_FEATURES=(
    'em_src_rate_short','em_src_rate_long','em_src_burst_ratio',
    'em_src_fail_short','em_src_fail_long','em_src_fail_shift',
    'em_role_rate_short','em_role_rate_long','em_role_burst_ratio',
    'em_role_auth','em_role_web','em_role_dns','em_role_iot',
    'em_local_adaptation_protected',
    'flow_log_duration','flow_log_orig_pkts','flow_log_resp_pkts',
    'flow_log_orig_bytes','flow_log_resp_bytes','flow_log_ip_bytes',
    'flow_response_fraction','flow_packet_asymmetry'
)
FEATURES=tuple(B_FEATURES)+EXTRA_FEATURES

class HostBehavior:
    """Bounded state: two EMAs per observed source/protocol and source/protocol/role.

    Short and long time scales are exponential count memories with 45 s and 900 s
    decay. Repeated failures with a strong short-term burst block long updates,
    so the immediate burst does not rapidly become the reference baseline.

    Candidate states are pruned by inactivity every 100k events. The 5-min
    distinct-peer counters are maintained by V7's exact finite-window engine.
    """
    def __init__(self,short=45.,long=900.,max_idle=3600.):
        self.short=float(short);self.long=float(long)
        self.max_idle=float(max_idle)
        self.host=defaultdict(EMA);self.roles=defaultdict(EMA)
        self.behavior=CausalBehavior300()
        self.last=-float('inf');self.events=0;self.guard_events=0

    def _update(self, record, now, failed, good, prevent_long):
        if record.n:
            dt=max(0.,now-record.last)
            a=math.exp(-dt/self.short);b=math.exp(-dt/self.long)
            record.short*=a;record.fail_short*=a;record.good_short*=a
            record.long*=b;record.fail_long*=b
        record.last=now
        record.short+=1.;record.fail_short+=int(failed)
        record.good_short+=int(good)
        if not prevent_long:
            record.long+=1.;record.fail_long+=int(failed)
        else:
            record.protected_updates+=1
        record.n+=1
        return record

    def _prune(self,now):
        for d in (self.host,self.roles):
            for k in list(d):
                if now-d[k].last>self.max_idle:
                    del d[k]

    def update(self, frame):
        if not len(frame):return pd.DataFrame(columns=FEATURES)
        ts=pd.to_numeric(frame.ts,errors='raise').to_numpy(float)
        if not np.isfinite(ts).all() or ts[0]<self.last or np.any(np.diff(ts)<0):
            raise ValueError('Nonmonotonic or nonfinite Zeek timestamps')
        behavior=self.behavior.update(frame)
        arr=np.zeros((len(frame),len(EXTRA_FEATURES)),dtype=np.float32)
        src=frame['id.orig_h'].astype(str).to_numpy()
        proto=frame.proto.astype(str).str.lower().to_numpy()
        state=frame.conn_state.astype(str).to_numpy()
        serv=frame.service.astype(str).to_numpy()
        ports=frame['id.resp_p'].astype(str).to_numpy()
        failure=np.isin(state,['S0','REJ','RSTO','RSTOS0','RSTRH','SH','SHR']) & (proto=='tcp')
        good=np.isin(state,['SF','S1','S2','S3'])
        def numbers(name):
            return pd.to_numeric(frame[name].replace('-',np.nan),errors='coerce').fillna(0).to_numpy(float)
        op=numbers('orig_pkts');rp=numbers('resp_pkts')
        ob=numbers('orig_bytes');rb=numbers('resp_bytes')
        oip=numbers('orig_ip_bytes');rip=numbers('resp_ip_bytes')
        dur=numbers('duration')
        bfail=behavior['bh_failure_fraction_300'].to_numpy(float)
        bevents=np.expm1(behavior['bh_ln_events_300'].to_numpy(float))
        for i,now in enumerate(ts):
            key=(src[i],proto[i])
            role=port_role(ports[i],serv[i])
            rkey=(src[i],proto[i],role)
            h=self.host[key];r=self.roles[rkey]
            # Evaluates source history BEFORE current event, then updates to
            # include the current event. No target ground truth is consulted.
            dt=max(0.,now-h.last) if h.n else 1e6
            sh=h.short*math.exp(-dt/self.short)
            lh=h.long*math.exp(-dt/self.long)
            fail=(h.fail_short*math.exp(-dt/self.short))
            # A guarded long-memory update is deliberately conservative and
            # independent of target labels/model scores.
            protected = bool((sh>=8. and
                 (fail/max(sh,1.)>=.50 or sh/max(lh,1.)>=5.))
                 or (bfail[i]>=.80 and bevents[i]>=15.))
            h=self._update(h,now,failure[i],good[i],protected)
            r=self._update(r,now,failure[i],good[i],protected)
            if protected:self.guard_events+=1
            hsh=h.short/self.short
            hlo=h.long/self.long
            rsh=r.short/self.short
            rlo=r.long/self.long
            den=max(h.fail_short,0.)+max(h.good_short,0.)+1e-3
            failsh=h.fail_short/max(h.short,1.)
            faillo=h.fail_long/max(h.long,1.)
            features=(
                np.log1p(hsh),np.log1p(hlo),np.log1p((hsh+0.01)/(hlo+0.01)),
                failsh,faillo,max(-1.,min(1.,failsh-faillo)),
                np.log1p(rsh),np.log1p(rlo),np.log1p((rsh+.01)/(rlo+.01)),
                float(role=='auth'),float(role=='web'),
                float(role=='dns'),float(role=='iot'),
                float(protected),
                np.log1p(np.clip(dur[i],0,1e12)),
                np.log1p(np.clip(op[i],0,1e12)),
                np.log1p(np.clip(rp[i],0,1e12)),
                np.log1p(np.clip(ob[i],0,1e12)),
                np.log1p(np.clip(rb[i],0,1e12)),
                np.log1p(np.clip(oip[i]+rip[i],0,1e12)),
                rp[i]/max(1.,op[i]+rp[i]),
                abs(op[i]-rp[i])/max(1.,op[i]+rp[i])
            )
            arr[i]=features
            self.events+=1
            if self.events%100000==0:self._prune(now)
        self.last=float(ts[-1])
        result=pd.concat([behavior,pd.DataFrame(arr,columns=EXTRA_FEATURES)],axis=1)
        if tuple(result.columns)!=FEATURES:raise AssertionError('Feature order mismatch')
        if not np.isfinite(result.to_numpy(np.float32)).all():
            raise ValueError('Nonfinite behavioral features')
        return result

class EpisodeDecisions:
    """Forward-only alert escalation, based on independently scored specialist cues.

    Direct evidence always produces an alert; an episode becomes active only
    after TWO source-trained positives within 120 s for the SAME source,
    transport protocol, and semantic service role. While active, traffic is
    alerted only if current behavioral support is nontrivial. No backfilling.
    """
    def __init__(self,active_seconds=120.,evidence_seconds=120.):
        self.active_seconds=float(active_seconds)
        self.evidence_seconds=float(evidence_seconds)
        self.state={}
        self.last=-float('inf')
        self.active_connections=0

    def decide(self, frame, X, heads):
        n=len(frame)
        ts=pd.to_numeric(frame.ts).to_numpy(float)
        if n and (ts[0]<self.last or np.any(np.diff(ts)<0)):
            raise ValueError('Episodes require chronological connection order')
        direct=np.asarray(heads,dtype=bool)
        propagated=direct.copy()
        src=frame['id.orig_h'].astype(str).to_numpy()
        proto=frame.proto.astype(str).str.lower().to_numpy()
        ports=frame['id.resp_p'].astype(str).to_numpy()
        svc=frame.service.astype(str).to_numpy()
        ev=np.expm1(X['bh_ln_events_300'].to_numpy(float))
        failed=X['bh_failure_fraction_300'].to_numpy(float)
        burst=X['em_src_burst_ratio'].to_numpy(float)
        for i,now in enumerate(ts):
            k=(src[i],proto[i],port_role(ports[i],svc[i]))
            last,dcount,active=self.state.get(k,(-1e15,0,-1e15))
            if now-last>self.evidence_seconds:dcount=0
            if direct[i]:
                dcount+=1
                if dcount>=2 and ev[i]>=5:
                    active=now+self.active_seconds
            elif active>=now and ev[i]>=5 and (failed[i]>=.30 or burst[i]>=.8):
                propagated[i]=True
                self.active_connections+=1
            # Crucial: do not extend an episode from mere propagation.
            self.state[k]=(now if direct[i] else last,dcount,active)
            if (i%100000)==0 and len(self.state)>30000:
                self.state={k:v for k,v in self.state.items()
                            if now-max(v[0],v[2])<3600}
        if n:self.last=float(ts[-1])
        return {'direct':direct,'episode':propagated}
