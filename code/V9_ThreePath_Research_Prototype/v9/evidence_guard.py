#!/usr/bin/env python3
"""Version-9 exploratory three-path evidence verifier for frozen V8.

Only connection fields and causal events are used at inference.
No target labels, known hostile IP addresses, dataset identifiers, absolute
time-of-day, or retrospective/future samples influence alert decisions.
Development caveat: fixed rule WAS designed after inspecting ToN-IoT and CTU.
"""
from collections import defaultdict, deque, Counter
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

@dataclass
class _Record:
    long_events: deque = field(default_factory=deque)
    short_events: deque = field(default_factory=deque)
    destinations: Counter = field(default_factory=Counter)
    peer_services: Counter = field(default_factory=Counter)
    last_seen: float = -1e15

class CausalS0Verifier:
    """Retain a V8 TCP/S0 alert when ONE behavioral path is observed.

    HORIZONTAL: >=2 distinct TCP/S0 target hosts in past/current 300 s.
    BURST: >=8 TCP/S0 connections by the source in past/current 1 s.
    REPEAT: >=5 TCP/S0 connection attempts to SAME target host and
            target port in past/current 300 s.

    REJ and every other non-S0 state pass the verifier unchanged.

    Uses ephemeral source/target identities only as aggregation keys, never
    as fixed predictors or reputation lists. A successful S0 decision may
    rely on any earlier event including other destinations; only S0 events
    contribute to the three evidence paths. Forward-only, no backfill.
    """
    def __init__(self,window=300.,burst_window=1.,min_targets=2,
                 burst_events=8,repeat_events=5,prune_after=3600.):
        self.window=float(window);self.burst_window=float(burst_window)
        self.min_targets=int(min_targets);self.burst_events=int(burst_events)
        self.repeat_events=int(repeat_events);self.prune_after=float(prune_after)
        self.records=defaultdict(_Record)
        self.last=-float("inf");self.n=0;self.s0_seen=0
        self.paths=Counter()

    def allow(self,frame):
        n=len(frame)
        if not n:return np.ones(0,dtype=bool)
        ts=pd.to_numeric(frame['ts'],errors='raise').to_numpy(np.float64)
        if not np.isfinite(ts).all() or ts[0] < self.last or (np.diff(ts)<0).any():
            raise ValueError('V9 S0 evidence must be evaluated in chronological order')
        src=frame['id.orig_h'].astype(str).to_numpy(str)
        dst=frame['id.resp_h'].astype(str).to_numpy(str)
        port=frame['id.resp_p'].astype(str).to_numpy(str)
        proto=frame['proto'].astype(str).str.lower().to_numpy(str)
        state=frame['conn_state'].astype(str).to_numpy(str)
        approved=np.ones(n,dtype=bool)
        for i,now in enumerate(ts):
            if proto[i]!='tcp' or state[i]!='S0':
                continue
            self.s0_seen+=1
            # State key is ephemeral and source-specific; no hardcoded host.
            r=self.records[src[i]]
            while r.long_events and r.long_events[0][0] < now-self.window:
                _,prev_dst,prev_port=r.long_events.popleft()
                r.destinations[prev_dst]-=1
                if not r.destinations[prev_dst]:del r.destinations[prev_dst]
                pair=(prev_dst,prev_port)
                r.peer_services[pair]-=1
                if not r.peer_services[pair]:del r.peer_services[pair]
            while r.short_events and r.short_events[0]<now-self.burst_window:
                r.short_events.popleft()
            pair=(dst[i],port[i])
            r.long_events.append((now,dst[i],port[i]))
            r.short_events.append(now)
            r.destinations[dst[i]]+=1
            r.peer_services[pair]+=1
            horiz=len(r.destinations)>=self.min_targets
            rapid=len(r.short_events)>=self.burst_events
            repeated=r.peer_services[pair]>=self.repeat_events
            approved[i]=horiz or rapid or repeated
            if horiz:self.paths['horizontal']+=1
            if rapid:self.paths['rapid']+=1
            if repeated:self.paths['repeat']+=1
            r.last_seen=now
            self.n+=1
            if self.n%100000==0 and len(self.records)>30000:
                self.records=defaultdict(_Record,{k:v for k,v in self.records.items()
                             if now-v.last_seen<=self.prune_after})
        self.last=float(ts[-1])
        return approved

class V9GuardedEpisodes:
    def __init__(self):
        from v8_representation import EpisodeDecisions
        self.original=EpisodeDecisions()
        self.evidence=CausalS0Verifier()
        self.suppressed_alerts=0
    @property
    def active_connections(self):
        return self.original.active_connections
    def decide(self,frame,features,direct_heads):
        original=self.original.decide(frame,features,direct_heads)
        keep=self.evidence.allow(frame)
        propagated=original['episode'] & keep
        self.suppressed_alerts+=int((original['episode']&~keep).sum())
        return {'direct':original['direct'], 'episode':propagated}

def make_v9_evaluator(bundle,chunk_size=10000):
    from evaluate_v8 import Evaluator
    ev=Evaluator(bundle,chunk_size)
    ev.episodes=V9GuardedEpisodes()
    return ev

def finish_v9(ev):
    result=ev.finish()
    result['methods']['v9_three_path_episodes']=result['methods'].pop('v8_episodes')
    for k in ('by_protocol','by_attack_family','by_day'):
        for group,value in result[k].items():
            value['v9_three_path_episodes']=value.pop('v8_episodes')
    result['audit']['v9_alerts_suppressed_post_episode']=ev.episodes.suppressed_alerts
    result['audit']['v8_episodes_extra_alerts_before_guard']=result['audit'].pop('episodes_extra_alerts')
    result['v9_guard_three_paths']={'tcp_S0_destination_diversity_300s':2,
            'tcp_S0_events_per_source_1s':8,
            'tcp_S0_repeats_to_same_destination_port_300s':5,
            'non_S0_traffic':'no suppression',
            'position':'after original V8 direct+episode inference, not before',
            'target_labels_used_by_inference':False}
    result['qualification']='Retrospective ToN-IoT/CTU development; not blind final validation.'
    return result
