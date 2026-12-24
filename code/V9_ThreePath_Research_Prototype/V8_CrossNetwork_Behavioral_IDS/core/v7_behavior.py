"""V7 causal host-protocol behavior. No labels, IP literals, or raw ports as predictors.

All 5-minute aggregates are computed BEFORE scoring that same event (including
the current event, as the previous V5 feature schema did). Source IP is used
only to group history, not passed to the learned model.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import numpy as np
import pandas as pd

FEATURES = (
    "bh_is_tcp", "bh_is_udp", "bh_is_s0", "bh_is_rej", "bh_is_sf",
    "bh_ln_events_300", "bh_ln_failed_300",
    "bh_failure_fraction_300", "bh_ln_distinct_dst_300",
    "bh_ln_distinct_ports_300", "bh_ln_distinct_dest_port_300",
    "bh_destination_diversity_300", "bh_port_diversity_300",
    "bh_pair_diversity_300", "bh_current_failed"
)
FAIL_STATES = frozenset(("S0", "REJ", "RSTO", "RSTOS0", "RSTRH", "SH", "SHR"))

@dataclass
class Group:
    count: int = 0
    fail: int = 0

class CausalBehavior300:
    def __init__(self, window_seconds=300.0):
        self.window = float(window_seconds)
        self.queue = deque()
        self.counts = defaultdict(Group)
        self.dst = defaultdict(Counter)
        self.ports = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.last = float("-inf")
        self.total = 0
        self.peak = 0

    def _expire(self, cutoff):
        while self.queue and self.queue[0][0] < cutoff:
            _, key, dst, port, failed = self.queue.popleft()
            g = self.counts[key]
            g.count -= 1
            g.fail -= failed
            for mapping, item in ((self.dst, dst), (self.ports, port), (self.pairs, (dst, port))):
                counter = mapping[key]
                counter[item] -= 1
                if counter[item] == 0:
                    del counter[item]
                if not counter:
                    del mapping[key]
            if g.count == 0:
                del self.counts[key]

    def update(self, frame):
        if not len(frame):
            return pd.DataFrame(columns=FEATURES)
        ts = pd.to_numeric(frame["ts"], errors="raise").to_numpy(float)
        if not np.isfinite(ts).all() or ts[0] < self.last or np.any(np.diff(ts) < 0):
            raise ValueError("Causal behavior input must be globally chronological")
        src = frame["id.orig_h"].astype(str).to_numpy()
        dst = frame["id.resp_h"].astype(str).to_numpy()
        port = frame["id.resp_p"].astype(str).to_numpy()
        proto = frame["proto"].astype(str).str.lower().to_numpy()
        state = frame["conn_state"].astype(str).to_numpy()
        n = len(ts)
        out = np.empty((n, len(FEATURES)), np.float32)
        for i, now in enumerate(ts):
            self._expire(now - self.window)
            key = (src[i], proto[i])
            dest, dport = dst[i], port[i]
            failed = int(proto[i] == "tcp" and state[i] in FAIL_STATES)
            g = self.counts[key]
            g.count += 1
            g.fail += failed
            dest_ctr = self.dst[key]; dest_ctr[dest] += 1
            port_ctr = self.ports[key]; port_ctr[dport] += 1
            pair_ctr = self.pairs[key]; pair_ctr[(dest, dport)] += 1
            count = float(g.count)
            out[i] = (
                float(proto[i] == "tcp"),
                float(proto[i] == "udp"),
                float(proto[i] == "tcp" and state[i] == "S0"),
                float(proto[i] == "tcp" and state[i] == "REJ"),
                float(proto[i] == "tcp" and state[i] == "SF"),
                np.log1p(count), np.log1p(g.fail), g.fail / count,
                np.log1p(len(dest_ctr)), np.log1p(len(port_ctr)),
                np.log1p(len(pair_ctr)),
                len(dest_ctr) / count, len(port_ctr) / count,
                len(pair_ctr) / count,
                float(failed)
            )
            self.queue.append((now, key, dest, dport, failed))
        self.last = float(ts[-1]); self.total += n
        self.peak = max(self.peak, len(self.queue))
        return pd.DataFrame(out, columns=FEATURES)

def scan_eligibility(X):
    """Attack-independent structural floor, fixed before target scoring.

    An isolated failure is not a scan. Require multiple connection failures
    and at least some diversity in destinations or contacted services.
    """
    n = np.expm1(X["bh_ln_events_300"].to_numpy(float))
    f = np.expm1(X["bh_ln_failed_300"].to_numpy(float))
    d = np.expm1(X["bh_ln_distinct_dst_300"].to_numpy(float))
    p = np.expm1(X["bh_ln_distinct_ports_300"].to_numpy(float))
    return (
        (X["bh_is_tcp"].to_numpy() > 0.5) &
        (n >= 6 - 1e-4) & (f >= 3 - 1e-4) &
        ((d >= 3 - 1e-4) | (p >= 4 - 1e-4)) &
        (X["bh_failure_fraction_300"].to_numpy(float) >= .45)
    )

def score_scan(X, bundle):
    if list(X.columns) != list(bundle["features"]):
        raise ValueError("Version 7 scanning model feature order mismatch")
    score = bundle["scan_model"].predict_proba(X, num_threads=1)[:, 1]
    threshold = float(bundle["threshold"])
    is_scan = (score > threshold) & scan_eligibility(X)
    return score, is_scan
