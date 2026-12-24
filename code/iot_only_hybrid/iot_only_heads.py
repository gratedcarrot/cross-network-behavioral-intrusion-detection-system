"""Inactive credential head for a strictly IoT-23-only source ablation.

The V8 taxonomy assigns *no* credential-positive examples to IoT-23.
Rather than train an invented label or leak CIC examples, retain the
same evaluator interface with an always-negative credential score.
"""
import numpy as np

class AlwaysBenignCredential:
    classes_ = np.array([0, 1])
    def predict_proba(self, features, **kwargs):
        n = len(features)
        result = np.zeros((n, 2), dtype=np.float64)
        result[:, 0] = 1.0
        return result
