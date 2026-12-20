"""
Adapter that plugs the new protocol (authenticated key exchange + pairwise masking) into the existing
federated loop in fl.run_federated, using the same encrypt / server_sum / decrypt interface as the
homomorphic aggregator. The server adds masked vectors; only the sum is decoded.

Requires torch (run on the Mac, where the federated code lives).
"""
import numpy as np
import torch
from key_exchange import Hospital, run_round
from secure_agg import encode, decode, masked_update, aggregate, SCALE


class SecureAggregator:
    """Drop-in replacement for he_bgv.Aggregator inside fl.run_federated(mode='he')."""
    Q_SCALE = SCALE  # used by fl.run_federated for the rounding-bound check

    def __init__(self, n_hospitals, n_params):
        self.K = n_hospitals
        self.hospitals = [Hospital(i) for i in range(n_hospitals)]
        self.round_no = 0
        self.seeds = None
        self.count = 0
        self.dim = n_params

    def check_range(self, n_hospitals):
        return None  # fixed-point range is handled by the int64 wrap-around sum

    def encrypt(self, w):
        """Called once per hospital, in order, at each round. Returns that hospital's masked vector."""
        if self.count == 0:
            self.round_no += 1
            self.seeds = run_round(self.hospitals, self.round_no)
        i = self.count
        self.count = (self.count + 1) % self.K
        x = encode(w.numpy().astype(np.float64))
        return masked_update(i, x, self.seeds, self.K)

    def server_sum(self, masked_list):
        return aggregate(masked_list)

    def decrypt(self, total, n):
        return torch.tensor(decode(total)[:n], dtype=torch.float32)
