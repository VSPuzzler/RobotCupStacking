"""Synthetic perception noise on the cup-pose reading shown to the decision maker.

Ground truth is always preserved for evaluation. The noise model is an assumption of this
project (not measured from a real sensor): isotropic Gaussian error on the cup position whose
std grows with hand-to-cup distance d,   sigma(d) = sigma0 + k * d,
mimicking a wrist-mounted sensor that is more accurate up close. Averaging n independent
readings divides sigma by sqrt(n). The hand pose (proprioception) is exact.
"""
import numpy as np


class PerceptionNoise:
    def __init__(self, sigma0=0.001, k=0.03, seed=0):
        self.sigma0, self.k = sigma0, k
        self.rng = np.random.default_rng(seed)

    def sigma(self, d: float) -> float:
        return self.sigma0 + self.k * float(d)

    def read(self, cup_true, hand, n_avg: int = 1):
        cup_true = np.asarray(cup_true, dtype=float)
        s = self.sigma(np.linalg.norm(cup_true - np.asarray(hand))) / np.sqrt(n_avg)
        return cup_true + self.rng.normal(0.0, s, 3)
