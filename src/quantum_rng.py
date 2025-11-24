"""Quantum RNG and uniformity testing."""

import numpy as np
from scipy.stats import chisquare


class QuantumRNG:
    @staticmethod
    def simulate(n_samples, n_qubits=8):
        bits = np.random.randint(0, 2, n_samples * n_qubits)
        samples = []
        for i in range(n_samples):
            chunk = bits[i*n_qubits:(i+1)*n_qubits]
            samples.append(sum(b * 2**j for j, b in enumerate(chunk)) / (2**n_qubits))
        return np.array(samples)

    @staticmethod
    def uniformity_test(samples, n_bins=100):
        hist, _ = np.histogram(samples, bins=n_bins, range=(0, 1))
        stat, p = chisquare(hist, [len(samples)/n_bins]*n_bins)
        return {'chi2': stat, 'p_value': p, 'uniform': p > 0.05}
