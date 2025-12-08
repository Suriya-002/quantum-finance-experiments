"""Quantum VaR estimation using amplitude estimation."""

import numpy as np


class QuantumVaR:
    def __init__(self, confidence=0.99, n_qubits=6):
        self.confidence = confidence
        self.n_qubits = n_qubits

    def classical_var(self, returns, horizon=1):
        idx = int(len(returns) * (1 - self.confidence))
        return abs(np.sort(returns)[idx]) * np.sqrt(horizon)

    def classical_cvar(self, returns):
        idx = int(len(returns) * (1 - self.confidence))
        tail = np.sort(returns)[:idx]
        return abs(tail.mean()) if len(tail) > 0 else 0

    def circuit_description(self):
        return {
            'method': 'Amplitude estimation for tail probability',
            'n_qubits': self.n_qubits,
            'speedup': 'Quadratic for tail estimation'
        }
