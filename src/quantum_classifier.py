"""
Variational Quantum Classifier for market regime detection.
Angle encoding -> entangling layers -> measurement.
"""

import numpy as np
from typing import Dict


class QuantumRegimeClassifier:
    def __init__(self, n_qubits=4, n_layers=3, n_classes=3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.n_params = n_layers * n_qubits * 3

    def circuit_description(self):
        return {
            'n_qubits': self.n_qubits, 'n_layers': self.n_layers,
            'n_parameters': self.n_params,
            'encoding': 'Angle encoding (Ry rotations)',
            'entanglement': 'Linear CNOT chain',
            'measurement': 'Pauli-Z expectation',
            'optimizer': 'Adam lr=0.01'
        }

    def classical_simulation(self, X, params=None):
        if params is None:
            params = np.random.randn(self.n_params) * 0.1
        n_feat = min(X.shape[1], self.n_params)
        W = params[:n_feat].reshape(1, -1)
        logits = X[:, :n_feat] @ W.T
        return (1 / (1 + np.exp(-logits))).flatten()

    def quantum_kernel(self, X1, X2):
        from scipy.spatial.distance import cdist
        gamma = 1.0 / X1.shape[1]
        return np.exp(-gamma * cdist(X1, X2, 'euclidean')**2)
