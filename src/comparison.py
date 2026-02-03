"""Comparison summary generator for classical vs quantum."""

import numpy as np

def generate_report(classical, quantum):
    return {
        'pricing': {
            'classical_error': classical.get('mc_error'),
            'quantum_error': quantum.get('qmc_error'),
            'speedup': 'Quadratic (theoretical)'
        },
        'optimization': {
            'advantage_threshold': 'n > 30 assets',
            'current_limit': '~50 noisy qubits'
        },
        'limitations': [
            'NISQ noise limits precision',
            'Error rates too high for finance',
            'Classical heuristics remain competitive'
        ]
    }
