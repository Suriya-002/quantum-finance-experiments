"""Visualization for quantum finance experiments."""

import numpy as np
import matplotlib.pyplot as plt


def plot_convergence(classical_err, quantum_err, n_samples):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(n_samples, classical_err, 'bo-', label='Classical MC')
    ax.loglog(n_samples, quantum_err, 'rs-', label='Quantum MC (est)')
    ax.set_xlabel('Samples'); ax.set_ylabel('Error')
    ax.set_title('MC Convergence Comparison'); ax.legend()
    return fig

def plot_frontier(returns, risks, sel=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(risks, returns, alpha=0.3, s=10)
    if sel is not None:
        ax.scatter(risks[sel], returns[sel], c='red', s=100, zorder=5)
    ax.set_xlabel('Risk'); ax.set_ylabel('Return')
    ax.set_title('Efficient Frontier'); return fig
