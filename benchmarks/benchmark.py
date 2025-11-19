"""Quantum vs classical benchmarking."""

import numpy as np
import time
from typing import Dict


class QuantumBenchmark:
    @staticmethod
    def mc_convergence_comparison(pricer, n_trials=20):
        sizes = [100, 500, 1000, 5000, 10000, 50000, 100000]
        bs = pricer.black_scholes_price()
        results = []
        for n in sizes:
            errors = [abs(pricer.classical_mc_price(n)[0] - bs) for _ in range(n_trials)]
            results.append({
                'n': n, 'mean_error': np.mean(errors),
                'quantum_est': np.mean(errors) * np.sqrt(n) / n
            })
        return results

    @staticmethod
    def portfolio_scaling(n_range, n_trials=3):
        results = []
        for n in n_range:
            mu = np.random.randn(n) * 0.1
            sig = np.random.randn(n, n)
            sig = sig @ sig.T / n + np.eye(n) * 0.01
            from .qaoa_portfolio import QAOAPortfolioOptimizer
            times = []
            for _ in range(n_trials):
                opt = QAOAPortfolioOptimizer(mu, sig)
                t0 = time.time()
                opt.classical_bruteforce()
                times.append(time.time() - t0)
            results.append({'n': n, 'time_s': np.mean(times)})
        return results
