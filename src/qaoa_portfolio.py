"""
QAOA Portfolio Optimization.
Maps Markowitz mean-variance to QUBO:
min x^T Sigma x - lambda * mu^T x  s.t. sum(x)=budget
"""

import numpy as np
from typing import Dict, Optional


class QAOAPortfolioOptimizer:
    def __init__(self, expected_returns, cov_matrix, risk_aversion=0.5, budget=None):
        self.mu = expected_returns
        self.sigma = cov_matrix
        self.risk_aversion = risk_aversion
        self.n_assets = len(expected_returns)
        self.budget = budget or self.n_assets // 2

    def build_qubo(self, penalty=10.0):
        n = self.n_assets
        Q = self.sigma.copy()
        Q -= self.risk_aversion * np.diag(self.mu)
        Q += penalty * np.ones((n, n))
        Q -= penalty * 2 * self.budget * np.eye(n)
        return Q

    def classical_bruteforce(self):
        Q = self.build_qubo()
        best_cost, best_x = np.inf, None
        for i in range(2**self.n_assets):
            x = np.array([int(b) for b in format(i, f'0{self.n_assets}b')])
            if x.sum() != self.budget:
                continue
            cost = x @ Q @ x
            if cost < best_cost:
                best_cost, best_x = cost, x.copy()
        if best_x is None:
            return {'error': 'No feasible solution'}
        ret = best_x @ self.mu
        risk = np.sqrt(best_x @ self.sigma @ best_x)
        return {
            'portfolio': best_x.tolist(),
            'selected': np.where(best_x == 1)[0].tolist(),
            'return': float(ret), 'risk': float(risk),
            'sharpe': float(ret/risk) if risk > 0 else 0
        }

    def random_benchmark(self, n_random=10000):
        rets, risks = [], []
        for _ in range(n_random):
            idx = np.random.choice(self.n_assets, self.budget, replace=False)
            x = np.zeros(self.n_assets); x[idx] = 1
            rets.append(x @ self.mu)
            risks.append(np.sqrt(x @ self.sigma @ x))
        sharpes = np.array(rets) / np.array(risks)
        return {'best_sharpe': float(sharpes.max()), 'median_sharpe': float(np.median(sharpes))}

    def qaoa_circuit_description(self, p=2):
        return {
            'n_qubits': self.n_assets, 'depth': p, 'params': 2*p,
            'steps': [
                f'1. Init {self.n_assets} qubits in |+>',
                '2. Cost unitary exp(-i*gamma*C)',
                '3. Mixer unitary exp(-i*beta*B)',
                f'4. Repeat for p={p} layers',
                '5. Measure, optimize gamma/beta via COBYLA'
            ]
        }
