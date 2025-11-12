"""
Quantum Monte Carlo option pricing with Amplitude Estimation.
Classical MC: error ~ O(1/sqrt(N)), Quantum MC: error ~ O(1/N)
"""

import numpy as np
from scipy.stats import norm
from typing import Dict, Tuple


class QuantumOptionPricer:
    def __init__(self, n_qubits=5, spot=100.0, strike=100.0,
                 rate=0.05, sigma=0.2, T=1.0):
        self.n_qubits = n_qubits
        self.S0, self.K = spot, strike
        self.r, self.sigma, self.T = rate, sigma, T

    def black_scholes_price(self, option_type='call'):
        d1 = (np.log(self.S0/self.K) + (self.r + 0.5*self.sigma**2)*self.T) / (self.sigma*np.sqrt(self.T))
        d2 = d1 - self.sigma*np.sqrt(self.T)
        if option_type == 'call':
            return self.S0*norm.cdf(d1) - self.K*np.exp(-self.r*self.T)*norm.cdf(d2)
        return self.K*np.exp(-self.r*self.T)*norm.cdf(-d2) - self.S0*norm.cdf(-d1)

    def classical_mc_price(self, n_paths=100000, option_type='call'):
        mu = (self.r - 0.5*self.sigma**2)*self.T + np.log(self.S0)
        sigma_T = self.sigma*np.sqrt(self.T)
        ST = np.exp(mu + sigma_T*np.random.standard_normal(n_paths))
        payoffs = np.maximum(ST - self.K, 0) if option_type == 'call' else np.maximum(self.K - ST, 0)
        discount = np.exp(-self.r*self.T)
        return discount*payoffs.mean(), discount*payoffs.std()/np.sqrt(n_paths)

    def convergence_analysis(self, n_samples_list=None):
        if n_samples_list is None:
            n_samples_list = [100, 500, 1000, 5000, 10000, 50000, 100000]
        bs = self.black_scholes_price()
        results = []
        for n in n_samples_list:
            price, se = self.classical_mc_price(n)
            results.append({'n_samples': n, 'mc_price': price, 'se': se,
                            'error': abs(price - bs), 'bs_price': bs})
        return results

    def quantum_circuit_description(self):
        mu = (self.r - 0.5*self.sigma**2)*self.T + np.log(self.S0)
        sigma_T = self.sigma*np.sqrt(self.T)
        n_grid = 2**self.n_qubits
        prices = np.exp(np.linspace(mu - 4*sigma_T, mu + 4*sigma_T, n_grid))
        return {
            'n_qubits': self.n_qubits, 'total_qubits': 2*self.n_qubits + 1,
            'price_range': (float(prices[0]), float(prices[-1])),
            'bs_benchmark': self.black_scholes_price(),
            'steps': [
                '1. Encode log-normal distribution via controlled Ry',
                '2. Comparator marks S_T > K on ancilla',
                '3. Payoff rotation encodes (S_T-K)+ in amplitude',
                '4. QPE on Grover operator',
                '5. Inverse QFT and measurement',
                '6. Post-process: a=sin^2(theta) gives E[payoff]'
            ]
        }
