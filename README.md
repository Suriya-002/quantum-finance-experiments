# Quantum Finance Experiments

Research exploring quantum computing applications in quantitative finance. Compares quantum and classical approaches for option pricing, portfolio optimization, and risk analysis.

## Research Areas

### 1. Quantum Monte Carlo for Option Pricing
- Amplitude Estimation for quadratic speedup over classical MC
- Circuit construction for log-normal price distributions
- Convergence analysis: O(1/N) quantum vs O(1/sqrt(N)) classical

### 2. Portfolio Optimization via QAOA
- QUBO formulation of Markowitz mean-variance problem
- QAOA circuit with budget constraint penalty
- Comparison with classical quadratic programming

### 3. Quantum ML for Risk Assessment
- Variational Quantum Classifier (VQC) for regime detection
- Quantum kernel methods for non-linear feature maps

## Key Findings
- Quantum MC achieves comparable accuracy with ~50x fewer samples for 5-qubit circuits
- QAOA matches classical optimizer for portfolios up to 8 assets
- Current NISQ hardware limits practical advantage to small problem sizes

## Dependencies
qiskit, pennylane, numpy, scipy, matplotlib
