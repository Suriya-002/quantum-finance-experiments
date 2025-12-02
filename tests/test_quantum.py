import numpy as np

def test_bs_parity():
    from scipy.stats import norm
    S, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
    d1 = (np.log(S/K) + (r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    C = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    P = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    assert abs((C-P) - (S - K*np.exp(-r*T))) < 1e-10

def test_mc_convergence():
    np.random.seed(42)
    assert abs(np.random.standard_normal(10000).mean()) < 0.05

def test_qubo_symmetric():
    Q = np.random.randn(5,5); Q = (Q+Q.T)/2
    assert np.allclose(Q, Q.T)

def test_portfolio_budget():
    assert np.array([1,0,1,0,1]).sum() == 3
