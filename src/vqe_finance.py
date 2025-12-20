"""VQE for portfolio Ising Hamiltonian."""

import numpy as np


class VQEFinance:
    @staticmethod
    def portfolio_to_ising(Q):
        n = Q.shape[0]
        J = np.zeros((n, n))
        h = np.zeros(n)
        for i in range(n):
            h[i] = Q[i,i]/2 + sum(Q[i,j]/4 for j in range(n) if j!=i)
            for j in range(i+1, n):
                J[i,j] = Q[i,j]/4
        offset = sum(Q[i,i] for i in range(n))/4 + sum(Q[i,j] for i in range(n) for j in range(i+1,n))/4
        return J, h, offset

    @staticmethod
    def energy(x, J, h, offset):
        s = 2*np.array(x) - 1
        e = offset + sum(h[i]*s[i] for i in range(len(s)))
        e += sum(J[i,j]*s[i]*s[j] for i in range(len(s)) for j in range(i+1,len(s)))
        return e
