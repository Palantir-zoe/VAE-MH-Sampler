import numpy as np
from src.utils import lprint
import time


class PureMH:
    def __init__(self, target, nsamples, dim, stepsize_pureMH, seed):
        self.target = target
        self.nsamples = nsamples
        self.dim = dim
        self.stepsize_pureMH= stepsize_pureMH
        self.rng = np.random.default_rng(seed)
        self.diagnostics = []

    def run(self):
        start_time = time.time()
        theta = np.zeros(self.dim)
        theta_prime = np.zeros(self.dim)
        naccepted = 0
        samples = []

        for i in range(self.nsamples):
            lprint('Pure MH samples = ' + str(i))
            theta_prime = theta + self.rng.normal(0, self.stepsize_pureMH, size=self.dim)
            p_theta = max(self.target(theta), 1e-300)
            p_theta_prime = max(self.target(theta_prime), 1e-300)
            a = min(1, p_theta_prime / p_theta)
            u = self.rng.uniform()
            if u < a:
                naccepted += 1
                theta = theta_prime
            samples.append(theta)
        end_time = time.time()
        total_time = end_time - start_time
        acceptance = naccepted / self.nsamples
        self.diagnostics.append(
            {
                "iteration": 1,
                "acceptance": acceptance,
                "mh_acceptance": acceptance,
                "mh_attempts": self.nsamples,
                "iteration_time": total_time,
                "total_time": total_time,
            }
        )
        print(f'Total time: {total_time}')
        print(' Pure MH Acceptance efficiency = ', acceptance)
        return samples




