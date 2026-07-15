import numpy as np  # engine for numerical computing
from sklearn.cluster import KMeans

# abstract class of all Differential Evolution (DE) classes
from src.optimization.de import DE


def cluster_and_find_min_values(features, values, n_clusters=15):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(features)

    min_indices, min_samples, min_values = [], [], []
    for i in range(n_clusters):
        idxs = np.where(labels == i)[0]
        if len(idxs) == 0:
            min_indices.append(None)
            min_samples.append(None)
            min_values.append(None)
        else:
            min_i = idxs[np.argmin(values[idxs])]
            min_indices.append(min_i)
            min_samples.append(features[min_i])
            min_values.append(values[min_i])

    return labels, min_indices, min_samples, min_values


def run_and_print_mmcde(problem, options, name=""):
    """
    Run MMCDE optimizer on a given problem and print results.

    Parameters
    ----------
    problem : dict
        Dictionary containing problem definition with keys:
        'fitness_function', 'ndim_problem', 'lower_boundary', 'upper_boundary'.
    options : dict
        Optimizer options, e.g., 'max_function_evaluations', 'n_clusters', 'seed_rng'.
    name : str, optional
        Optional name for the problem to include in output (e.g., "Gaussian_20mode").
    """
    mmcde = MMCDE(problem, options)
    results = mmcde.optimize()

    print(f"{'[' + name + ']' if name else ''} MMCDE: {results['n_function_evaluations']}, {results['best_so_far_y']}")

    clusters = results.get("clusters", [])
    values = results.get("values", [])

    print("Clusters:")
    for cluster in clusters:
        print(cluster)
    print("Values:")
    for value in values:
        print(value)
    print("-" * 50)  # separator for readability


class MMCDE(DE):
    """Multi-Modal optimization using Crowding-based Differential Evolution (MMCDE).

    Parameters
    ----------
    problem : `dict`
              problem arguments with the following common settings (`keys`):
                * 'fitness_function' - objective/cost function to be **minimized** (`func`),
                * 'ndim_problem'     - number of dimensionality (`int`),
                * 'upper_boundary'   - upper boundary of search range (`array_like`),
                * 'lower_boundary'   - lower boundary of search range (`array_like`).
    options : `dict`
              optimizer options with the following common settings (`keys`):
                * 'max_function_evaluations' - maximum of function evaluations (`int`,
                  default: `np.inf`),
                * 'max_runtime'              - maximal runtime to be allowed (`float`,
                  default: `np.inf`),
                * 'seed_rng'                 - seed for random number generation needed
                  to be *explicitly* set (`int`);
              and with the following particular settings (`keys`):
                * 'n_individuals' - number of offspring, aka offspring population size
                  (`int`, default: `100`),
                * 'f'             - mutation factor (`float`, default: `0.5`),
                * 'cr'            - crossover probability (`float`, default: `0.9`).

    Attributes
    ----------
    cr            : `float`
                    crossover probability.
    f             : `float`
                    mutation factor.
    n_individuals : `int`
                    number of offspring, aka offspring population size.
    n_clusters    : `int`
                    number of modals

    References
    ----------
    Thomsen, R. (2004).
    Multimodal optimization using crowding-based differential evolution.
    Proceedings of the 2004 Congress on Evolutionary Computation (IEEE Cat. No.04th8753), 2, 1382-1389 Vol.2.
    https://doi.org/10.1109/CEC.2004.1331058
    """

    def __init__(self, problem, options):
        DE.__init__(self, problem, options)
        self.f = options.get('f', 0.5)  # mutation factor
        self.cr = options.get('cr', 0.9)  # crossover probability

        self.n_clusters = options.get('n_clusters', 15)

    def initialize(self, args=None):
        x = self.rng_initialization.uniform(self.initial_lower_boundary, self.initial_upper_boundary,
                                            size=(self.n_individuals, self.ndim_problem))  # population
        y = np.empty((self.n_individuals,))  # fitness
        for i in range(self.n_individuals):
            if self._check_terminations():
                break
            y[i] = self._evaluate_fitness(x[i], args)
        v = np.empty((self.n_individuals, self.ndim_problem))  # for mutation
        return x, y, v

    def mutate(self, i, x=None, v=None):
        # for i in range(self.n_individuals):
        r = self.rng_optimization.permutation(self.n_individuals)[:4]
        r = r[r != i][:3]  # a simple yet effective trick
        v[i] = x[r[0]] + self.f*(x[r[1]] - x[r[2]])
        return v

    def crossover(self, i, v=None, x=None):
        """Binomial crossover (uniform discrete crossover)."""
        # for i in range(self.n_individuals):
        j_r = self.rng_optimization.integers(self.ndim_problem)
        # to avoid loop (a simple yet effective trick)
        tmp = v[i, j_r]
        co = self.rng_optimization.random(self.ndim_problem) > self.cr
        v[i, co] = x[i, co]
        v[i, j_r] = tmp
        return v

    def select(self, i, v=None, x=None, y=None, args=None):
        # for i in range(self.n_individuals):
        if self._check_terminations():
            return x, y
        yy = self._evaluate_fitness(v[i], args)

        closest_idx = self._nearest(v[i], x)
        if yy < y[closest_idx]:
            x[closest_idx], y[closest_idx] = v[i], yy
        return x, y

    def iterate(self, x=None, y=None, v=None, args=None):
        for i in range(self.n_individuals):
            v = self.mutate(i, x, v)
            v = self.crossover(i, v, x)
            x, y = self.select(i, v, x, y, args)
        self._n_generations += 1
        return x, y

    @staticmethod
    def _nearest(v_i, x):
        """Find the element in x that is nearest to v_i."""
        distances = np.linalg.norm(x - v_i, axis=1)
        return np.argmin(distances)

    def optimize(self, fitness_function=None, args=None):
        fitness = DE.optimize(self, fitness_function)
        x, y, v = self.initialize(args)
        while not self._check_terminations():
            self._print_verbose_info(fitness, y)
            x, y = self.iterate(x, y, v, args)
        return self._collect_(fitness, x, y)

    def _collect_(self, fitness=None, x=None, y=None):
        results = DE._collect(self, fitness, y)

        results['x'] = x
        results['y'] = y

        # Cluster
        _, _, min_samples, min_values = cluster_and_find_min_values(results["x"], results["y"], self.n_clusters)
        min_samples, min_values = np.array(min_samples), np.array(min_values)
        idxs = np.argsort(min_samples[:, 0])
        min_samples, min_values = min_samples[idxs], min_values[idxs]
        results['clusters'] = min_samples
        results['values'] = min_values
        return results
