import numpy as np

from src.targets import Gaussian_2D, Gaussian_10D, Gaussian_20mode_for_optimize, T_Student_2D
from src.utils import negate_function, run_mmcde_and_save

# define problem arguments
problem_Gaussian20mode = {
    "fitness_function": negate_function(Gaussian_20mode_for_optimize, threshold=0),
    "ndim_problem": 2,
    "lower_boundary": 0.0 * np.ones((2,)),
    "upper_boundary": 10.0 * np.ones((2,)),
}

problem_Gaussian2D = {
    "fitness_function": negate_function(Gaussian_2D, threshold=0),
    "ndim_problem": 2,
    "lower_boundary": -20.0 * np.ones((2,)),
    "upper_boundary": 20.0 * np.ones((2,)),
}

problem_Gaussian10D = {
    "fitness_function": negate_function(Gaussian_10D, threshold=0),
    "ndim_problem": 10,
    "lower_boundary": np.array([-10, -10] + [-10] * 8),
    "upper_boundary": np.array([10, 10] + [10] * 8),
}

problem_T2D = {
    "fitness_function": negate_function(T_Student_2D, threshold=0),
    "ndim_problem": 2,
    "lower_boundary": -20.0 * np.ones((2,)),
    "upper_boundary": 20.0 * np.ones((2,)),
}

# define algorithm arguments
options_gaussian20mode = {"max_function_evaluations": 200000, "n_clusters": 20, "n_individuals": 100, "seed_rng": 1}
options_gaussian2D = {"max_function_evaluations": 20000, "n_clusters": 2, "n_individuals": 100, "seed_rng": 0}
options_gaussian10D = {"max_function_evaluations": 40000, "n_clusters": 2, "n_individuals": 100, "seed_rng": 0}
options_T2D = {"max_function_evaluations": 20000, "n_clusters": 2, "n_individuals": 100, "seed_rng": 0}

# run
run_mmcde_and_save(problem_Gaussian20mode, options_gaussian20mode, "Results/mode_results")
run_mmcde_and_save(problem_Gaussian2D, options_gaussian2D, "Results/mode_results")
run_mmcde_and_save(problem_Gaussian10D, options_gaussian10D, "Results/mode_results")
run_mmcde_and_save(problem_T2D, options_T2D, "Results/mode_results")
