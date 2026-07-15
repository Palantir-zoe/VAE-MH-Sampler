import numpy as np
from scipy.stats import multivariate_normal, multivariate_t


def squeeze_and_check(x, size_gt_1=False):
    """Squeeze the input `x` into 1-d `numpy.ndarray`.
        And check whether its number of dimensions == 1. If not, raise a TypeError.
        Optionally, check whether its size > 1. If not, raise a TypeError.
    """
    x = np.squeeze(x)
    if (x.ndim == 0) and (x.size == 1):
        x = np.array([x])
    if x.ndim != 1:
        raise TypeError(f'The number of dimensions should == 1 (not {x.ndim}) after numpy.squeeze(x).')
    if size_gt_1 and not (x.size > 1):
        raise TypeError(f'The size should > 1 (not {x.size}) after numpy.squeeze(x).')
    if x.size == 0:
        raise TypeError('the size should != 0.')
    return x


def Gaussian_2D(theta, threshold=1e-20):
    mean_1 = np.array([10, 0])
    mean_2 = np.array([-10, 0])
    cov = np.eye(2)
    gaussian_1 = multivariate_normal.pdf(theta, mean=mean_1, cov=cov)
    gaussian_2 = multivariate_normal.pdf(theta, mean=mean_2, cov=cov)
    likelihood = 0.5 * gaussian_1 + 0.5 * gaussian_2

    if threshold:
        return np.maximum(likelihood, threshold)
    return likelihood


def T_Student_2D(theta, threshold=1e-20):
    mean_1 = np.array([10, 0])
    mean_2 = np.array([-10, 0])
    cov = np.eye(2)
    t_dist_1 = multivariate_t.pdf(theta, mean_1, cov, df=5)
    t_dist_2 = multivariate_t.pdf(theta, mean_2, cov, df=5)
    density = 0.5 * t_dist_1 + 0.5 * t_dist_2

    if threshold:
        return np.maximum(density, 1e-20)
    return density


def Gaussian_10D_for_optimize(theta, threshold=1e-20):
    theta = squeeze_and_check(theta, True)

    w_A = 2/3
    w_B = 1/3
    mu_A = np.array([8, 3] + [0] * 8)
    mu_B = np.array([-2, 3] + [0] * 8)
    cov = np.eye(10)
    pdf_A = multivariate_normal.pdf(theta, mean=mu_A, cov=cov)
    pdf_B = multivariate_normal.pdf(theta, mean=mu_B, cov=cov)
    density = w_A * pdf_A + w_B * pdf_B

    if threshold:
        return np.maximum(density, 1e-20)
    return density


def Gaussian_10D(theta, threshold=1e-20):

    w_A = 2/3
    w_B = 1/3
    mu_A = np.array([8, 3] + [0] * 8)
    mu_B = np.array([-2, 3] + [0] * 8)
    cov = np.eye(10)
    pdf_A = multivariate_normal.pdf(theta, mean=mu_A, cov=cov)
    pdf_B = multivariate_normal.pdf(theta, mean=mu_B, cov=cov)
    density = w_A * pdf_A + w_B * pdf_B

    if threshold:
        return np.maximum(density, 1e-20)
    return density


def Gaussian_20mode_for_optimize(theta, threshold=1e-20):
    theta = squeeze_and_check(theta, True)

    sigma = 0.1
    w_i = 0.05

    means = np.array([
        [2.18, 5.76], [8.67, 9.59], [4.24, 8.48], [8.41, 1.68], [3.93, 8.82],
        [3.25, 3.47], [1.70, 0.50], [4.59, 5.60], [6.91, 5.81], [6.87, 5.40],
        [5.41, 2.65], [2.70, 7.88], [4.98, 3.70], [1.14, 2.39], [8.33, 9.50],
        [4.93, 1.50], [1.83, 0.09], [2.26, 0.31], [5.54, 6.86], [1.69, 8.11]
    ])

    density = 0.0
    for i in range(len(means)):
        diff = theta - means[i]
        density += np.exp(-0.5 * np.sum(diff**2) / sigma**2)
    density = 1 / (np.sqrt(2 * np.pi) * sigma) * w_i * density

    if threshold:
        return np.maximum(density, 1e-20)
    return density


def Gaussian_20mode(theta, need_threshold: bool = False):
    """
    Evaluate a 20-mode Gaussian mixture model probability density function.

    Parameters
    ----------
    theta : np.ndarray, shape (2,) or (N, 2)
        Input points where to evaluate the PDF. Can be single point or multiple points.
    need_threshold : bool, default=True
        If True, applies a minimum threshold (1e-20) to avoid zero values.

    Returns
    -------
    float or np.ndarray
        Probability density value(s) at input point(s).
    """
    sigma = 0.1
    w_i = 0.05

    means = np.array([
        [2.18, 5.76], [8.67, 9.59], [4.24, 8.48], [8.41, 1.68], [3.93, 8.82],
        [3.25, 3.47], [1.70, 0.50], [4.59, 5.60], [6.91, 5.81], [6.87, 5.40],
        [5.41, 2.65], [2.70, 7.88], [4.98, 3.70], [1.14, 2.39], [8.33, 9.50],
        [4.93, 1.50], [1.83, 0.09], [2.26, 0.31], [5.54, 6.86], [1.69, 8.11]
    ])

    theta = np.asarray(theta)
    if theta.ndim == 1:
        theta = theta.reshape(1, -1)
        return_scalar = True
    else:
        return_scalar = False

    density = np.zeros(theta.shape[0])

    for i in range(len(means)):
        diff = theta - means[i]
        density += np.exp(-0.5 * np.sum(diff**2, axis=-1) / sigma**2)

    density = 1 / (np.sqrt(2 * np.pi) * sigma) * w_i * density

    if need_threshold:
        density = np.maximum(density, 1e-20)

    if return_scalar:
        return density[0]
    return density
