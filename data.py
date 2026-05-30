"""
data.py  —  Synthetic data generation for isotropic Gaussian mixture models.

Public API
──────────
``sample_gmm``              Draw n points from a given GMM.
``density_gmm``             Evaluate the true density at given points.
``make_gmm_params_random``  Random GMM parameters with controlled separation.
``make_gmm_params_grid``    Centres on a regular grid (d = 1 or 2 only).
``make_experiment_setup``   Named experiment configurations used in the paper.
``make_true_fns``           Closures (sample_fn, predict_fn) for a fixed GMM.
"""

from __future__ import annotations

import numpy as np


# ─── Density and sampling ─────────────────────────────────────────────────────

def density_gmm(
    X: np.ndarray,
    mu: np.ndarray,
    m: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the isotropic GMM density at each row of X.

    f(x) = Σ_k µ_k · (2π)^(-d/2) · σ_k^(-d) · exp(-||x - m_k||² / 2σ_k²)

    Parameters
    ----------
    X     : (n, d)  query points
    mu    : (K,)    mixture weights
    m     : (K, d)  component centres
    sigma : (K,)    component standard deviations (isotropic)

    Returns
    -------
    density : (n,)
    """
    if X.ndim == 1:
        X = X[None, :]

    n, d    = X.shape
    density = np.zeros(n)

    for k in range(len(mu)):
        norm_const = (2.0 * np.pi) ** (-d / 2.0) * sigma[k] ** (-d)
        diff       = X - m[k][None, :]                       # (n, d)
        exponent   = -0.5 * np.sum(diff ** 2, axis=1) / sigma[k] ** 2
        density   += mu[k] * norm_const * np.exp(exponent)

    return density


def sample_gmm(
    n: int,
    mu: np.ndarray,
    m: np.ndarray,
    sigma: np.ndarray,
    seed=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw n samples from an isotropic GMM.

    Algorithm
    ---------
    1. Sample component index  k ~ Categorical(µ)
    2. Sample  X | k ~ N(m_k, σ_k² I_d)

    Parameters
    ----------
    n     : number of samples
    mu    : (K,)   mixture weights
    m     : (K, d) component centres
    sigma : (K,)   component standard deviations
    seed  : reproducibility

    Returns
    -------
    X      : (n, d)   sampled points
    labels : (n,)     component indices (for diagnostics)
    """
    rng    = np.random.default_rng(seed)
    K, d   = m.shape
    labels = rng.choice(K, size=n, p=mu)
    X      = np.zeros((n, d))

    for k in range(K):
        mask = (labels == k)
        nk   = mask.sum()
        if nk > 0:
            X[mask] = rng.normal(loc=m[k], scale=sigma[k], size=(nk, d))

    return X, labels


# ─── Parameter generators ─────────────────────────────────────────────────────

def make_gmm_params_random(
    K: int,
    d: int,
    separation: float = 3.0,
    sigma_range: tuple[float, float] = (0.3, 1.0),
    seed=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate random GMM parameters with a desired inter-component separation.

    Parameters
    ----------
    K           : number of components
    d           : dimensionality
    separation  : minimum distance between any two centres (in feature units)
    sigma_range : (min_σ, max_σ) for the component standard deviations
    seed        : reproducibility

    Returns
    -------
    mu    : (K,)   uniform weights 1/K
    m     : (K, d) component centres
    sigma : (K,)   standard deviations drawn uniformly from sigma_range
    """
    rng = np.random.default_rng(seed)
    mu  = np.ones(K) / K
    m   = np.zeros((K, d))
    m[0] = rng.normal(0.0, 1.0, d)

    for k in range(1, K):
        for _ in range(1000):
            candidate = rng.normal(0.0, separation * np.sqrt(d), d)
            if np.linalg.norm(m[:k] - candidate[None, :], axis=1).min() >= separation:
                m[k] = candidate
                break
        else:
            m[k] = rng.normal(0.0, separation * k, d)

    sigma = rng.uniform(sigma_range[0], sigma_range[1], K)
    return mu, m, sigma


def make_gmm_params_grid(
    K: int,
    d: int,
    grid_spacing: float = 3.0,
    sigma: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Place K component centres on a regular grid (d = 1 or 2 only).

    Parameters
    ----------
    K            : number of components
    d            : dimensionality (1 or 2)
    grid_spacing : distance between adjacent centres
    sigma        : shared standard deviation for all components

    Returns
    -------
    mu    : (K,)   uniform weights
    m     : (K, d) grid centres
    sigma : (K,)   constant sigma_arr
    """
    mu = np.ones(K) / K

    if d == 1:
        m = np.linspace(0.0, grid_spacing * (K - 1), K)[:, None]
    elif d == 2:
        n_side = int(np.ceil(np.sqrt(K)))
        xx, yy = np.meshgrid(
            np.arange(n_side) * grid_spacing,
            np.arange(n_side) * grid_spacing,
        )
        m = np.stack([xx.ravel(), yy.ravel()], axis=1)[:K]
    else:
        raise NotImplementedError("Grid layout is only implemented for d = 1 and d = 2.")

    return mu, m, np.full(K, sigma)


# ─── Named experiment configurations ─────────────────────────────────────────

def make_experiment_setup(
    experiment_name: str,
    seed=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Return GMM parameters for a named experiment configuration.

    Available names
    ───────────────
    '2d_3comp'           3 components in R², moderate separation
    '2d_3comp_separated' 3 components in R², well separated
    '2d_5comp'           5 components in R²
    '2d_5comp_separated' 5 components in R², well separated
    '2d_10comp'          10 components in R²
    'R2_2comp'           2 components in R²
    'R100_2comp'         2 components in R^100
    'R10_10comp_sep'     10 well-separated components in R^10
    'R64_10comp_overlap' 10 overlapping components in R^64

    Returns
    -------
    mu, m, sigma : GMM parameters
    meta         : dict with 'name', 'K_true', 'd', 'separation'
    """
    _CONFIGS: dict[str, dict] = {
        '2d_3comp':           dict(K=3,  d=2,   separation=2.5, sigma_range=(0.4, 0.8)),
        '2d_3comp_separated': dict(K=3,  d=2,   separation=5.0, sigma_range=(0.3, 0.6)),
        '2d_5comp':           dict(K=5,  d=2,   separation=2.5, sigma_range=(0.3, 0.7)),
        '2d_5comp_separated': dict(K=5,  d=2,   separation=5.0, sigma_range=(0.3, 0.6)),
        '2d_10comp':          dict(K=10, d=2,   separation=2.0, sigma_range=(0.3, 0.6)),
        'R2_2comp':           dict(K=2,  d=2,   separation=3.0, sigma_range=(0.5, 0.5)),
        'R100_2comp':         dict(K=2,  d=100, separation=3.0, sigma_range=(0.5, 0.5)),
        'R10_10comp_sep':     dict(K=10, d=10,  separation=5.0, sigma_range=(0.3, 0.5)),
        'R64_10comp_overlap': dict(K=10, d=64,  separation=1.5, sigma_range=(1.5, 2.5)),
    }

    if experiment_name not in _CONFIGS:
        raise ValueError(
            f"Unknown experiment: '{experiment_name}'.  "
            f"Available: {list(_CONFIGS.keys())}"
        )

    cfg = _CONFIGS[experiment_name]
    mu, m, sigma = make_gmm_params_random(
        K=cfg['K'], d=cfg['d'],
        separation=cfg['separation'],
        sigma_range=cfg['sigma_range'],
        seed=seed,
    )
    meta = {
        'name':       experiment_name,
        'K_true':     cfg['K'],
        'd':          cfg['d'],
        'separation': cfg['separation'],
    }
    return mu, m, sigma, meta


# ─── Closures for the true distribution ──────────────────────────────────────

def make_true_fns(
    mu: np.ndarray,
    m: np.ndarray,
    sigma: np.ndarray,
    seed_offset: int = 0,
):
    """
    Create (sample_fn, predict_fn) closures for the true GMM.

    Each call to ``sample_fn(n)`` uses a different seed (auto-incremented)
    so that repeated calls produce independent samples.

    Parameters
    ----------
    mu, m, sigma : true GMM parameters
    seed_offset  : starting seed counter

    Returns
    -------
    true_sample_fn  : n → X of shape (n, d)
    true_predict_fn : X → p(X) of shape (n,)
    """
    _counter = [seed_offset]

    def true_sample_fn(n):
        _counter[0] += 1
        X, _ = sample_gmm(n, mu, m, sigma, seed=_counter[0])
        return X

    def true_predict_fn(X):
        return density_gmm(X, mu, m, sigma)

    return true_sample_fn, true_predict_fn
