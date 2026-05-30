"""
exp_aniso.py  —  Anisotropic kernel benchmark on low-rank GMM data.

Paper reference: Table 1 in conf_CU (TestLL в сценариях с низкоранговой структурой).

Motivation
──────────
When the data variation is concentrated in an r-dimensional subspace of R^d
(r ≪ d), the isotropic kernel distributes discriminating power equally across
all d directions — most of which carry only noise.  The anisotropic kernel
ψ^an_j (Лемма 1) focuses on the signal subspace P and down-weights the
orthogonal complement Q = I − P by ρ ≪ 1, recovering quality that the
isotropic kernel loses as d grows.

Three estimators are compared
──────────────────────────────
1. Isotropic       standard kernel with P = I
2. Anisotropic (P*)   true signal projector  (oracle baseline, upper bound)
3. Anisotropic (PCA)  projector estimated via PCA on training data

Control experiment:  r = d  (no low-rank structure) → all three should match.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.decomposition import PCA

from kernels import generate_projection_matrix, make_test_points_multiscale
from metrics import jensen_shannon_divergence
from model import GMMIsotropic


# ─── Low-rank GMM data generator ─────────────────────────────────────────────

def generate_low_rank_gmm(
    n: int,
    K: int,
    d: int,
    r: int,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Sample from a GMM whose components vary only in an r-dimensional subspace.

    Construction
    ────────────
    A random orthogonal projector P of rank r is drawn.  Component centres are
    placed *inside* the subspace (means = raw_means @ P).  Noise along P is
    σ_signal; noise orthogonal to P is σ_noise ≪ σ_signal, making the
    r-dimensional structure clearly identifiable.

    Parameters
    ----------
    n    : total samples
    K    : number of GMM components
    d    : ambient dimension
    r    : signal subspace rank  (r ≤ d)
    seed : reproducibility

    Returns
    -------
    X           : (n, d) data matrix
    true_params : dict with keys 'means', 'weights', 'P', 'd', 'r',
                  'sigma_signal', 'sigma_noise'
    """
    rng = np.random.default_rng(seed)

    P          = generate_projection_matrix(d, r, seed=seed)
    Q          = np.eye(d) - P
    weights    = rng.dirichlet(np.ones(K))
    means      = rng.normal(0.0, 3.0, size=(K, d)) @ P   # centres in subspace
    sigma_s    = 0.5    # signal std (in subspace P)
    sigma_n    = 0.05   # noise  std (in subspace Q)

    components = rng.choice(K, size=n, p=weights)
    X          = np.zeros((n, d))

    for k in range(K):
        mask = (components == k)
        nk   = mask.sum()
        if nk > 0:
            noise_p = P @ rng.normal(0.0, sigma_s, size=(nk, d)).T  # (d, nk)
            noise_q = Q @ rng.normal(0.0, sigma_n, size=(nk, d)).T
            X[mask] = means[k] + (noise_p + noise_q).T

    true_params = {
        'means': means, 'weights': weights, 'P': P, 'd': d, 'r': r,
        'sigma_signal': sigma_s, 'sigma_noise': sigma_n,
    }
    return X, true_params


# ─── True density / sampler for low-rank GMM ─────────────────────────────────

def make_true_low_rank_fns(true_params: dict):
    """
    Build (predict_fn, sample_fn) for the true low-rank GMM.

    The covariance is  Σ = σ_s² P + σ_n² Q  (diagonal in the P/Q basis).
    The density is computed exactly using the Woodbury structure.

    Returns
    -------
    true_predict_fn : X → p(X)   shape (n,)
    true_sample_fn  : n → X      shape (n, d)
    """
    d, r          = true_params['d'], true_params['r']
    P, Q          = true_params['P'], np.eye(d) - true_params['P']
    s_s, s_n      = true_params['sigma_signal'], true_params['sigma_noise']
    means, weights = true_params['means'], true_params['weights']
    K             = len(weights)

    # Precision: Σ^{-1} = P/σ_s² + Q/σ_n²
    inv_cov      = P / s_s ** 2 + Q / s_n ** 2
    # log|Σ| = r log(σ_s²) + (d-r) log(σ_n²)
    log_det      = r * np.log(s_s ** 2) + (d - r) * np.log(s_n ** 2)
    log_norm     = -0.5 * (d * np.log(2 * np.pi) + log_det)

    def true_predict_fn(X: np.ndarray) -> np.ndarray:
        log_probs = np.zeros((X.shape[0], K))
        for k in range(K):
            diff             = X - means[k]
            maha             = np.sum((diff @ inv_cov) * diff, axis=1)
            log_probs[:, k]  = np.log(weights[k]) + log_norm - 0.5 * maha
        return np.exp(logsumexp(log_probs, axis=1))

    def true_sample_fn(n: int, seed=None) -> np.ndarray:
        rng_s      = np.random.default_rng(seed)
        comps      = rng_s.choice(K, size=n, p=weights)
        X_out      = np.zeros((n, d))
        for k in range(K):
            mask = (comps == k)
            nk   = mask.sum()
            if nk > 0:
                np_k  = P @ rng_s.normal(0.0, s_s, size=(nk, d)).T
                nq_k  = Q @ rng_s.normal(0.0, s_n, size=(nk, d)).T
                X_out[mask] = means[k] + (np_k + nq_k).T
        return X_out

    return true_predict_fn, true_sample_fn


# ─── Main comparison ──────────────────────────────────────────────────────────

def run_comparison(
    d: int = 20,
    r: int = 3,
    K: int = 5,
    n: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Compare isotropic vs anisotropic kernels on a low-rank GMM.

    Produces the rows of Table 1 in conf_CU.

    Parameters
    ----------
    d, r : ambient dim and signal-subspace rank
    K    : number of GMM components
    n    : total samples (80% train / 20% test)
    seed : reproducibility

    Returns
    -------
    results : dict with keys
              'iso_ll', 'iso_js',
              'aniso_true_ll', 'aniso_true_js',
              'aniso_pca_ll',  'aniso_pca_js'
    """
    print(f"\n{'=' * 60}")
    print(f"Low-rank GMM: d={d}, r={r} (signal), K={K}, n={n}")
    print(f"{'=' * 60}")

    X, true_params        = generate_low_rank_gmm(n, K, d, r, seed=seed)
    n_train               = int(0.8 * n)
    X_train, X_test       = X[:n_train], X[n_train:]
    true_predict_fn, true_sample_fn = make_true_low_rank_fns(true_params)

    xi, s      = make_test_points_multiscale(X_train, q=min(100, n_train // 5), seed=0)
    fit_kwargs = dict(n_outer=10, n_inner=50, seed=seed)

    results = {}

    # ── 1. Isotropic kernel ───────────────────────────────────────────────────
    model_iso = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy())
    model_iso.fit(X_train, **fit_kwargs)
    results['iso_ll'] = model_iso.log_likelihood(X_test)
    results['iso_js'] = jensen_shannon_divergence(
        true_predict_fn, model_iso.predict_proba,
        true_sample_fn,  model_iso.sample,
        n_samples=10_000, seed=seed,
    )

    # ── 2. Anisotropic — true projector P* (oracle) ──────────────────────────
    model_true = GMMIsotropic(
        K=K, xi=xi.copy(), s=s.copy(),
        P=true_params['P'], rho=0.05,
    )
    model_true.fit(X_train, **fit_kwargs)
    results['aniso_true_ll'] = model_true.log_likelihood(X_test)
    results['aniso_true_js'] = jensen_shannon_divergence(
        true_predict_fn, model_true.predict_proba,
        true_sample_fn,  model_true.sample,
        n_samples=10_000, seed=seed,
    )

    # ── 3. Anisotropic — PCA-estimated projector ──────────────────────────────
    pca        = PCA(n_components=r).fit(X_train)
    P_pca      = pca.components_.T @ pca.components_    # (d, d) rank-r projector
    model_pca  = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy(), P=P_pca, rho=0.05)
    model_pca.fit(X_train, **fit_kwargs)
    results['aniso_pca_ll'] = model_pca.log_likelihood(X_test)
    results['aniso_pca_js'] = jensen_shannon_divergence(
        true_predict_fn, model_pca.predict_proba,
        true_sample_fn,  model_pca.sample,
        n_samples=10_000, seed=seed,
    )

    # ── Print results ─────────────────────────────────────────────────────────
    _w = 22
    print(f"\n{'Metric':<26} {'Isotropic':>{_w}} {'Anisotropic (P*)':>{_w}} {'Anisotropic (PCA)':>{_w}}")
    print('─' * (26 + 3 * _w + 2))
    print(f"{'Test Log-Likelihood':<26} {results['iso_ll']:>{_w}.4f} "
          f"{results['aniso_true_ll']:>{_w}.4f} {results['aniso_pca_ll']:>{_w}.4f}")
    print(f"{'Jensen-Shannon Div.':<26} {results['iso_js']:>{_w}.4f} "
          f"{results['aniso_true_js']:>{_w}.4f} {results['aniso_pca_js']:>{_w}.4f}")

    profit_tll = results['aniso_true_ll'] - results['iso_ll']
    profit_js  = results['iso_js']        - results['aniso_true_js']
    print(f"\nGain TestLL (P* vs Iso): {profit_tll:+.4f}")
    print(f"Gain JS     (Iso vs P*): {profit_js:+.4f}")

    return results


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Table 1, row 1: d=20, r=2
    run_comparison(d=20, r=2, K=5, n=1500, seed=42)

    # Table 1, row 2: d=100, r=3 — anisotropy should dominate
    run_comparison(d=100, r=3, K=5, n=2000, seed=42)

    # Table 1, row 3: r=d — control, all kernels should match
    print("\n[CONTROL] Isotropic data (r = d = 10) — anisotropy should not help:")
    run_comparison(d=10, r=10, K=5, n=1000, seed=42)
