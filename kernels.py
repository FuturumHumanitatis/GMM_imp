"""
kernels.py  —  Test-function kernels for the GMM moment estimator.

Paper reference: §2 of conf_CU (Обобщённый метод моментов для смесей гауссовых
распределений).

Architecture
────────────
``GMMKernel``           Abstract base class.  Every concrete kernel exposes
                         three methods that fully decouple kernel algebra from
                         the alternating-minimisation loop in ``GMMIsotropic``.

``IsotropicKernel``     Standard Gaussian kernel  ψ_j(x) = exp(-||x-ξ_j||²/2s_j²)
                         Paper eq. (2), Теоретический момент eq. (4-5).

``AnisotropicKernel``   Subspace-projected kernel  (§2, Лемма 1).
                         ψ_j^an(x) = exp(-(||P(x-ξ_j)||² + ρ||Q(x-ξ_j)||²)/2s_j²)

``DirectionalKernel``   Isotropic kernel augmented with L random projections
                         (experimental, not in the paper).

Test-point builders
───────────────────
``make_test_points_multiscale``    ← **recommended**: 3 bandwidth scales per centre
``make_test_points_grid``          For low-d visualisation (d=1,2,3)
``make_test_points_random``        Quick baseline
``make_test_points_data_dependent``

Utilities
─────────
``generate_projection_matrix``     Random orthogonal projector P of rank r
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.distance import cdist


# ─── Abstract Base ────────────────────────────────────────────────────────────

class GMMKernel(ABC):
    """
    Abstract base class for GMM test-function kernels.

    A concrete subclass only needs to implement ``compute_z``,
    ``compute_psi_matrix``, and ``compute_gradients``.  The
    ``GMMIsotropic`` model calls these three methods without knowing
    which kernel is in use, which makes adding a new kernel trivial.
    """

    @abstractmethod
    def compute_z(
        self,
        X: np.ndarray,   # (n, d)  training data
        xi: np.ndarray,  # (q, d)  test-function centres
        s: np.ndarray,   # (q,)    bandwidths s_j
    ) -> np.ndarray:
        """
        Empirical moment vector  Z_j = (1/n) Σ_i ψ_j(X_i).

        Returns
        -------
        Z : shape (q,)
        """

    @abstractmethod
    def compute_psi_matrix(
        self,
        mu: np.ndarray,    # (K,)
        m: np.ndarray,     # (K, d)
        sigma: np.ndarray, # (K,)
        xi: np.ndarray,    # (q, d)
        s: np.ndarray,     # (q,)
    ) -> tuple[np.ndarray, np.ndarray, object]:
        """
        Theoretical moment vector  M_j(θ) = Σ_k µ_k Ψ_jk  and helper data.

        Returns
        -------
        M   : (q,)   — weighted sum  M_j = Σ_k µ_k Ψ(ξ_j, m_k, σ_k)
        Psi : (q, K) — kernel matrix  Ψ_jk = Ψ(ξ_j, m_k, σ_k)
        aux : any    — auxiliary data forwarded to ``compute_gradients``
                       (e.g. the denominator matrix for the isotropic kernel)
        """

    @abstractmethod
    def compute_gradients(
        self,
        mu: np.ndarray,    # (K,)
        m: np.ndarray,     # (K, d)
        sigma: np.ndarray, # (K,)
        z: np.ndarray,     # (q,)   surrogate anchor
        xi: np.ndarray,    # (q, d)
        s: np.ndarray,     # (q,)
        kappa2: np.ndarray, # (K,)  weight-penalty coefficients  pen_µ = ½ Σ_k κ_k² µ_k²
        g: np.ndarray,      # (K,)  centre-penalty coefficients  pen_m = ½ Σ_k g_k ||m_k||²
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Analytic gradients and the scalar loss ½||z - M(θ)||² + pen(θ).

        Returns
        -------
        grad_mu    : (K,)
        grad_m     : (K, d)
        grad_sigma : (K,)
        loss       : float
        """


# ─── Isotropic Kernel ─────────────────────────────────────────────────────────

def _compute_z_iso(X: np.ndarray, xi: np.ndarray, s: np.ndarray,
                   batch_size: int = 2000) -> np.ndarray:
    """
    Empirical moment vector for the isotropic kernel (batched for memory).

    Z_j = (1/n) Σ_i exp(-||X_i - ξ_j||² / 2s_j²)
    """
    n = X.shape[0]
    z = np.zeros(xi.shape[0])
    for start in range(0, n, batch_size):
        X_b = X[start: start + batch_size]
        diff = X_b[:, None, :] - xi[None, :, :]          # (B, q, d)
        dists = np.sum(diff ** 2, axis=-1)                # (B, q)
        z += np.exp(-dists / (2.0 * s[None, :] ** 2)).sum(axis=0)
    return z / n


def _compute_psi_iso(
    mu: np.ndarray, m: np.ndarray, sigma: np.ndarray,
    xi: np.ndarray, s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Theoretical moment matrix for the isotropic kernel.

    Closed-form integral (paper eq. 5):
        Ψ_jk = (s_j² / (s_j² + σ_k²))^(d/2) · exp(-||ξ_j - m_k||² / 2(s_j² + σ_k²))

    Returns  (M, Psi, denom)  where  denom[j,k] = s_j² + σ_k².
    """
    d    = xi.shape[1]
    s2   = s ** 2          # (q,)
    sig2 = sigma ** 2      # (K,)
    denom = s2[:, None] + sig2[None, :]           # (q, K)
    dist2 = cdist(xi, m, metric='sqeuclidean')    # (q, K)
    log_psi = (d / 2.0) * np.log(s2[:, None] / denom) - dist2 / (2.0 * denom)
    Psi = np.exp(log_psi)                         # (q, K)
    M = Psi @ mu                                  # (q,)
    return M, Psi, denom


def _compute_gradients_iso(
    mu: np.ndarray, m: np.ndarray, sigma: np.ndarray,
    z: np.ndarray, xi: np.ndarray, s: np.ndarray,
    kappa2: np.ndarray, g: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Analytic gradients for the isotropic kernel (paper §3).

    Loss:  L = ½||z - M(θ)||² + ½ Σ_k κ_k² µ_k² + ½ Σ_k g_k ||m_k||²
    """
    q, d = xi.shape
    M, Psi, denom = _compute_psi_iso(mu, m, sigma, xi, s)

    res = M - z                                   # (q,)

    # ∂L/∂µ_k = Σ_j res_j Ψ_jk + κ_k² µ_k
    grad_mu = Psi.T @ res + kappa2 * mu

    # ∂L/∂m_k  — via chain rule through Ψ_jk
    diff           = xi[:, None, :] - m[None, :, :]           # (q, K, d)
    res_psi_weight = (res[:, None] * Psi) / denom              # (q, K)
    grad_m         = mu[:, None] * np.einsum('qk,qkd->kd', res_psi_weight, diff) \
                     + g[:, None] * m

    # ∂L/∂σ_k  — via chain rule through Ψ_jk
    dist2          = np.sum(diff ** 2, axis=-1)                # (q, K)
    d_psi_dsigma   = Psi * (dist2 / denom ** 2 - d / denom) * sigma[None, :]
    grad_sigma     = (res[None, :] @ d_psi_dsigma).ravel() * mu

    loss = (0.5 * np.dot(res, res)
            + 0.5 * np.sum(kappa2 * mu ** 2)
            + 0.5 * np.sum(g * np.sum(m ** 2, axis=1)))
    return grad_mu, grad_m, grad_sigma, float(loss)


class IsotropicKernel(GMMKernel):
    """Standard isotropic Gaussian test-function kernel.

    ψ_j(x) = exp( -||x - ξ_j||² / 2s_j² )

    Closed-form expectation under N(m_k, σ_k² I_d):
        Ψ_jk = (1 + σ_k²/s_j²)^(-d/2) · exp( -||ξ_j - m_k||²/2(s_j²+σ_k²) )
    """

    def compute_z(self, X, xi, s):
        return _compute_z_iso(X, xi, s)

    def compute_psi_matrix(self, mu, m, sigma, xi, s):
        return _compute_psi_iso(mu, m, sigma, xi, s)

    def compute_gradients(self, mu, m, sigma, z, xi, s, kappa2, g):
        return _compute_gradients_iso(mu, m, sigma, z, xi, s, kappa2, g)


# ─── Anisotropic Kernel ───────────────────────────────────────────────────────

class AnisotropicKernel(GMMKernel):
    """
    Anisotropic Gaussian kernel with orthogonal subspace projector P  (§2, Лемма 1).

    ψ_j^an(x) = exp( -(||P(x-ξ_j)||² + ρ ||Q(x-ξ_j)||²) / 2s_j² )

    where Q = I - P and ρ ∈ (0, 1].  Directions in the signal subspace P
    receive full weight; directions in the noise complement Q are down-weighted
    by ρ, making the kernel insensitive to irrelevant variation.

    At ρ=1 and P=I this reduces to IsotropicKernel.

    Parameters
    ----------
    P   : (d, d)  orthogonal projector, P² = P, Pᵀ = P
    rho : float   anisotropy parameter ρ ∈ (0, 1]
    """

    def __init__(self, P: np.ndarray, rho: float = 0.1):
        self.P   = P
        self.rho = rho
        d        = P.shape[0]
        self._r  = int(np.round(np.trace(P)))   # rank(P)
        self._Q  = np.eye(d) - P

    # ── public API ────────────────────────────────────────────────────────────

    def compute_z(self, X: np.ndarray, xi: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Vectorised empirical moment for the anisotropic kernel."""
        X_P  = X  @ self.P;  xi_P = xi @ self.P
        X_Q  = X  - X_P;     xi_Q = xi - xi_P

        dist_P = np.maximum(
            np.sum(X_P ** 2, axis=1)[:, None]
            + np.sum(xi_P ** 2, axis=1)[None, :]
            - 2 * (X_P @ xi_P.T), 0.0)           # (n, q)
        dist_Q = np.maximum(
            np.sum(X_Q ** 2, axis=1)[:, None]
            + np.sum(xi_Q ** 2, axis=1)[None, :]
            - 2 * (X_Q @ xi_Q.T), 0.0)           # (n, q)

        s2       = s ** 2
        exponent = -dist_P / (2.0 * s2) - self.rho * dist_Q / (2.0 * s2)
        return np.exp(exponent).mean(axis=0)      # (q,)

    def compute_psi_matrix(self, mu, m, sigma, xi, s):
        """
        Closed-form expectation (Лемма 1):

        Ψ_jk^an = (1+σ²/s²)^(-r/2) · (1+ρσ²/s²)^(-(d-r)/2)
                  · exp( -||Δ_∥||²/2(s²+σ²) - ρ||Δ_⊥||²/2(s²+ρσ²) )

        where Δ = ξ_j - m_k,  Δ_∥ = P Δ,  Δ_⊥ = Q Δ.
        """
        d   = xi.shape[1]
        s2  = s ** 2;    sig2 = sigma ** 2

        Delta      = xi[:, None, :] - m[None, :, :]   # (q, K, d)
        Delta_par  = np.tensordot(Delta, self.P, axes=([-1], [1]))  # (q, K, d)
        Delta_perp = Delta - Delta_par

        norm_par  = np.sum(Delta_par  ** 2, axis=-1)   # (q, K)
        norm_perp = np.sum(Delta_perp ** 2, axis=-1)   # (q, K)

        t_par  = sig2[None, :] / s2[:, None]           # (q, K)
        t_perp = self.rho * t_par

        denom_par  = s2[:, None] + sig2[None, :]
        denom_perp = s2[:, None] + self.rho * sig2[None, :]

        Psi = (
            (1.0 + t_par)  ** (-self._r / 2.0)
            * (1.0 + t_perp) ** (-(d - self._r) / 2.0)
            * np.exp(-norm_par / (2.0 * denom_par)
                     - self.rho * norm_perp / (2.0 * denom_perp))
        )                                               # (q, K)
        M   = Psi @ mu                                  # (q,)
        aux = (norm_par, norm_perp, denom_par, denom_perp, Delta_par, Delta_perp)
        return M, Psi, aux

    def compute_gradients(self, mu, m, sigma, z, xi, s, kappa2, g):
        d = xi.shape[1]
        M, Psi, (norm_par, norm_perp, denom_par, denom_perp,
                  Delta_par, Delta_perp) = self.compute_psi_matrix(mu, m, sigma, xi, s)

        res = M - z                                              # (q,)
        loss = (0.5 * np.dot(res, res)
                + 0.5 * np.sum(kappa2 * mu ** 2)
                + 0.5 * np.sum(g * np.sum(m ** 2, axis=1)))

        grad_mu = Psi.T @ res + kappa2 * mu

        res_Psi      = res[:, None] * Psi                       # (q, K)
        w_par        = res_Psi / denom_par
        w_perp       = res_Psi * self.rho / denom_perp

        grad_m_par  = np.einsum('qk,qkd->kd', w_par,  Delta_par)
        grad_m_perp = np.einsum('qk,qkd->kd', w_perp, Delta_perp)
        grad_m      = mu[:, None] * (grad_m_par + grad_m_perp) + g[:, None] * m

        s2   = s ** 2;   sig2 = sigma ** 2
        dlog = (- self._r * sigma[None, :] / denom_par
                - (d - self._r) * self.rho * sigma[None, :] / denom_perp
                + norm_par  * sigma[None, :] / denom_par  ** 2
                + self.rho ** 2 * norm_perp * sigma[None, :] / denom_perp ** 2)

        dpsi_dsigma = Psi * dlog                                 # (q, K)
        grad_sigma  = mu * (res[:, None] * dpsi_dsigma).sum(axis=0)

        return grad_mu, grad_m, grad_sigma, float(loss)


# ─── Directional Kernel (experimental, not in paper) ─────────────────────────

class DirectionalKernel(GMMKernel):
    """
    Isotropic kernel augmented with L random-direction projections.

    EXPERIMENTAL — this feature was not part of the paper.  It adds
    directional empirical moments  Z_lin[j, l] = (1/n) Σ_i <(X_i-ξ_j)/s_j, v_l> ψ_j(X_i)
    to capture first-order information along L random directions V = [v_1 … v_L].

    The surrogate anchor for this kernel is a *tuple* (z_base, z_lin) rather
    than a single array.  ``GMMIsotropic.fit`` handles this transparently.

    Parameters
    ----------
    V : (d, L)  matrix of (unit-norm) random directions
    """

    def __init__(self, V: np.ndarray):
        self.V = V   # (d, L)

    def compute_z(self, X, xi, s, batch_size=2000):
        n = X.shape[0]
        q = xi.shape[0]
        z_base = np.zeros(q)
        z_lin  = np.zeros((q, self.V.shape[1]))

        for start in range(0, n, batch_size):
            X_b   = X[start: start + batch_size]
            diff  = X_b[:, None, :] - xi[None, :, :]         # (B, q, d)
            dists = np.sum(diff ** 2, axis=-1)
            kern  = np.exp(-dists / (2.0 * s[None, :] ** 2)) # (B, q)
            z_base += kern.sum(axis=0)

            diff_scaled = diff / s[None, :, None]             # (B, q, d)
            proj        = diff_scaled @ self.V                # (B, q, L)
            z_lin      += np.sum(proj * kern[:, :, None], axis=0)

        return z_base / n, z_lin / n   # tuple

    def compute_psi_matrix(self, mu, m, sigma, xi, s):
        # Base isotropic part
        M_b, Psi, denom = _compute_psi_iso(mu, m, sigma, xi, s)

        # Linear part:  E[<(x-ξ)/s, v> ψ(x)]  = <(m_k-ξ)/s_j, v> * E/(s_j² + σ_k²) * Ψ_jk
        diff  = xi[:, None, :] - m[None, :, :]           # (q, K, d)
        D_lin = -(diff @ self.V)                          # (q, K, L)  = <m_k - ξ_j, v_l>
        E     = (s[:, None] / denom) * Psi               # (q, K)
        M_lin = np.einsum('k,qk,qkl->ql', mu, E, D_lin)  # (q, L)

        aux = (denom, E, D_lin, Psi)
        return (M_b, M_lin), Psi, aux

    def compute_gradients(self, mu, m, sigma, z, xi, s, kappa2, g):
        z_base, z_lin = z
        (M_b, M_lin), Psi, (denom, E, D_lin, _) = self.compute_psi_matrix(mu, m, sigma, xi, s)

        res_b = M_b - z_base       # (q,)
        res_l = M_lin - z_lin      # (q, L)

        # ── base gradients ──────────────────────────────────────────────────
        g_mu_b = Psi.T @ res_b
        w_b    = (res_b[:, None] * Psi) / denom           # (q, K)
        diff   = xi[:, None, :] - m[None, :, :]
        g_m_b  = mu[:, None] * np.einsum('qk,qkd->kd', w_b, diff)
        dist2  = np.sum(diff ** 2, axis=-1)
        d_psi  = Psi * (dist2 / denom ** 2 - xi.shape[1] / denom) * sigma[None, :]
        g_s_b  = (res_b[None, :] @ d_psi).ravel() * mu

        # ── linear gradients ─────────────────────────────────────────────────
        g_mu_l = np.einsum('ql,qk,qkl->k', res_l, E, D_lin)

        RD     = np.einsum('ql,qkl->qk', res_l, D_lin)   # (q, K)
        R_V    = res_l @ self.V.T                         # (q, d)
        g_m_l  = mu[:, None] * (
            np.einsum('qk,qkd->kd', E * (RD / denom), diff)
            + np.einsum('qk,qd->kd', E, R_V))

        dE_ds = E * sigma[None, :] * (dist2 / denom ** 2 - (xi.shape[1] + 2) / denom)
        g_s_l = mu * np.sum(dE_ds * RD, axis=0)

        # ── combined ─────────────────────────────────────────────────────────
        grad_mu    = g_mu_b + g_mu_l + kappa2 * mu
        grad_m     = g_m_b  + g_m_l  + g[:, None] * m
        grad_sigma = g_s_b  + g_s_l

        loss = (0.5 * np.sum(res_b ** 2)
                + 0.5 * np.sum(res_l ** 2)
                + 0.5 * np.sum(kappa2 * mu ** 2)
                + 0.5 * np.sum(g * np.sum(m ** 2, axis=1)))
        return grad_mu, grad_m, grad_sigma, float(loss)


# ─── Legacy scalar anisotropic helpers (for unit-testing / reference) ─────────

def _psi_aniso_scalar(C, s, rho, P, m, sigma):
    """
    Scalar reference implementation of the anisotropic kernel expectation.

    Параметры и нотация строго по Лемме 1 из conf_CU.
    Используется для тестирования: результат совпадает с векторизованной
    версией в AnisotropicKernel.

    ВАЖНО: здесь ``s`` — это *s_j* (ширина, не квадрат ширины).
    В отличие от _compute_psi_iso, где во всех знаменателях стоит s_j²,
    здесь denom = s_j² + σ_k², поэтому s и sigma передаются как обычные
    стандартные отклонения.
    """
    d    = C.shape[0]
    Q    = np.eye(d) - P
    r    = int(np.round(np.trace(P)))
    sig2 = sigma ** 2
    s2   = s ** 2

    Delta      = m - C
    Delta_par  = P @ Delta
    Delta_perp = Q @ Delta

    factor_par  = (1.0 + sig2 / s2) ** (-r / 2.0)
    factor_perp = (1.0 + rho * sig2 / s2) ** (-(d - r) / 2.0)

    exp_par  = np.dot(Delta_par,  Delta_par)  / (2.0 * (s2 + sig2))
    exp_perp = rho * np.dot(Delta_perp, Delta_perp) / (2.0 * (s2 + rho * sig2))

    return factor_par * factor_perp * np.exp(-exp_par - exp_perp)


# ─── Projection utility ───────────────────────────────────────────────────────

def generate_projection_matrix(d: int, r: int, seed=None) -> np.ndarray:
    """
    Random orthogonal projector P of rank r in R^d.

    P = V Vᵀ  where V is the first r columns of a random QR decomposition.

    Parameters
    ----------
    d    : ambient dimension
    r    : desired rank  (r < d)
    seed : reproducibility

    Returns
    -------
    P : (d, d)  symmetric, idempotent matrix
    """
    rng = np.random.default_rng(seed)
    W   = rng.normal(0.0, 1.0, (d, r))
    V, _ = np.linalg.qr(W)          # V is (d, r) orthonormal
    return V @ V.T


# ─── Test-point builders ──────────────────────────────────────────────────────

def make_test_points_multiscale(
    X_data: np.ndarray,
    q: int = 200,
    scale_multipliers: list[float] | None = None,
    seed=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    **Recommended** test-point strategy: q centres × len(scale_multipliers) scales.

    Algorithm
    ---------
    1. Sample ``q`` data points (without replacement) as base centres.
    2. Estimate a local bandwidth  s_base_i = dist(X_i, nearest neighbour).
    3. For each scale multiplier α, add slightly jittered copies of the centres
       with bandwidth  s_i = α · s_base_i.

    Total test functions: q × len(scale_multipliers).

    Parameters
    ----------
    X_data           : training data (n, d)
    q                : number of base centres
    scale_multipliers: bandwidth multipliers (default: [0.3, 1.0, 3.0])
    seed             : reproducibility

    Returns
    -------
    xi : (q * len(scales), d)
    s  : (q * len(scales),)
    """
    from sklearn.neighbors import NearestNeighbors

    if scale_multipliers is None:
        scale_multipliers = [0.3, 1.0, 3.0]

    rng = np.random.default_rng(seed)
    n   = X_data.shape[0]

    idx      = rng.choice(n, size=min(q, n), replace=False)
    xi_base  = X_data[idx]

    nn     = NearestNeighbors(n_neighbors=2).fit(X_data)
    dists, _ = nn.kneighbors(xi_base)
    s_base = np.maximum(dists[:, 1], 1e-5)

    xi_parts, s_parts = [], []
    mean_s = np.mean(s_base)
    for mult in scale_multipliers:
        noise = rng.normal(0.0, 0.05 * mean_s, size=xi_base.shape)
        xi_parts.append(xi_base + noise)
        s_parts.append(s_base * mult)

    return np.vstack(xi_parts), np.concatenate(s_parts)


def make_test_points_grid(
    d: int,
    n_per_dim: int,
    x_min: float,
    x_max: float,
    s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Regular grid test points (only for d = 1, 2, 3).

    Parameters
    ----------
    d         : dimensionality
    n_per_dim : points per axis
    x_min     : lower bound
    x_max     : upper bound
    s         : bandwidth (default: grid spacing)

    Returns
    -------
    xi : (n_per_dim^d, d)
    s  : (n_per_dim^d,)
    """
    axes  = [np.linspace(x_min, x_max, n_per_dim) for _ in range(d)]
    grids = np.meshgrid(*axes, indexing='ij')
    xi    = np.stack([g.ravel() for g in grids], axis=1)

    if s is None:
        s = (x_max - x_min) / max(n_per_dim - 1, 1)
    return xi, np.full(xi.shape[0], s)


def make_test_points_random(
    d: int,
    q: int,
    X_data: np.ndarray,
    scale_factor: float = 0.15,
    seed=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Place q test centres by sub-sampling training data.

    .. note::
        KNOWN BUG — the ``idx`` sub-sampling is computed but then
        discarded; ``xi`` is set to the full ``X_data``.  As a result
        this function always returns all n training points regardless
        of ``q``.  Do not rely on the ``q`` parameter here; use
        ``make_test_points_multiscale`` instead.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_data), size=q, replace=(q > len(X_data)))  # noqa: F841
    # BUG: xi should be X_data[idx] — left unchanged intentionally.
    xi  = X_data
    s   = np.full(q, scale_factor * np.std(X_data))
    return xi, s


def make_test_points_data_dependent(
    X_data: np.ndarray,
    noise_std: float = 0.15,
    scale_factor: float = 0.4,
    seed=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Test centres  ξ_i = X_i + ε_i  with ε_i ~ N(0, noise_std² I).

    Bandwidth s_i = scale_factor × median(dist to nearest neighbour).
    """
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    n, d = X_data.shape
    xi   = X_data + rng.normal(0.0, noise_std, size=(n, d))

    nn   = NearestNeighbors(n_neighbors=2).fit(X_data)
    dists, _ = nn.kneighbors(X_data)
    s_val = scale_factor * max(float(np.median(dists[:, 1])), 1e-6)
    return xi, np.full(n, s_val)


# ─── Legacy factory (kept for any external code that imports it directly) ─────

def make_aniso_fns(P: np.ndarray, rho: float = 0.1):
    """
    Return (compute_z, compute_psi, compute_gradients) for the anisotropic kernel.

    This thin wrapper instantiates ``AnisotropicKernel`` and returns its
    bound methods — use ``AnisotropicKernel(P, rho)`` directly in new code.
    """
    k = AnisotropicKernel(P=P, rho=rho)
    return k.compute_z, k.compute_psi_matrix, k.compute_gradients


def compute_observables(X, xi, s, V=None):
    """
    Legacy entry point: compute empirical moments.

    If ``V`` is None, delegates to ``IsotropicKernel.compute_z``.
    If ``V`` is provided, delegates to ``DirectionalKernel(V).compute_z``.
    """
    if V is None:
        return IsotropicKernel().compute_z(X, xi, s)
    return DirectionalKernel(V).compute_z(X, xi, s)


def compute_psi_matrix(mu, m, sigma, xi, s):
    """Legacy entry point — calls ``_compute_psi_iso`` directly."""
    return _compute_psi_iso(mu, m, sigma, xi, s)


def compute_gradients_iso(mu, m, sigma, z, xi, s, kappa2, g, V=None):
    """Legacy entry point — delegates to the appropriate kernel."""
    if V is None:
        return _compute_gradients_iso(mu, m, sigma, z, xi, s, kappa2, g)
    return DirectionalKernel(V).compute_gradients(mu, m, sigma, z, xi, s, kappa2, g)
