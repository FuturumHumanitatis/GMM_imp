"""
model.py  —  GMM estimator via the Generalised Method of Moments.

Paper reference: §2–3 of conf_CU (Детали реализации, Функция потерь,
попеременная минимизация).

Architecture
────────────
``GMMIsotropic`` is the main estimator.  It accepts a ``GMMKernel``
instance (default: ``IsotropicKernel``) and an experimental
``DirectionalKernel`` path (L>0) — kernel algebra is fully hidden
behind the protocol, so the alternating-minimisation loop stays clean.

Alternating minimisation (paper §2, Шаг по z / Шаг по θ)
─────────────────────────────────────────────────────────
Outer iteration t:
    z^(t+1) = ½ (Z + M(θ^(t)))          ← surrogate update (closed form)
    θ^(t+1) = argmin ½ ||z^(t+1) − M(θ)||²  + pen(θ)   ← L-BFGS-B

Parameterisation
────────────────
    µ_k  = softmax(η)   (ensures µ_k > 0,  Σ µ_k = 1)
    σ_k  = exp(λ_k)     (ensures σ_k > 0)
    m_k  — unconstrained

KNOWN ISSUES
────────────
1.  ``n_iter`` kwarg silently ignored.
    All callers in experiments.py / t2.py pass  ``model.fit(..., n_iter=N)``.
    However, ``fit`` only declares ``n_outer`` and ``n_inner``; the extra kwarg
    falls into ``**kwargs`` and is never used.  The outer loop always runs
    ``n_outer`` (default 10) steps with ``n_inner`` (default 50) L-BFGS-B
    iterations each — regardless of any ``n_iter`` argument.

2.  ``active_components`` property signature.
    The original code defined it as ``def active_components(self, threshold=1e-3)``.
    Python properties cannot accept arguments; calling ``model.active_components``
    with a custom threshold raises ``TypeError``.  The threshold is hard-coded
    to ``1e-3`` here.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from kernels import (
    GMMKernel,
    IsotropicKernel,
    AnisotropicKernel,
    DirectionalKernel,
    generate_projection_matrix,
)


# ─────────────────────────────────────────────────────────────────────────────

class GMMIsotropic:
    """
    Isotropic-GMM estimator via alternating minimisation on the GMM loss.

    Despite the name, the model supports an arbitrary ``GMMKernel`` (including
    ``AnisotropicKernel``).  The name is kept for backward compatibility.

    Parameters
    ----------
    K            : number of mixture components
    xi           : test-function centres, shape (q, d)
    s            : test-function bandwidths, shape (q,)
    kernel       : ``GMMKernel`` instance.  If ``None``, falls back to the
                   legacy ``P`` / ``rho`` / ``L`` parameters below.
    kappa2       : weight-penalty coefficients κ_k², shape (K,).
                   Strictly-increasing values break symmetry and encourage
                   sparsity.  Default: zeros (no penalty).
    g            : centre-penalty coefficients g_k, shape (K,).
                   Default: zeros.
    entropy_reg  : entropy-regularisation strength for weights (overparameterised
                   setting).  Default: 0 (off).

    Legacy parameters (backward compatibility — prefer ``kernel``)
    ──────────────────────────────────────────────────────────────
    P   : (d, d) orthogonal projector for the anisotropic kernel (Лемма 1).
          If set, ``AnisotropicKernel(P, rho)`` is used automatically.
    rho : anisotropy parameter ρ ∈ (0, 1]  (default: 0.1).
    L   : number of directional projections (experimental; not in paper).
          Ignored when ``P`` is set.

    Learnable parameters (set by ``fit``)
    ──────────────────────────────────────
    mu    : (K,)
    m     : (K, d)
    sigma : (K,)
    """

    _ACTIVE_THRESHOLD = 1e-3  # component considered "dead" below this weight

    def __init__(
        self,
        K: int,
        xi: np.ndarray,
        s: np.ndarray,
        *,
        kernel: GMMKernel | None = None,
        kappa2: np.ndarray | None = None,
        g: np.ndarray | None = None,
        entropy_reg: float = 0.0,
        # ── legacy parameters ──
        P: np.ndarray | None = None,
        rho: float = 0.1,
        L: int = 0,
    ):
        self.K           = K
        self.xi          = xi
        self.s           = s
        self.q, self.d   = xi.shape
        self.entropy_reg = entropy_reg

        self.kappa2 = kappa2 if kappa2 is not None else np.zeros(K)
        self.g      = g      if g      is not None else np.zeros(K)

        # ── kernel selection ─────────────────────────────────────────────────
        if kernel is not None:
            self._kernel = kernel
        elif P is not None:
            self._kernel = AnisotropicKernel(P=P, rho=rho)
        elif L > 0:
            # Experimental — DirectionalKernel needs V; assigned during fit.
            self._kernel = None
            self._L      = L
        else:
            self._kernel = IsotropicKernel()

        # Backward-compat attributes
        self.P   = P
        self.rho = rho
        self.L   = L
        self.V   = None

        # Learnable parameters — None until fit() is called
        self.mu:    np.ndarray | None = None
        self.m:     np.ndarray | None = None
        self.sigma: np.ndarray | None = None

        self.loss_history: list[float] = []
        self.final_loss_: float        = float('inf')

    # ── initialisation ────────────────────────────────────────────────────────

    def _init_params(self, X: np.ndarray, seed=None) -> None:
        """
        Initialise (µ, m, σ) via K-means++.

        Centres: K-means++ cluster centres.
        Weights: uniform 1/K.
        σ_k    : sqrt(mean intra-cluster variance) — better than global std
                 in high dimensions (paper §3, Детали реализации).
        """
        km     = KMeans(n_clusters=self.K, init='k-means++', n_init=1,
                        random_state=seed)
        labels = km.fit_predict(X)
        self.m  = km.cluster_centers_
        self.mu = np.full(self.K, 1.0 / self.K)

        self.sigma = np.zeros(self.K)
        for k in range(self.K):
            mask = (labels == k)
            if mask.sum() > 1:
                self.sigma[k] = float(np.sqrt(np.var(X[mask], axis=0).mean())) + 1e-3
            else:
                self.sigma[k] = float(np.std(X)) * 0.1 + 1e-3

    # ── fitting ───────────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        n_outer: int = 10,
        n_inner: int = 50,
        warm_start: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> 'GMMIsotropic':
        """
        Fit the model by alternating minimisation.

        Parameters
        ----------
        X          : training data (n, d)
        n_outer    : outer alternating-min iterations (surrogate updates)
        n_inner    : L-BFGS-B inner iterations per outer step
        warm_start : if True, skip _init_params (continue from current state)
        verbose    : pass to scipy.optimize.minimize for L-BFGS-B diagnostics
        **kwargs   : ``seed`` is extracted here for reproducibility.

        .. note::
            KNOWN ISSUE — callers in experiments.py / t2.py pass
            ``n_iter=N`` expecting to control iterations.  This kwarg is
            silently absorbed into **kwargs and ignored; the loop always runs
            ``n_outer`` steps (default 10).  See module docstring §KNOWN ISSUES.

        Returns
        -------
        self
        """
        seed = kwargs.get('seed', None)

        if not warm_start or self.mu is None:
            self._init_params(X, seed=seed)

        # ── resolve kernel (may need V for DirectionalKernel) ─────────────
        kernel = self._resolve_kernel(seed=seed)

        # ── compute empirical moments Z (fixed throughout training) ────────
        Z = kernel.compute_z(X, self.xi, self.s)

        # ── helpers: pack / unpack parameter vector ────────────────────────
        def _pack(mu, m, sigma):
            return np.concatenate([np.log(mu + 1e-10), m.ravel(), np.log(sigma + 1e-10)])

        def _unpack(params):
            eta  = params[: self.K]
            ex   = np.exp(eta - eta.max())
            mu   = ex / ex.sum()
            m    = params[self.K: self.K * (1 + self.d)].reshape(self.K, self.d)
            sig  = np.exp(params[self.K * (1 + self.d):])
            return mu, m, sig

        def _psi_M(mu, m, sigma):
            """Return (M, Psi_aux) calling the active kernel."""
            M, _, aux = kernel.compute_psi_matrix(mu, m, sigma, self.xi, self.s)
            return M  # We only need M for the anchor update

        # ── initialise surrogate anchor z ──────────────────────────────────
        M_init  = _psi_M(self.mu, self.m, self.sigma)
        z_anchor = self._combine_anchor(Z, M_init)

        params = _pack(self.mu, self.m, self.sigma)
        self.loss_history = []

        # ── outer alternating-min loop ─────────────────────────────────────
        for _ in range(n_outer):
            z_fixed = self._copy_anchor(z_anchor)

            def obj_func(params):
                mu, m, sigma = _unpack(params)
                g_mu, g_m, g_sig, loss = kernel.compute_gradients(
                    mu, m, sigma, z_fixed, self.xi, self.s, self.kappa2, self.g
                )

                # Entropy regularisation on weights (overparameterised regime)
                if self.entropy_reg > 0.0:
                    safe_mu = np.clip(mu, 1e-10, None)
                    loss   -= self.entropy_reg * np.sum(safe_mu * np.log(safe_mu))
                    g_mu   += -self.entropy_reg * (np.log(safe_mu) + 1.0)

                # Re-parameterisation: η → µ  (softmax Jacobian)
                grad_eta = mu * (g_mu - np.dot(g_mu, mu))
                # Re-parameterisation: λ → σ  (exp Jacobian)
                grad_ls  = g_sig * sigma

                return loss, np.concatenate([grad_eta, g_m.ravel(), grad_ls])

            res    = minimize(obj_func, params, method='L-BFGS-B', jac=True,
                              options={'maxiter': n_inner, 'disp': verbose})
            params = res.x
            self.loss_history.append(res.fun)

            # Update anchor: z^(t+1) = ½ (Z + M(θ^(t+1)))
            mu_cur, m_cur, sig_cur = _unpack(params)
            M_cur   = _psi_M(mu_cur, m_cur, sig_cur)
            z_anchor = self._combine_anchor(Z, M_cur)

        # ── store final parameters ─────────────────────────────────────────
        self.mu, self.m, self.sigma = _unpack(params)
        self.final_loss_            = float(self.loss_history[-1])
        return self

    # ── inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Evaluate the estimated density p̂(x) at each row of X.

        p̂(x) = Σ_k µ_k · (2π σ_k²)^(-d/2) · exp(-||x - m_k||² / 2σ_k²)

        Returns
        -------
        density : (n,)   non-negative values (not normalised across X)
        """
        dists = cdist(X, self.m, metric='sqeuclidean')  # (n, K)
        prec  = 1.0 / (self.sigma ** 2 + 1e-15)
        norm  = (2.0 * np.pi) ** (-self.d / 2.0) * self.sigma ** (-self.d)
        return (self.mu * norm * np.exp(-0.5 * dists * prec)).sum(axis=1)

    def log_likelihood(self, X: np.ndarray) -> float:
        """
        Mean log-likelihood on X  (equivalent to ``TestLL`` metric).

        Returns
        -------
        TestLL = (1/N) Σ_n log p̂(x_n)
        """
        density = np.clip(self.predict_proba(X), 1e-300, None)
        return float(np.mean(np.log(density)))

    def sample(self, n: int, seed=None) -> np.ndarray:
        """
        Draw n samples from the fitted mixture.

        Returns
        -------
        X : (n, d)
        """
        rng        = np.random.default_rng(seed)
        components = rng.choice(self.K, size=n, p=self.mu)
        X          = np.zeros((n, self.d))
        for k in range(self.K):
            mask = (components == k)
            nk   = mask.sum()
            if nk > 0:
                X[mask] = rng.normal(loc=self.m[k], scale=self.sigma[k],
                                     size=(nk, self.d))
        return X

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def active_components(self) -> int:
        """
        Number of components with weight > 1e-3.

        .. note::
            KNOWN ISSUE — the original code defined this as
            ``def active_components(self, threshold=1e-3)`` (a method with a
            default argument decorated as a property).  In Python, properties
            cannot accept arguments; that signature raised ``TypeError`` when
            called with a custom threshold.  The threshold is now hard-coded
            to ``_ACTIVE_THRESHOLD = 1e-3``.  To query with a different
            threshold, use  ``np.sum(model.mu > threshold)`` directly.
        """
        if self.mu is None:
            return 0
        return int(np.sum(self.mu > self._ACTIVE_THRESHOLD))

    def get_params(self) -> dict:
        """Return a copy of the current learnable parameters."""
        return {
            'mu':    self.mu.copy()    if self.mu    is not None else None,
            'm':     self.m.copy()     if self.m     is not None else None,
            'sigma': self.sigma.copy() if self.sigma is not None else None,
            'K':     self.K,
        }

    # ── internal helpers ──────────────────────────────────────────────────────

    def _resolve_kernel(self, seed=None) -> GMMKernel:
        """
        Return the active kernel, constructing DirectionalKernel when needed.

        DirectionalKernel requires a random projection matrix V that is built
        from scratch at the start of each ``fit`` call.
        """
        if self._kernel is not None:
            return self._kernel

        # DirectionalKernel path (experimental, L > 0)
        rng_v  = np.random.default_rng(seed)
        V_raw  = rng_v.normal(0.0, 1.0, (self.d, self._L))
        self.V = V_raw / np.linalg.norm(V_raw, axis=0, keepdims=True)
        return DirectionalKernel(V=self.V)

    @staticmethod
    def _combine_anchor(Z, M):
        """
        Surrogate update:  z^(t+1) = ½ (Z + M(θ)).

        Works for both scalar arrays (isotropic / anisotropic) and tuples
        (directional kernel).
        """
        if isinstance(Z, tuple):
            return tuple(0.5 * (z_i + m_i) for z_i, m_i in zip(Z, M))
        return 0.5 * (Z + M)

    @staticmethod
    def _copy_anchor(z):
        """Deep copy the anchor (supports tuple anchors)."""
        if isinstance(z, tuple):
            return tuple(zi.copy() for zi in z)
        return z.copy()

    # ── dunder ────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        kernel_name = type(self._kernel).__name__ if self._kernel else 'DirectionalKernel'
        fitted      = self.mu is not None
        active      = self.active_components if fitted else '?'
        return (f"GMMIsotropic(K={self.K}, d={self.d}, q={self.q}, "
                f"kernel={kernel_name}, active={active}, fitted={fitted})")
