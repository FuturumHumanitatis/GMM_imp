"""
experiments.py  —  Experiment runners and visualisation helpers.

Configurations
──────────────
``FitConfig``   Controls the alternating-minimisation loop.
``TestConfig``  Controls metric evaluation (sample sizes, test-point setup).

Both are TypedDicts (pure type hints, zero runtime overhead).
Pass them as plain dicts — all keys are optional with safe defaults.

KNOWN ISSUE — n_iter is silently ignored
─────────────────────────────────────────
``build_model`` and ``run_*`` functions pass ``n_iter`` to ``model.fit()``
via keyword arguments.  Because ``GMMIsotropic.fit`` declares ``n_outer``
and ``n_inner`` (not ``n_iter``), the value falls into ``**kwargs`` and is
never used.  The loop always runs ``n_outer=10`` outer steps with
``n_inner=50`` L-BFGS-B steps each.

Public API
──────────
``build_model``               Construct a GMMIsotropic with test functions.
``run_single_experiment``     One training run + full metrics.
``run_repeated_experiment``   n_runs repetitions → mean ± std.
``run_comparison_experiment`` Our model vs sklearn EM side-by-side.
``plot_2d_result``            Scatter + ellipses for d=2 experiments.
``plot_loss_history``         Training-loss curve.
``print_comparison_table``    Console table matching the paper format.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture as SklearnGMM

from data import sample_gmm, make_true_fns
from kernels import make_test_points_multiscale, generate_projection_matrix
from model import GMMIsotropic
from metrics import (
    evaluate_all_metrics,
    test_log_likelihood,
    jensen_shannon_divergence,
    parametric_distance,
    component_recovery_rate,
)


# ─── Configuration types (TypedDict = pure documentation, zero overhead) ──────

# These are plain dict keys documented here for discoverability.
# Pass any subset; missing keys fall back to the defaults below.
#
# FitConfig keys
#   n_iter        int   — passed to fit(); CURRENTLY IGNORED (see module docstring)
#   n_iter_phase2 int   — passed to second fit() call; CURRENTLY IGNORED
#   n_restarts    int   — independent restart count for model selection
#   verbose       bool  — forward to L-BFGS-B
#
# TestConfig keys
#   n_test           int   — TestLL sample size
#   n_js             int   — JS Monte-Carlo sample size
#   active_threshold float — µ_k threshold for "dead" components
#   q                int   — base number of test-point centres
#   scales           list  — bandwidth multipliers (default [0.3, 1.0, 3.0])
#   rho              float — anisotropy ρ for high-d (default 0.1)

_DEFAULT_FIT: dict[str, Any] = dict(
    n_iter=250,
    n_iter_phase2=150,
    n_restarts=3,
    verbose=False,
)

_DEFAULT_TEST: dict[str, Any] = dict(
    n_test=5_000,
    n_js=20_000,
    active_threshold=1e-3,
    q=200,
    scales=[0.3, 1.0, 3.0],
    rho=0.1,
)


# ─── Model builder ────────────────────────────────────────────────────────────

def build_model(
    K_fit: int,
    X_train: np.ndarray,
    config: dict | None = None,
    kappa_strategy: str = 'zero',
    entropy_reg: float = 0.0,
    seed: int = 42,
) -> tuple[GMMIsotropic, np.ndarray, np.ndarray]:
    """
    Construct a ``GMMIsotropic`` with multi-scale test functions.

    Kappa strategies
    ──────────────────
    'zero'    κ_k² = 0  (no weight penalty)
    'default' κ_k² = 0.01 · k  (strictly increasing → breaks symmetry)

    Anisotropy heuristic (high-d)
    ──────────────────────────────
    When d ≥ 10, a random projector of rank max(5, √d) is attached
    as ``AnisotropicKernel`` with ρ = config['rho'].
    This is an implementation detail, not part of the core paper algorithm.

    Parameters
    ----------
    K_fit          : number of components to fit
    X_train        : (n, d) training data
    config         : TestConfig subset (see module docstring)
    kappa_strategy : 'zero' or 'default'
    entropy_reg    : entropy regularisation strength
    seed           : reproducibility for test-point generation

    Returns
    -------
    model   : GMMIsotropic (not yet fitted)
    xi_fine : test-function centres (same as model.xi — kept for clarity)
    s_fine  : test-function bandwidths
    """
    cfg = {**_DEFAULT_TEST, **(config or {})}
    d   = X_train.shape[1]

    # ── kappa vector ─────────────────────────────────────────────────────────
    if kappa_strategy == 'zero':
        kappa2 = np.zeros(K_fit)
    elif kappa_strategy == 'default':
        kappa2 = np.arange(1, K_fit + 1, dtype=float) * 0.01
    else:
        raise ValueError(f"Unknown kappa_strategy: '{kappa_strategy}'.  "
                         f"Choose 'zero' or 'default'.")

    # ── multi-scale test functions ────────────────────────────────────────────
    xi, s = make_test_points_multiscale(
        X_train, q=cfg['q'], scale_multipliers=cfg['scales'], seed=seed
    )

    # ── kernel selection ─────────────────────────────────────────────────────
    # For high-dimensional data, attach an anisotropic projector as a heuristic
    # to reduce the effective noise dimensionality (not part of the paper's main
    # algorithm — for the paper experiments see exp_aniso.py).
    P, rho = None, 1.0
    if d >= 10:
        r_proj = max(5, int(np.sqrt(d)))
        if r_proj < d:
            P   = generate_projection_matrix(d, r_proj, seed=seed)
            rho = cfg['rho']

    model = GMMIsotropic(
        K=K_fit, xi=xi, s=s,
        kappa2=kappa2, entropy_reg=entropy_reg,
        P=P, rho=rho,
    )
    return model, xi, s


# ─── Single experiment ────────────────────────────────────────────────────────

def run_single_experiment(
    mu_true: np.ndarray,
    m_true: np.ndarray,
    sigma_true: np.ndarray,
    n_train: int = 1000,
    fit_cfg: dict | None = None,
    test_cfg: dict | None = None,
    verbose: bool = True,
    seed=None,
) -> tuple[dict, GMMIsotropic]:
    """
    One training run with multiple restarts; return best model and metrics.

    Parameters
    ----------
    mu_true, m_true, sigma_true : true GMM parameters
    n_train                     : training sample size
    fit_cfg                     : FitConfig subset
    test_cfg                    : TestConfig subset
    verbose                     : print summary line
    seed                        : base seed (restarts use seed+i)

    Returns
    -------
    metrics : dict('TestLL', 'JS', 'PD', 'CRR', 'K_active')
    model   : best-loss fitted GMMIsotropic
    """
    fc = {**_DEFAULT_FIT,  **(fit_cfg  or {})}
    tc = {**_DEFAULT_TEST, **(test_cfg or {})}

    K = len(mu_true)
    d = m_true.shape[1]

    X_train, _ = sample_gmm(n_train, mu_true, m_true, sigma_true, seed=seed)
    proto, xi_fine, s_fine = build_model(K, X_train, tc)

    best_loss  = float('inf')
    best_model = None

    for i in range(fc['n_restarts']):
        restart_seed = None if seed is None else seed + i
        model = GMMIsotropic(
            K=K, xi=proto.xi.copy(), s=proto.s.copy(),
            kappa2=proto.kappa2.copy(),
        )
        # NOTE: n_iter here goes into **kwargs and is ignored — see KNOWN ISSUE.
        model.fit(X_train, n_iter=fc['n_iter'], seed=restart_seed)

        model.xi = xi_fine.copy()
        model.s  = s_fine.copy()
        model.q  = len(xi_fine)
        model.fit(X_train, n_iter=fc['n_iter_phase2'], warm_start=True, verbose=False)

        if model.final_loss_ < best_loss:
            best_loss  = model.final_loss_
            best_model = model

    true_sample_fn, true_predict_fn = make_true_fns(mu_true, m_true, sigma_true)
    true_params = {'mu': mu_true, 'm': m_true, 'sigma': sigma_true}

    metrics = evaluate_all_metrics(
        best_model, true_params,
        true_sample_fn, true_predict_fn,
        n_test=tc['n_test'], n_js=tc['n_js'],
        active_threshold=tc['active_threshold'],
        seed=seed,
    )

    if verbose:
        print(f"  Result (d={d}): "
              f"JS={metrics['JS']:.4f}  "
              f"TestLL={metrics['TestLL']:.2f}  "
              f"CRR={metrics['CRR']:.2f}")

    return metrics, best_model


# ─── Repeated experiment ──────────────────────────────────────────────────────

def run_repeated_experiment(
    mu_true: np.ndarray,
    m_true: np.ndarray,
    sigma_true: np.ndarray,
    n_runs: int = 10,
    **kwargs,
) -> tuple[dict, list[dict]]:
    """
    Repeat a single experiment n_runs times and aggregate (mean, std).

    Parameters
    ----------
    mu_true, m_true, sigma_true : true GMM parameters
    n_runs                      : number of independent repetitions
    **kwargs                    : forwarded to ``run_single_experiment``

    Returns
    -------
    summary     : dict {metric: (mean, std)}
    all_metrics : list of per-run metric dicts

    .. note::
        KNOWN ISSUE — the original code used ``kwargs.pop('seed', None)``
        *inside* the loop.  On the first iteration this permanently removes
        'seed' from kwargs, so iterations 2…n_runs silently received
        ``seed=None``.  In this version, seed is extracted once before the
        loop and each run uses  ``base_seed + run_index``.
    """
    kwargs.setdefault('verbose', False)
    base_seed   = kwargs.pop('seed', 0)
    all_metrics = []

    for run in range(n_runs):
        metrics, _ = run_single_experiment(
            mu_true, m_true, sigma_true,
            seed=base_seed + run,
            **kwargs,
        )
        all_metrics.append(metrics)
        print(f"    Run {run + 1}/{n_runs}: "
              f"JS={metrics['JS']:.4f}  "
              f"CRR={metrics['CRR']:.2f}  "
              f"K_active={metrics['K_active']}")

    metric_names = list(all_metrics[0].keys())
    summary = {
        name: (float(np.mean([m[name] for m in all_metrics])),
               float(np.std( [m[name] for m in all_metrics])))
        for name in metric_names
    }
    return summary, all_metrics


# ─── Comparison experiment (our model vs sklearn) ─────────────────────────────

def run_comparison_experiment(
    mu_true: np.ndarray,
    m_true: np.ndarray,
    sigma_true: np.ndarray,
    n_train: int = 1000,
    K_fit: int | None = None,
    n_runs: int = 10,
    fit_config: dict | None = None,
    test_config: dict | None = None,
    entropy_reg: float = 0.0,
    seed=None,
) -> tuple[dict, dict]:
    """
    Compare our GMM estimator against sklearn's EM (spherical covariance).

    Runs ``n_runs`` independent repetitions; returns mean ± std for each
    metric and each method.

    Parameters
    ----------
    mu_true, m_true, sigma_true : true GMM parameters
    n_train                     : training sample size per run
    K_fit                       : components to fit  (default: K_true)
    n_runs                      : independent repetitions
    fit_config                  : FitConfig subset
    test_config                 : TestConfig subset
    entropy_reg                 : entropy-regularisation strength
    seed                        : base random seed

    Returns
    -------
    summary_ours    : dict {metric: (mean, std)}
    summary_sklearn : dict {metric: (mean, std)}
    """
    rng    = np.random.default_rng(seed)
    K_true = len(mu_true)
    K_fit  = K_fit or K_true

    tc = {**_DEFAULT_TEST, **(test_config or {})}
    fc = {**_DEFAULT_FIT,  **(fit_config  or {})}

    _metrics = ['TestLL', 'JS', 'PD', 'CRR', 'K_active']
    res_ours = {k: [] for k in _metrics}
    res_sk   = {k: [] for k in _metrics}

    true_sample_fn, true_predict_fn = make_true_fns(mu_true, m_true, sigma_true)
    d = m_true.shape[1]

    for run in range(n_runs):
        run_seed       = int(rng.integers(1_000_000_000))
        X_train, _     = sample_gmm(n_train, mu_true, m_true, sigma_true, seed=run_seed)
        restart_rng    = np.random.default_rng(run_seed)

        # ── Our model ────────────────────────────────────────────────────────
        proto, xi_fine, s_fine = build_model(
            K_fit, X_train, tc, entropy_reg=entropy_reg
        )
        best_loss  = float('inf')
        best_model = None

        for _ in range(fc['n_restarts']):
            model = GMMIsotropic(
                K=K_fit,
                xi=proto.xi.copy(), s=proto.s.copy(),
                kappa2=proto.kappa2.copy(),
                entropy_reg=entropy_reg,
            )
            # NOTE: n_iter goes into **kwargs — see KNOWN ISSUE in module docstring.
            model.fit(X_train,
                      n_iter=fc['n_iter'],
                      seed=int(restart_rng.integers(1_000_000_000)),
                      verbose=False)
            model.xi = xi_fine.copy()
            model.s  = s_fine.copy()
            model.q  = len(xi_fine)
            model.fit(X_train, n_iter=fc['n_iter_phase2'], warm_start=True, verbose=False)

            if model.loss_history[-1] < best_loss:
                best_loss  = model.loss_history[-1]
                best_model = model

        m_ours = evaluate_all_metrics(
            best_model,
            {'mu': mu_true, 'm': m_true, 'sigma': sigma_true},
            true_sample_fn, true_predict_fn,
            n_test=tc['n_test'], n_js=tc['n_js'],
            seed=run_seed,
        )

        # ── Sklearn GMM (EM, spherical covariance) ───────────────────────────
        sk_model = SklearnGMM(
            n_components=K_fit, covariance_type='spherical',
            n_init=3, random_state=run_seed,
        )
        sk_model.fit(X_train)

        def sk_predict(X):     return np.exp(sk_model.score_samples(X))
        def sk_sample(n):      return sk_model.sample(n)[0]

        X_test_sk = true_sample_fn(tc['n_test'])
        tll_sk    = test_log_likelihood(sk_predict, X_test_sk)
        js_sk     = jensen_shannon_divergence(
            true_predict_fn, sk_predict, true_sample_fn, sk_sample,
            n_samples=tc['n_js'], seed=run_seed,
        )
        pd_sk, match_sk = parametric_distance(
            mu_true, m_true, sigma_true,
            sk_model.weights_, sk_model.means_,
            np.sqrt(sk_model.covariances_),
            D=d,
        )
        crr_sk = component_recovery_rate(
            mu_true, m_true, sigma_true,
            sk_model.weights_, sk_model.means_,
            np.sqrt(sk_model.covariances_),
            matching=match_sk,
        )
        m_sklearn = {
            'TestLL':   tll_sk,
            'JS':       js_sk,
            'PD':       pd_sk,
            'CRR':      crr_sk,
            'K_active': int(np.sum(sk_model.weights_ > tc['active_threshold'])),
        }

        for name in _metrics:
            res_ours[name].append(m_ours[name])
            res_sk[name].append(m_sklearn[name])

    def _agg(raw):
        return {k: (float(np.mean(v)), float(np.std(v))) for k, v in raw.items()}

    return _agg(res_ours), _agg(res_sk)


# ─── Visualisation ────────────────────────────────────────────────────────────

def plot_2d_result(
    X_train: np.ndarray,
    model: GMMIsotropic,
    mu_true: np.ndarray,
    m_true: np.ndarray,
    sigma_true: np.ndarray,
    title: str = '',
    ax=None,
):
    """
    Scatter plot with 2σ ellipses for true and estimated components.

    Parameters
    ----------
    X_train                     : (n, 2) training data
    model                       : fitted GMMIsotropic
    mu_true, m_true, sigma_true : true parameters
    title                       : axes title
    ax                          : matplotlib Axes (created if None)

    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(X_train[:, 0], X_train[:, 1],
               alpha=0.2, s=5, c='lightblue', label='Данные')

    # ── true components (red dashed) ─────────────────────────────────────────
    for k in range(len(mu_true)):
        ell = Ellipse(xy=m_true[k],
                      width=4 * sigma_true[k], height=4 * sigma_true[k],
                      edgecolor='red', facecolor='none',
                      linewidth=2, linestyle='--')
        ax.add_patch(ell)
        ax.scatter(*m_true[k], c='red', s=100, marker='*', zorder=5)

    # ── estimated components (blue solid) ────────────────────────────────────
    active_mask = model.mu > 1e-3
    max_weight  = model.mu[active_mask].max() if active_mask.any() else 1.0

    for k in range(model.K):
        if model.mu[k] < 1e-3:
            continue
        alpha_k = float(model.mu[k] / max_weight)
        ell = Ellipse(xy=model.m[k],
                      width=4 * model.sigma[k], height=4 * model.sigma[k],
                      edgecolor='blue', facecolor='none',
                      linewidth=2, alpha=alpha_k)
        ax.add_patch(ell)
        ax.scatter(*model.m[k], c='blue', s=80, marker='o', zorder=4, alpha=alpha_k)

    legend_elems = [
        mpatches.Patch(edgecolor='red',  facecolor='none',
                       linestyle='--', label='Истинные компоненты'),
        mpatches.Patch(edgecolor='blue', facecolor='none',
                       label='Оценённые компоненты'),
    ]
    ax.legend(handles=legend_elems, loc='upper right', fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('x₁');  ax.set_ylabel('x₂')
    ax.set_aspect('equal')
    return ax


def plot_loss_history(model: GMMIsotropic, ax=None):
    """
    Plot the training-loss curve (log scale).

    Parameters
    ----------
    model : fitted GMMIsotropic with loss_history populated
    ax    : matplotlib Axes (created if None)

    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.plot(model.loss_history, linewidth=1.5, color='steelblue')
    ax.set_xlabel('Outer iteration')
    ax.set_ylabel('Loss  L(θ, z)')
    ax.set_title('Training loss (alternating minimisation)')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    return ax


def print_comparison_table(
    summary_ours: dict,
    summary_sklearn: dict,
    title: str = '',
) -> None:
    """
    Print a comparison table in the format used in the paper.

    Parameters
    ----------
    summary_ours    : {metric: (mean, std)}  from ``run_comparison_experiment``
    summary_sklearn : {metric: (mean, std)}
    title           : table title line
    """
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    header = f"{'Метрика':<30} {'Наша GMM':>20} {'Sklearn GMM':>20}"
    print(header)
    print('-' * len(header))

    for metric in ['JS', 'TestLL', 'PD', 'CRR', 'K_active']:
        m_o, s_o = summary_ours.get(metric,   (float('nan'), float('nan')))
        m_s, s_s = summary_sklearn.get(metric, (float('nan'), float('nan')))
        print(f"{metric:<30} {m_o:>10.4f} ({s_o:.4f}) {m_s:>10.4f} ({s_s:.4f})")
