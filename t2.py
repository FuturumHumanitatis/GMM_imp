"""
tests.py — Full experimental suite for the GMM implementation report.

Sections produced
─────────────────
  3.1  2D experiments, true K            → graphics/3.1_2d/fig{1-5}.png
  3.2  Overparameterisation              → graphics/3.2_overparam/fig{6-8}.png
  3.3  High-D tables                     → console  (copy into LaTeX)
  3.4  Ablation study
         3.4.1 Initialization strategy   → graphics/3.4_ablation/fig9_init.png
         3.4.2 Multi-scale kernels       → graphics/3.4_ablation/fig10_multiscale.png
  3.5  Increasing-difficulty scaling
         3.5.1 Dimensionality            → graphics/3.5_scaling/fig11_dim.png
         3.5.2 Overlap (σ)              → graphics/3.5_scaling/fig12_sigma.png

Runtime on a modern laptop: ~25–40 min total.
Run individual sections for faster iteration.
"""

import os, time, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.mixture import GaussianMixture as SklearnGMM, BayesianGaussianMixture
from sklearn.cluster import KMeans

from data import make_experiment_setup, make_gmm_params_random, sample_gmm, make_true_fns
from experiments import (run_single_experiment, run_comparison_experiment,
                          plot_2d_result, print_comparison_table, build_model)
from model import GMMIsotropic
from metrics import (evaluate_all_metrics, test_log_likelihood,
                     jensen_shannon_divergence, parametric_distance,
                     component_recovery_rate)
from kernels import make_test_points_multiscale, generate_projection_matrix

warnings.filterwarnings('ignore')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'figure.dpi': 120})

# ─── output directories ───────────────────────────────────────────────────────
for _p in ['graphics/3.1_2d', 'graphics/3.2_overparam',
           'graphics/3.4_ablation', 'graphics/3.5_scaling']:
    os.makedirs(_p, exist_ok=True)

# ─── shared configs ───────────────────────────────────────────────────────────
FIT_CFG = dict(n_iter=200, n_iter_phase2=100, n_restarts=3, verbose=False)
TEST_CFG = dict(n_test=3000, n_js=10_000, active_threshold=1e-3, q=150)

N_ABL   = 5   # independent repetitions for each ablation cell
N_SCALE = 3   # independent repetitions for each scaling point


# ═══════════════════════════════════════════════════════════════════════════════
# §3.1  2D EXPERIMENTS — TRUE NUMBER OF COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════

def section_3_1_2d_experiments():
    print("\n" + "="*60)
    print("§3.1  2D Experiments (true K)")
    print("="*60)

    cases = [
        ('2d_3comp',           'fig1_3_comp.png'),
        ('2d_3comp_separated', 'fig2_3_comp_sep.png'),
        ('2d_5comp',           'fig3_5_comp.png'),
        ('2d_5comp_separated', 'fig4_5_comp_sep.png'),
        ('2d_10comp',          'fig5_10_comp.png'),
    ]

    for cfg_name, fname in cases:
        print(f"  {cfg_name}…", end='', flush=True)
        mu, m, sigma, meta = make_experiment_setup(cfg_name, seed=42)
        X_train, _ = sample_gmm(1000, mu, m, sigma, seed=42)

        metrics, model = run_single_experiment(
            mu, m, sigma, n_train=1000,
            fit_cfg=FIT_CFG, test_cfg=TEST_CFG,
            verbose=False, seed=42,
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        title = (f"K={meta['K_true']} components  |  "
                 f"$D_{{JS}}$={metrics['JS']:.4f}  "
                 f"TestLL={metrics['TestLL']:.2f}  "
                 f"$D_{{param}}$={metrics['PD']:.4f}  "
                 f"CRR={metrics['CRR']:.2f}  "
                 f"$K_{{active}}$={metrics['K_active']}")
        plot_2d_result(X_train, model, mu, m, sigma, title=title, ax=ax)
        plt.tight_layout()
        plt.savefig(f"graphics/3.1_2d/{fname}", bbox_inches='tight')
        plt.close()
        print(f"  JS={metrics['JS']:.4f}  CRR={metrics['CRR']:.2f}  K_active={metrics['K_active']}")


# ═══════════════════════════════════════════════════════════════════════════════
# §3.2  OVERPARAMETERISATION  (K_fit = 2 × K_true)
# ═══════════════════════════════════════════════════════════════════════════════

def section_3_2_overparameterized():
    print("\n" + "="*60)
    print("§3.2  Overparameterisation  (K_fit=10, K_true=5)")
    print("="*60)

    mu, m, sigma, _ = make_experiment_setup('2d_5comp', seed=42)
    X_train, _      = sample_gmm(1000, mu, m, sigma, seed=42)
    K_fit           = 10
    true_params     = {'mu': mu, 'm': m, 'sigma': sigma}
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)

    configs = [
        ('No penalization',         'zero',    0.0,  'fig6_no_pen.png'),
        (r'$\kappa$ penalization',  'default', 0.00,  'fig7_kappa_pen.png'),
        ('Entropy penalization',    'zero', 0.005,  'fig8_entropy_pen.png'),
    ]

    for label, k_strat, ent_reg, fname in configs:
        print(f"  {label}…", end='', flush=True)
        proto, xi_f, s_f = build_model(K_fit, X_train, TEST_CFG,
                                        kappa_strategy=k_strat, entropy_reg=ent_reg)
        model = GMMIsotropic(K=K_fit, xi=proto.xi.copy(), s=proto.s.copy(),
                             kappa2=proto.kappa2.copy(), entropy_reg=ent_reg)
        model.fit(X_train, n_iter=300, seed=42, verbose=False)
        model.xi = xi_f.copy(); model.s = s_f.copy(); model.q = len(xi_f)
        model.fit(X_train, n_iter=200, warm_start=True, verbose=False)

        met = evaluate_all_metrics(model, true_params, true_sample_fn, true_predict_fn,
                                    n_test=TEST_CFG['n_test'], n_js=TEST_CFG['n_js'], seed=42)

        fig, ax = plt.subplots(figsize=(7, 6))
        title = (f"{label}  |  "
                 f"$D_{{JS}}$={met['JS']:.4f}  TestLL={met['TestLL']:.2f}  "
                 f"$D_{{param}}$={met['PD']:.4f}  CRR={met['CRR']:.2f}  "
                 f"$K_{{active}}$={met['K_active']}")
        plot_2d_result(X_train, model, mu, m, sigma, title=title, ax=ax)
        plt.tight_layout()
        plt.savefig(f"graphics/3.2_overparam/{fname}", bbox_inches='tight')
        plt.close()
        print(f"  JS={met['JS']:.4f}  CRR={met['CRR']:.2f}  K_active={met['K_active']}")


# ═══════════════════════════════════════════════════════════════════════════════
# §3.3  HIGH-D TABLES
# ═══════════════════════════════════════════════════════════════════════════════

def section_3_3_tables():
    print("\n" + "="*60)
    print("§3.3  High-D Tables  (3 runs each, n_train=2000)")
    print("="*60)

    tables = [
        ('R2_2comp',           'Table 1 – 2 components in R^2'),
        ('R100_2comp',         'Table 2 – 2 components in R^100'),
        ('R10_10comp_sep',     'Table 3 – 10 well-separated components in R^10'),
        ('R64_10comp_overlap', 'Table 4 – 10 overlapping components in R^64'),
    ]

    for cfg_name, title in tables:
        mu, m, sigma, _ = make_experiment_setup(cfg_name, seed=42)
        res_ours, res_sk = run_comparison_experiment(
            mu, m, sigma,
            n_train=2000, n_runs=3, seed=42,
            fit_config=FIT_CFG, test_config=TEST_CFG,
        )
        print_comparison_table(res_ours, res_sk, title=title)

    # ── Table 5: 20 components fitted, K_true = 10 in R^10 ──────────────────
    print("\n" + "="*60)
    print("Table 5 – K_fit=20, K_true=10 in R^10: OurGMM(entropy) vs Bayesian GMM")
    print("="*60)

    mu, m, sigma, _ = make_experiment_setup('R10_10comp_sep', seed=42)
    K_fit   = 20
    X_train, _ = sample_gmm(2000, mu, m, sigma, seed=42)
    true_params = {'mu': mu, 'm': m, 'sigma': sigma}
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)

    # Our model (entropy reg)
    proto, xi_f, s_f = build_model(K_fit, X_train, TEST_CFG,
                                    kappa_strategy='default', entropy_reg=0.005)
    our = GMMIsotropic(K=K_fit, xi=proto.xi.copy(), s=proto.s.copy(),
                       kappa2=proto.kappa2.copy(), entropy_reg=0.005)
    our.fit(X_train, n_iter=300, seed=42, verbose=False)
    our.xi = xi_f.copy(); our.s = s_f.copy(); our.q = len(xi_f)
    our.fit(X_train, n_iter=200, warm_start=True, verbose=False)
    met_our = evaluate_all_metrics(our, true_params, true_sample_fn, true_predict_fn, seed=42,
                                    n_test=TEST_CFG['n_test'], n_js=TEST_CFG['n_js'])

    # Bayesian GMM (sklearn)
    bgmm = BayesianGaussianMixture(n_components=K_fit, covariance_type='spherical',
                                    weight_concentration_prior=0.01, random_state=42)
    bgmm.fit(X_train)

    X_test_bgmm = true_sample_fn(TEST_CFG['n_test'])
    tll_b = test_log_likelihood(lambda X: np.exp(bgmm.score_samples(X)), X_test_bgmm)

    X_true_js  = true_sample_fn(TEST_CFG['n_js'])
    p_true_js  = np.clip(true_predict_fn(X_true_js), 1e-300, None)
    p_b_t      = np.clip(np.exp(bgmm.score_samples(X_true_js)), 1e-300, None)
    m_t        = 0.5 * (p_true_js + p_b_t)
    term1      = np.mean(np.log(p_true_js) - np.log(m_t))
    X_b_js     = bgmm.sample(TEST_CFG['n_js'])[0]
    p_b_b      = np.clip(np.exp(bgmm.score_samples(X_b_js)), 1e-300, None)
    p_true_b   = np.clip(true_predict_fn(X_b_js), 1e-300, None)
    m_b        = 0.5 * (p_true_b + p_b_b)
    term2      = np.mean(np.log(p_b_b) - np.log(m_b))
    js_b       = float(max(0.5 * term1 + 0.5 * term2, 0.0))

    pd_b, match_b = parametric_distance(mu, m, sigma, bgmm.weights_, bgmm.means_,
                                         np.sqrt(bgmm.covariances_), D=10)
    crr_b = component_recovery_rate(mu, m, sigma, bgmm.weights_, bgmm.means_,
                                     np.sqrt(bgmm.covariances_), matching=match_b)
    kact_b = int(np.sum(bgmm.weights_ > 1e-3))

    met_bgmm = dict(JS=js_b, TestLL=tll_b, PD=pd_b, CRR=crr_b, K_active=kact_b)

    print(f"\n{'Metric':<28} {'OurGMM (entropy)':>22} {'Sklearn Bayesian':>22}")
    print("─" * 74)
    for k in ['JS', 'TestLL', 'PD', 'CRR', 'K_active']:
        print(f"{k:<28} {met_our[k]:>22.4f} {met_bgmm[k]:>22.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# §3.4  ABLATION STUDY
# ═══════════════════════════════════════════════════════════════════════════════

# --- ДОБАВЬ В t2.py в блок Ablation Study ---

def ablation_directional():
    """
    Эксперимент: как направленные ядра (Directional Kernels) спасают
    сходимость в плохих условиях (тяжелая инициализация, R^10).
    """
    print("\n  [3.4.3] Directional Kernels ablation (L random projections)…")

    from data import make_gmm_params_random
    # Создаем 10 компонент в R^15 (высокая размерность для изотропного ядра)
    mu, m, sigma = make_gmm_params_random(K=10, d=15, separation=3.0, seed=42)
    K = len(mu); d = m.shape[1]
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
    true_params = {'mu': mu, 'm': m, 'sigma': sigma}

    configs = {
        'Base Isotropic (L=0)': 0,
        'Directional (L=5)': 5,
    }
    
    results = {name: {'JS': [], 'CRR':[]} for name in configs}

    for run in range(N_ABL):
        X_train, _ = sample_gmm(1500, mu, m, sigma, seed=run)
        
        # Получаем базовые тестовые функции (как обычно)
        xi, s = make_test_points_multiscale(X_train, q=150, scale_multipliers=[0.3, 1.0, 3.0], seed=42)
        kappa2 = np.zeros(K)

        for name, L_val in configs.items():
            # Намеренно делаем грубую инициализацию (центры KMeans, но ГЛОБАЛЬНАЯ дисперсия)
            km = KMeans(n_clusters=K, init='k-means++', n_init=1, random_state=run)
            centers = km.fit(X_train).cluster_centers_.copy()

            # Указываем параметр L_val в модели
            model = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy(), kappa2=kappa2.copy(), L=L_val)
            model.m = centers.copy()
            model.mu = np.ones(K) / K
            model.sigma = np.full(K, np.std(X_train) * 0.8) # Специально делаем дисперсию плохой

            # Запускаем короткий фит (чтобы увидеть разницу в скорости сходимости)
            model.fit(X_train, n_outer=5, n_inner=40, warm_start=True, verbose=False, seed=run)

            met = evaluate_all_metrics(model, true_params, true_sample_fn, true_predict_fn, n_test=2000, n_js=5000, seed=run)
            results[name]['JS'].append(met['JS'])
            results[name]['CRR'].append(met['CRR'])

    print(f"\n    {'Настройка':<25} {'JS Divergence':>15} {'CRR (Recovery)':>15}")
    print("    " + "-" * 57)
    for n in configs:
        js_mean = np.mean(results[n]['JS'])
        crr_mean = np.mean(results[n]['CRR'])
        print(f"    {n:<25} {js_mean:>15.4f} {crr_mean:>15.3f}")

# Не забудь добавить вызов ablation_directional() внутри функции section_3_4_ablation()

# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_xi_s_kappa(X_train, K, q=150, scales=None, seed=42):
    """Build test functions and kappa vector (independent of init strategy)."""
    if scales is None:
        scales = [0.3, 1.0, 3.0]
    xi, s = make_test_points_multiscale(X_train, q=q, scale_multipliers=scales, seed=seed)
    kappa2 = np.arange(1, K + 1, dtype=float) * 0.01
    return xi, s, kappa2


def _fit_with_centers_sigma(X_train, K, xi, s, kappa2, centers,
                             sigma_mode, n_iter=200, n_iter2=100,
                             use_aniso=False, seed=42):
    """
    Fit GMMIsotropic from a custom (centers, sigma_mode) initialisation.

    sigma_mode : 'global'       – σ_k = 0.5·std(X)  for all k  (naive)
                 'intracluster' – σ_k = intra-cluster std from KMeans labels
    use_aniso  : if True and d≥10, attach a random projector P
    """
    d = X_train.shape[1]
    P = None; rho = 1.0
    if use_aniso and d >= 10:
        r = max(5, int(np.sqrt(d)))
        if r < d:
            P = generate_projection_matrix(d, r, seed=seed)
            rho = 0.1

    model = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy(), kappa2=kappa2.copy(),
                         P=P, rho=rho)
    model.m  = centers.copy()
    model.mu = np.ones(K) / K

    if sigma_mode == 'global':
        model.sigma = np.full(K, np.std(X_train) * 0.5 + 1e-3)
    else:                                             # intracluster
        dists  = np.sum((X_train[:, None, :] - centers[None, :, :])**2, axis=2)
        labels = dists.argmin(axis=1)
        model.sigma = np.zeros(K)
        for k in range(K):
            mask = (labels == k)
            if mask.sum() > 1:
                model.sigma[k] = float(np.sqrt(np.var(X_train[mask], axis=0).mean())) + 1e-3
            else:
                model.sigma[k] = float(np.std(X_train)) * 0.1 + 1e-3

    # warm_start=True → skips _init_params because model.m is already set
    model.fit(X_train, n_iter=n_iter,  warm_start=True, verbose=False)
    if n_iter2 > 0:
        model.fit(X_train, n_iter=n_iter2, warm_start=True, verbose=False)
    return model


# ── 3.4.1  Initialisation strategy ───────────────────────────────────────────

def ablation_initialization():
    """
    Compare three initialisation strategies on R^10, K=10 (well-separated):
        A) Random centres from data + global σ
        B) KMeans++ centres         + global σ
        C) KMeans++ centres         + intra-cluster σ  ← our full method
    """
    print("\n  [3.4.1] Initialisation strategy ablation…")

    mu, m, sigma, _ = make_experiment_setup('R10_10comp_sep', seed=42)
    K = len(mu); d = m.shape[1]
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
    true_params = {'mu': mu, 'm': m, 'sigma': sigma}

    strategies = {
        'Random\n+ global σ':          ('random',  'global'),
        'KMeans++\n+ global σ':        ('kmeans',  'global'),
        'KMeans++\n+ intra-cluster σ': ('kmeans',  'intracluster'),
    }
    results = {name: {'JS': [], 'CRR': []} for name in strategies}

    for run in range(N_ABL):
        rng = np.random.default_rng(run)
        X_train, _ = sample_gmm(1000, mu, m, sigma, seed=run)
        xi, s, kappa2 = _build_xi_s_kappa(X_train, K, q=150, seed=42)

        for name, (center_mode, sigma_mode) in strategies.items():
            if center_mode == 'random':
                idx     = rng.choice(len(X_train), K, replace=False)
                centers = X_train[idx].copy()
            else:
                km      = KMeans(n_clusters=K, init='k-means++', n_init=1, random_state=run)
                centers = km.fit(X_train).cluster_centers_.copy()

            model = _fit_with_centers_sigma(X_train, K, xi, s, kappa2,
                                             centers, sigma_mode,
                                             n_iter=200, n_iter2=100,
                                             use_aniso=True, seed=run)
            met = evaluate_all_metrics(model, true_params,
                                        true_sample_fn, true_predict_fn,
                                        n_test=2000, n_js=5000, seed=run)
            results[name]['JS'].append(met['JS'])
            results[name]['CRR'].append(met['CRR'])

    # ── plot ──────────────────────────────────────────────────────────────────
    names  = list(strategies.keys())
    colors = ['#e74c3c', '#f39c12', '#2ecc71']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, ylabel in zip(axes,
                                    ['JS', 'CRR'],
                                    ['Jensen–Shannon divergence', 'Component recovery rate']):
        means = [np.mean(results[n][metric]) for n in names]
        stds  = [np.std(results[n][metric])  for n in names]
        x     = np.arange(len(names))
        bars  = ax.bar(x, means, yerr=stds, capsize=7, color=colors,
                       alpha=0.85, edgecolor='black', linewidth=0.8,
                       width=0.52, error_kw=dict(lw=1.5, ecolor='#333'))
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(ylabel, fontsize=11, pad=6)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + (0.001 if metric == 'CRR' else 0.0005),
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.suptitle(
        'Ablation: Initialisation Strategy\n'
        r'(10 components, $d=10$, 5 independent runs)',
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig('graphics/3.4_ablation/fig9_init_ablation.png', bbox_inches='tight')
    plt.close()
    print("    → graphics/3.4_ablation/fig9_init_ablation.png")

    for n in names:
        tag = n.replace('\n', ' ')
        print(f"    {tag:<38}  "
              f"JS={np.mean(results[n]['JS']):.4f}±{np.std(results[n]['JS']):.4f}  "
              f"CRR={np.mean(results[n]['CRR']):.3f}±{np.std(results[n]['CRR']):.3f}")


# ── 3.4.2  Multi-scale test functions ────────────────────────────────────────

def ablation_multiscale():
    """
    Compare four bandwidth configurations on 2D, K=5:
        • Fine    only  (×0.3)
        • Medium  only  (×1.0)
        • Coarse  only  (×3.0)
        • Multi-scale   (×0.3, ×1.0, ×3.0)  ← our method
    """
    print("\n  [3.4.2] Multi-scale test-function ablation…")

    mu, m, sigma, _ = make_experiment_setup('2d_5comp', seed=42)
    K = len(mu)
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
    true_params = {'mu': mu, 'm': m, 'sigma': sigma}

    scale_configs = {
        'Fine\n(0.3×)':         [0.3],
        'Medium\n(1.0×)':       [1.0],
        'Coarse\n(3.0×)':       [3.0],
        'Multi-scale\n(all 3)': [0.3, 1.0, 3.0],
    }
    results = {name: {'JS': [], 'CRR': []} for name in scale_configs}

    for run in range(N_ABL):
        X_train, _ = sample_gmm(1000, mu, m, sigma, seed=run)

        for name, scales in scale_configs.items():
            xi, s = make_test_points_multiscale(X_train, q=150,
                                                 scale_multipliers=scales, seed=42)
            kappa2 = np.arange(1, K + 1, dtype=float) * 0.01
            model  = GMMIsotropic(K=K, xi=xi, s=s, kappa2=kappa2)
            model.fit(X_train, n_iter=250, seed=run, verbose=False)

            met = evaluate_all_metrics(model, true_params,
                                        true_sample_fn, true_predict_fn,
                                        n_test=2000, n_js=5000, seed=run)
            results[name]['JS'].append(met['JS'])
            results[name]['CRR'].append(met['CRR'])

    # ── plot ──────────────────────────────────────────────────────────────────
    names  = list(scale_configs.keys())
    colors = ['#3498db', '#9b59b6', '#e67e22', '#27ae60']

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, ylabel in zip(axes,
                                    ['JS', 'CRR'],
                                    ['Jensen–Shannon divergence', 'Component recovery rate']):
        means = [np.mean(results[n][metric]) for n in names]
        stds  = [np.std(results[n][metric])  for n in names]
        x     = np.arange(len(names))
        bars  = ax.bar(x, means, yerr=stds, capsize=7, color=colors,
                       alpha=0.85, edgecolor='black', linewidth=0.8,
                       width=0.52, error_kw=dict(lw=1.5, ecolor='#333'))
        # highlight multi-scale bar with bold edge
        bars[-1].set_edgecolor('#c0392b')
        bars[-1].set_linewidth(2.5)

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(ylabel, fontsize=11, pad=6)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + (0.001 if metric == 'CRR' else 0.0001),
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # legend for multi-scale highlight
    handles = [mpatches.Patch(facecolor='#27ae60', edgecolor='#c0392b',
                               linewidth=2.5, label='Multi-scale (our method)')]
    axes[0].legend(handles=handles, fontsize=9, loc='upper right')

    fig.suptitle(
        'Ablation: Bandwidth / Scale Configuration\n'
        r'(5 components, $d=2$, 5 independent runs)',
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig('graphics/3.4_ablation/fig10_multiscale_ablation.png', bbox_inches='tight')
    plt.close()
    print("    → graphics/3.4_ablation/fig10_multiscale_ablation.png")

    for n in names:
        tag = n.replace('\n', ' ')
        print(f"    {tag:<32}  "
              f"JS={np.mean(results[n]['JS']):.5f}±{np.std(results[n]['JS']):.5f}  "
              f"CRR={np.mean(results[n]['CRR']):.3f}±{np.std(results[n]['CRR']):.3f}")


def section_3_4_ablation():
    print("\n" + "="*60)
    print("§3.4  Ablation Study")
    print("="*60)
    ablation_directional()
    ablation_initialization()
    ablation_multiscale()


# ═══════════════════════════════════════════════════════════════════════════════
# §3.5  INCREASING-DIFFICULTY SCALING EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════

def _run_three_way(mu_true, m_true, sigma_true, n_train, n_runs, q, seed):
    """
    Run N_SCALE repetitions with three estimators:
        (1) OurGMM – isotropic kernel   (P=None)
        (2) OurGMM – anisotropic kernel (P set for d≥10)
        (3) Sklearn EM (spherical)

    Returns three dicts  {metric: (mean, std)}  for JS, TestLL, CRR.
    """
    rng        = np.random.default_rng(seed)
    K          = len(mu_true)
    d          = m_true.shape[1]
    true_s_fn, true_p_fn = make_true_fns(mu_true, m_true, sigma_true)
    tp         = {'mu': mu_true, 'm': m_true, 'sigma': sigma_true}

    # pre-build projector for anisotropic variant
    P_aniso = None; rho_aniso = 1.0
    if d >= 10:
        r = max(5, int(np.sqrt(d)))
        if r < d:
            P_aniso   = generate_projection_matrix(d, r, seed=42)
            rho_aniso = 0.1

    raw = {'iso': {'JS': [], 'TestLL': [], 'CRR': []},
           'aniso': {'JS': [], 'TestLL': [], 'CRR': []},
           'sk':    {'JS': [], 'TestLL': [], 'CRR': []}}

    for run in range(n_runs):
        run_seed          = int(rng.integers(1_000_000))
        X_train, _        = sample_gmm(n_train, mu_true, m_true, sigma_true, seed=run_seed)
        xi_ms, s_ms       = make_test_points_multiscale(X_train, q=q,
                                                         scale_multipliers=[0.3, 1.0, 3.0],
                                                         seed=42)
        kappa2 = np.zeros(K)   # no κ-penalty for high-d

        # helper: fit + eval
        def _fe(P, rho):
            mdl = GMMIsotropic(K=K, xi=xi_ms.copy(), s=s_ms.copy(),
                               kappa2=kappa2.copy(), P=P, rho=rho)
            mdl.fit(X_train, n_iter=200, seed=run_seed, verbose=False)
            return evaluate_all_metrics(mdl, tp, true_s_fn, true_p_fn,
                                         n_test=3000, n_js=8000, seed=run_seed)

        m_iso   = _fe(None, 1.0)
        m_aniso = _fe(P_aniso, rho_aniso)

        # ── sklearn ──────────────────────────────────────────────────────────
        sk = SklearnGMM(n_components=K, covariance_type='spherical',
                        n_init=3, random_state=run_seed)
        sk.fit(X_train)

        X_te     = true_s_fn(3000)
        tll_sk   = float(np.mean(sk.score_samples(X_te)))

        n_js     = 8000
        Xt_js    = true_s_fn(n_js)
        pt       = np.clip(true_p_fn(Xt_js),           1e-300, None)
        pb_t     = np.clip(np.exp(sk.score_samples(Xt_js)), 1e-300, None)
        t1       = np.mean(np.log(pt) - np.log(0.5*(pt + pb_t)))
        Xb_js    = sk.sample(n_js)[0]
        pb_b     = np.clip(np.exp(sk.score_samples(Xb_js)), 1e-300, None)
        pt_b     = np.clip(true_p_fn(Xb_js),           1e-300, None)
        t2       = np.mean(np.log(pb_b) - np.log(0.5*(pt_b + pb_b)))
        js_sk    = float(max(0.5*t1 + 0.5*t2, 0.0))

        pd_v, mtch = parametric_distance(mu_true, m_true, sigma_true,
                                          sk.weights_, sk.means_,
                                          np.sqrt(sk.covariances_), D=d)
        crr_sk   = component_recovery_rate(mu_true, m_true, sigma_true,
                                            sk.weights_, sk.means_,
                                            np.sqrt(sk.covariances_), matching=mtch)

        for key, val in [('JS', js_sk), ('TestLL', tll_sk), ('CRR', crr_sk)]:
            raw['sk'][key].append(val)
        for key in ('JS', 'TestLL', 'CRR'):
            raw['iso'][key].append(m_iso[key])
            raw['aniso'][key].append(m_aniso[key])

    def _agg(d): return {k: (float(np.mean(v)), float(np.std(v))) for k, v in d.items()}
    return _agg(raw['iso']), _agg(raw['aniso']), _agg(raw['sk'])


def _plot_scaling(res_iso, res_aniso, res_sk,
                  x_vals, xlabel, title, outpath, xlog=False):
    """3-panel plot: JS / TestLL / CRR  for three methods."""
    panels = [('JS', 'Jensen–Shannon divergence'),
              ('TestLL', 'Test log-likelihood'),
              ('CRR',   'Component recovery rate')]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (key, label) in zip(axes, panels):
        for data, color, marker, name in [
            (res_iso,   '#e74c3c', 'o', 'OurGMM (isotropic)'),
            (res_aniso, '#f39c12', 's', 'OurGMM (anisotropic)'),
            (res_sk,    '#2ecc71', '^', 'SklearnGMM (EM)'),
        ]:
            means = [data[x][key][0] for x in x_vals]
            stds  = [data[x][key][1] for x in x_vals]
            ax.errorbar(x_vals, means, yerr=stds, fmt=f'{marker}-',
                        label=name, capsize=5, linewidth=2,
                        markersize=7, color=color, alpha=0.9)
        if xlog:
            ax.set_xscale('log')
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(key,    fontsize=11)
        ax.set_title(label,   fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, framealpha=0.85)

    fig.suptitle(title, fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches='tight')
    plt.close()


def section_3_5_scaling():
    print("\n" + "="*60)
    print("§3.5  Scaling Experiments")
    print("="*60)

    scale_q = 120   # fewer test points for speed in high-d

    # ── 3.5.1  Dimensionality ─────────────────────────────────────────────────
    dims = [2, 10, 20, 50, 100]
    iso_d, aniso_d, sk_d = {}, {}, {}

    print("  Dimensionality scaling…")
    for d_val in dims:
        print(f"    d={d_val}…", end='', flush=True)
        mu, m, sigma = make_gmm_params_random(K=5, d=d_val, separation=3.0, seed=42)
        r_iso, r_aniso, r_sk = _run_three_way(mu, m, sigma,
                                               n_train=1500, n_runs=N_SCALE,
                                               q=scale_q, seed=42)
        iso_d[d_val] = r_iso; aniso_d[d_val] = r_aniso; sk_d[d_val] = r_sk
        print(f"  CRR iso={r_iso['CRR'][0]:.2f} aniso={r_aniso['CRR'][0]:.2f} "
              f"sk={r_sk['CRR'][0]:.2f}")

    _plot_scaling(iso_d, aniso_d, sk_d,
                  dims, 'Dimensionality $d$',
                  r'Scaling with Dimensionality  ($K=5$, sep=3, $n=1500$)',
                  'graphics/3.5_scaling/fig11_dimensionality.png')
    print("  → graphics/3.5_scaling/fig11_dimensionality.png")

    # ── 3.5.2  Overlap (σ) ───────────────────────────────────────────────────
    sigmas = [0.1, 0.5, 1.0, 2.0, 5.0]
    iso_s, aniso_s, sk_s = {}, {}, {}

    print("\n  Overlap (σ) scaling…")
    for s_val in sigmas:
        print(f"    σ={s_val}…", end='', flush=True)
        mu, m, sigma = make_gmm_params_random(K=5, d=10, separation=3.0,
                                               sigma_range=(s_val, s_val), seed=42)
        r_iso, r_aniso, r_sk = _run_three_way(mu, m, sigma,
                                               n_train=1500, n_runs=N_SCALE,
                                               q=scale_q, seed=42)
        iso_s[s_val] = r_iso; aniso_s[s_val] = r_aniso; sk_s[s_val] = r_sk
        print(f"  CRR iso={r_iso['CRR'][0]:.2f} aniso={r_aniso['CRR'][0]:.2f} "
              f"sk={r_sk['CRR'][0]:.2f}")

    _plot_scaling(iso_s, aniso_s, sk_s,
                  sigmas, r'Bandwidth $\sigma$',
                  r'Scaling with Component Overlap  ($K=5$, $d=10$, $n=1500$)',
                  'graphics/3.5_scaling/fig12_sigma.png', xlog=True)
    print("  → graphics/3.5_scaling/fig12_sigma.png")


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    t0 = time.time()

    section_3_1_2d_experiments()
    section_3_2_overparameterized()
    section_3_3_tables()
    section_3_4_ablation()
    section_3_5_scaling()

    elapsed = (time.time() - t0) / 60
    print(f"\n{'='*60}")
    print(f"All experiments done in {elapsed:.1f} min.")
    print("Figures in graphics/   — paste table numbers into LaTeX.")
    print("="*60)


    