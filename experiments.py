"""
experiments.py — Запуск экспериментов и визуализация результатов.

Структура экспериментов (по мотивам gaussian_mixture2.pdf):
    1. run_single_experiment  — один запуск с полным набором метрик
    2. run_repeated_experiment — многократные запуски → среднее ± std
    3. run_comparison_experiment — сравнение нашей модели со sklearn GMM
    4. run_scaling_experiment — зависимость метрик от параметра (d, σ, n и т.д.)

Визуализация:
    plot_2d_result      — scatter + эллипсы компонент для d=2
    plot_loss_history   — кривая потерь
    plot_scaling_results — графики для scaling экспериментов
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture as SklearnGMM

from data import sample_gmm, density_gmm, make_true_fns
from kernels import make_test_points_data_dependent, make_test_points_grid, make_test_points_random
from model import GMMIsotropic
from metrics import evaluate_all_metrics


import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture as SklearnGMM

from data import sample_gmm, density_gmm, make_true_fns
from kernels import make_test_points_random
from model import GMMIsotropic
from metrics import evaluate_all_metrics

# =============================================================================
# 1. ОБНОВЛЕННАЯ КОНФИГУРАЦИЯ
# =============================================================================

DEFAULT_FIT_CONFIG = dict(
    n_iter=250,        
    n_iter_phase2=150, 
    n_restarts=3,      # KMeans делает инициализацию стабильной, 3-х попыток хватит
    verbose=False,
)

DEFAULT_TEST_CONFIG = dict(
    n_test=5_000,      
    n_js=20_000,       
    active_threshold=1e-3,
    q=200
)

from kernels import make_test_points_multiscale, generate_projection_matrix

def build_model(K_fit, X_train, config, kappa_strategy='zero', entropy_reg=0.0):
    d = X_train.shape[1]
    
    if kappa_strategy == 'zero':
        kappa2 = np.zeros(K_fit)
    elif kappa_strategy == 'default':
        kappa2 = np.arange(1, K_fit + 1, dtype=float) * 0.01
    else:
        raise ValueError(f"Неизвестная стратегия kappa: {kappa_strategy}")

    q = config.get('q', 200)
    
    # ПРИМЕНЯЕМ ИДЕЮ 2: Мультимасштабные тест-функции (3 масштаба вместо 1)
    scales = config.get('scales',[0.3, 1.0, 3.0])
    xi, s = make_test_points_multiscale(X_train, q=q, scale_multipliers=scales, seed=42)
    
    # Так как мы используем сразу три масштаба, разделение на Phase1 / Phase2
    # больше не требуется. Мы можем возвращать одни и те же точки для обеих (если они остались в пайплайне).
    xi_fine, s_fine = xi, s

    # ПРИМЕНЯЕМ ИДЕЮ 1: Анизотропные проекции для High-D
    P = None
    rho = 1.0
    if d >= 10:
        # Ранг проекции: корень из размерности или минимум 5 (настраиваемая эвристика)
        r_proj = max(5, int(np.sqrt(d)))
        if r_proj < d: # Применяем проекцию только если она реально снижает размерность
            P = generate_projection_matrix(d, r_proj, seed=42)
            rho = config.get('rho', 0.1) # Сжимаем влияние ортогонального шума в 10 раз

    model = GMMIsotropic(K=K_fit, xi=xi, s=s, kappa2=kappa2, entropy_reg=entropy_reg, P=P, rho=rho)
    
    return model, xi_fine, s_fine


def run_single_experiment(mu_true, m_true, sigma_true, n_train=1000, 
                          fit_cfg=None, test_cfg=None, verbose=True, seed=None):
    if fit_cfg is None: fit_cfg = DEFAULT_FIT_CONFIG.copy()
    if test_cfg is None: test_cfg = DEFAULT_TEST_CONFIG.copy()
    
    rng = np.random.default_rng(seed)
    K, d = len(mu_true), m_true.shape[1]
    
    X_train, _ = sample_gmm(n_train, mu_true, m_true, sigma_true, seed=seed)
    model_proto, xi_fine, s_fine = build_model(K, X_train, test_cfg)
    
    best_loss = np.inf
    best_model = None
    
    for i in range(fit_cfg['n_restarts']):
        model = GMMIsotropic(K=K, xi=model_proto.xi.copy(), s=model_proto.s.copy(),
                             kappa2=model_proto.kappa2.copy())
                             
        model.fit(X_train, n_iter=fit_cfg.get('n_iter', 250), seed=seed if seed is None else seed + i)
        
        # Phase 2 refinement
        model.xi = xi_fine.copy(); model.s = s_fine.copy(); model.q = len(xi_fine)
        model.fit(X_train, n_iter=fit_cfg.get('n_iter_phase2', 150), warm_start=True, verbose=False)
        
        if hasattr(model, 'final_loss_') and model.final_loss_ < best_loss:
            best_loss = model.final_loss_
            best_model = model
        elif best_model is None:
            best_model = model

    true_sample_fn, true_predict_fn = make_true_fns(mu_true, m_true, sigma_true)
    true_params = {'mu': mu_true, 'm': m_true, 'sigma': sigma_true}
    
    metrics = evaluate_all_metrics(
        best_model, true_params, true_sample_fn, true_predict_fn,
        n_test=test_cfg['n_test'], n_js=test_cfg['n_js'], active_threshold=test_cfg['active_threshold'], seed=seed
    )
    
    if verbose:
        print(f"Result (d={d}): JS={metrics['JS']:.4f}, TestLL={metrics['TestLL']:.2f}, CRR={metrics['CRR']:.2f}")
        
    return metrics, best_model


# =============================================================================
# МНОГОКРАТНЫЕ ПРОГОНЫ (среднее ± std)
# =============================================================================

def run_repeated_experiment(
    mu_true, m_true, sigma_true,
    n_runs=10,
    **kwargs,
):
    """
    Повторяет эксперимент n_runs раз, возвращает среднее и стд по метрикам.

    Параметры:
        mu_true, m_true, sigma_true : истинные параметры
        n_runs  : количество прогонов
        **kwargs: аргументы для run_single_experiment

    Возвращает:
        summary : dict {metric_name: (mean, std)}
        all_metrics : список dict — метрики по каждому прогону
    """
    all_metrics = []
    kwargs.setdefault('verbose', False)

    for run in range(n_runs):
        seed = kwargs.pop('seed', None)
        seed = (seed or 0) + run  # разные seed для каждого прогона
        metrics, _ = run_single_experiment(
            mu_true, m_true, sigma_true, seed=seed, **kwargs
        )
        all_metrics.append(metrics)
        print(f"  Прогон {run+1}/{n_runs}: JS={metrics['JS']:.4f}, "
              f"CRR={metrics['CRR']:.2f}, K_active={metrics['K_active']}")

    # Агрегируем
    metric_names = list(all_metrics[0].keys())
    summary = {}
    for name in metric_names:
        vals = [m[name] for m in all_metrics]
        summary[name] = (float(np.mean(vals)), float(np.std(vals)))

    return summary, all_metrics


# =============================================================================
# СРАВНЕНИЕ СО SKLEARN GMM
# =============================================================================

def run_comparison_experiment(
    mu_true, m_true, sigma_true, n_train=1000, K_fit=None, n_runs=10, fit_config=None,
    test_config=None, entropy_reg=0.0, seed=None,
):
    rng = np.random.default_rng(seed)
    K_true = len(mu_true)
    K_fit = K_fit or K_true

    tc = {**DEFAULT_TEST_CONFIG, **(test_config or {})}
    fc = {**DEFAULT_FIT_CONFIG, **(fit_config or {})}

    results_ours = {name: [] for name in['TestLL', 'JS', 'PD', 'CRR', 'K_active']}
    results_sklearn = {name: [] for name in ['TestLL', 'JS', 'PD', 'CRR', 'K_active']}

    true_sample_fn, true_predict_fn = make_true_fns(mu_true, m_true, sigma_true)

    for run in range(n_runs):
        run_seed = int(rng.integers(1e9))
        X_train, _ = sample_gmm(n_train, mu_true, m_true, sigma_true, seed=run_seed)

        # --- Наша модель ---
        model_proto, xi_fine, s_fine = build_model(K_fit, X_train, tc, entropy_reg=entropy_reg)
        xi_coarse, s_coarse = model_proto.xi, model_proto.s
        n_iter1    = fc.get('n_iter', 250)
        n_iter2    = fc.get('n_iter_phase2', 150)
        n_restarts = fc.get('n_restarts', 3)

        best_loss = np.inf; best_model = None
        restart_rng = np.random.default_rng(run_seed)
        
        for r in range(n_restarts):
            model = GMMIsotropic(K=K_fit, xi=xi_coarse.copy(), s=s_coarse.copy(),
                                 kappa2=model_proto.kappa2.copy(), entropy_reg=entropy_reg)
            model.fit(X_train, n_iter=n_iter1, seed=int(restart_rng.integers(1e9)), verbose=False)
            model.xi = xi_fine.copy(); model.s = s_fine.copy(); model.q = len(xi_fine)
            model.fit(X_train, n_iter=n_iter2, warm_start=True, verbose=False)
            
            if model.loss_history[-1] < best_loss:
                best_loss = model.loss_history[-1]
                best_model = model

        m_ours = evaluate_all_metrics(
            best_model, {'mu': mu_true, 'm': m_true, 'sigma': sigma_true},
            true_sample_fn, true_predict_fn, n_test=tc['n_test'], n_js=tc['n_js'], seed=run_seed,
        )

        # --- Sklearn GMM ---
        sklearn_model = SklearnGMM(n_components=K_fit, covariance_type='spherical', n_init=3, random_state=run_seed)
        sklearn_model.fit(X_train)

        def sklearn_predict_fn(X): return np.exp(sklearn_model.score_samples(X))
        def sklearn_sample_fn(n): return sklearn_model.sample(n)[0]

        from metrics import (
            test_log_likelihood, jensen_shannon_divergence,
            parametric_distance, component_recovery_rate
        )
        
        X_test = true_sample_fn(tc['n_test'])
        tll = test_log_likelihood(sklearn_predict_fn, X_test)
        js  = jensen_shannon_divergence(
            true_predict_fn, sklearn_predict_fn, true_sample_fn, sklearn_sample_fn,
            n_samples=tc['n_js'], seed=run_seed,
        )
        pd, matching = parametric_distance(
            mu_true, m_true, sigma_true, sklearn_model.weights_, sklearn_model.means_,
            np.sqrt(sklearn_model.covariances_), D=m_true.shape[1],
        )
        crr = component_recovery_rate(
            mu_true, m_true, sigma_true, sklearn_model.weights_, sklearn_model.means_,
            np.sqrt(sklearn_model.covariances_), matching=matching,
        )
        m_sklearn = {'TestLL': tll, 'JS': js, 'PD': pd, 'CRR': crr, 'K_active': K_fit}

        for name in results_ours:
            results_ours[name].append(m_ours[name])
            results_sklearn[name].append(m_sklearn[name])

    summary_ours = {k: (float(np.mean(v)), float(np.std(v))) for k, v in results_ours.items()}
    summary_sk   = {k: (float(np.mean(v)), float(np.std(v))) for k, v in results_sklearn.items()}

    return summary_ours, summary_sk


# =============================================================================
# ЭКСПЕРИМЕНТ С МАСШТАБИРОВАНИЕМ (размерность d или σ)
# =============================================================================

def run_scaling_experiment(
    param_name,
    param_values,
    make_params_fn,
    n_train=1000,
    n_runs=5,
    K_fit_offset=0,
    fit_config=None,
    test_config=None,
    seed=None,
):
    """
    Запускает серию экспериментов при изменении одного параметра.

    Параметры:
        param_name    : название варьируемого параметра ('d', 'sigma', 'n' и т.д.)
        param_values  : список значений параметра
        make_params_fn: функция(param_value, seed) → (mu, m, sigma)
        n_train       : размер обучающей выборки
        n_runs        : число повторений для каждого значения
        K_fit_offset  : K_fit = K_true + K_fit_offset
        fit_config    : настройки оптимизатора
        test_config   : настройки тестирования
        seed          : воспроизводимость

    Возвращает:
        results : dict {param_value: {metric: (mean, std)}}
    """
    results = {}
    rng = np.random.default_rng(seed)

    for val in param_values:
        print(f"\n=== {param_name} = {val} ===")
        base_seed = int(rng.integers(1e9))
        mu, m, sigma = make_params_fn(val, seed=base_seed)
        K_fit = len(mu) + K_fit_offset

        summary, _ = run_repeated_experiment(
            mu, m, sigma,
            n_runs=n_runs,
            n_train=n_train,
            K_fit=K_fit,
            fit_config=fit_config,
            test_config=test_config,
            seed=base_seed,
        )
        results[val] = summary

    return results


# =============================================================================
# ВИЗУАЛИЗАЦИЯ
# =============================================================================

def plot_2d_result(X_train, model, mu_true, m_true, sigma_true, title='', ax=None):
    """
    Рисует точки данных, истинные и оценённые компоненты для d=2.

    Параметры:
        X_train           : обучающие данные, shape (n, 2)
        model             : обученная GMMIsotropic
        mu_true, m_true, sigma_true : истинные параметры
        title             : заголовок графика
        ax                : matplotlib Axes (если None — создаётся новый)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    # --- Данные ---
    ax.scatter(X_train[:, 0], X_train[:, 1], alpha=0.2, s=5, c='lightblue', label='Данные')

    # --- Истинные компоненты (красные эллипсы) ---
    for k in range(len(mu_true)):
        ell = Ellipse(
            xy=m_true[k],
            width=2 * sigma_true[k] * 2,   # 2σ
            height=2 * sigma_true[k] * 2,
            edgecolor='red', facecolor='none', linewidth=2, linestyle='--'
        )
        ax.add_patch(ell)
        ax.scatter(*m_true[k], c='red', s=100, marker='*', zorder=5)

    # --- Оценённые компоненты (синие эллипсы) ---
    active_mask = model.mu > 1e-3
    for k in range(model.K):
        if model.mu[k] < 1e-3:
            continue  # пропускаем «мёртвые» компоненты
        alpha_k = model.mu[k] / model.mu[active_mask].max()  # прозрачность ~ вес
        ell = Ellipse(
            xy=model.m[k],
            width=2 * model.sigma[k] * 2,
            height=2 * model.sigma[k] * 2,
            edgecolor='blue', facecolor='none', linewidth=2,
            alpha=float(alpha_k),
        )
        ax.add_patch(ell)
        ax.scatter(*model.m[k], c='blue', s=80, marker='o', zorder=4, alpha=float(alpha_k))

    # Легенда
    legend_elements = [
        mpatches.Patch(edgecolor='red', facecolor='none', linestyle='--', label='Истинные компоненты'),
        mpatches.Patch(edgecolor='blue', facecolor='none', label='Оценённые компоненты'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_aspect('equal')
    return ax


def plot_loss_history(model, ax=None):
    """
    Рисует кривую потерь в процессе обучения.

    Параметры:
        model : обученная GMMIsotropic (должна иметь loss_history)
        ax    : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.plot(model.loss_history, linewidth=1.5, color='steelblue')
    ax.set_xlabel('Итерация')
    ax.set_ylabel('Потери L_G')
    ax.set_title('Кривая потерь')
    ax.set_yscale('log')  # log-шкала удобна для диагностики сходимости
    ax.grid(True, alpha=0.3)
    return ax


def plot_scaling_results(results, param_name, metrics_to_plot=None):
    """
    Рисует метрики как функцию от param_name (например, d или σ).

    Параметры:
        results          : dict {param_value: {metric: (mean, std)}}
        param_name       : название оси X
        metrics_to_plot  : список метрик для отображения (по умолчанию все 4)
    """
    if metrics_to_plot is None:
        metrics_to_plot = ['JS', 'TestLL', 'CRR', 'PD']

    param_vals = sorted(results.keys())
    n_metrics = len(metrics_to_plot)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4.5 * n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics_to_plot):
        means = [results[v][metric][0] for v in param_vals]
        stds  = [results[v][metric][1] for v in param_vals]

        ax.plot(param_vals, means, 'o-', linewidth=2, color='steelblue')
        ax.fill_between(
            param_vals,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.2, color='steelblue',
        )
        ax.set_xlabel(param_name)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Метрики vs {param_name}', fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


def print_comparison_table(summary_ours, summary_sklearn, title=''):
    """
    Выводит таблицу сравнения (mean ± std) по аналогии с gaussian_mixture2.

    Параметры:
        summary_ours   : dict {metric: (mean, std)}
        summary_sklearn: dict {metric: (mean, std)}
        title          : заголовок таблицы
    """
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")

    header = f"{'Метрика':<30} {'Наша GMM':>20} {'Sklearn GMM':>20}"
    print(header)
    print('-' * len(header))

    for metric in ['JS', 'TestLL', 'PD', 'CRR', 'K_active']:
        m_o, s_o = summary_ours.get(metric, (float('nan'), float('nan')))
        m_s, s_s = summary_sklearn.get(metric, (float('nan'), float('nan')))
        print(f"{metric:<30} {m_o:>10.4f} ({s_o:.4f}) {m_s:>10.4f} ({s_s:.4f})")


