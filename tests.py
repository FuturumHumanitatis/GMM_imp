import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import BayesianGaussianMixture

from data import make_experiment_setup, make_gmm_params_random, sample_gmm, make_true_fns
from experiments import run_single_experiment, run_comparison_experiment, plot_2d_result, print_comparison_table
from metrics import evaluate_all_metrics, test_log_likelihood, jensen_shannon_divergence, parametric_distance, component_recovery_rate

# Создаем структуру директорий для отчета
os.makedirs("graphics/3.1_2d_experiments", exist_ok=True)
os.makedirs("graphics/3.2_overparameterized", exist_ok=True)
os.makedirs("graphics/3.4_scaling", exist_ok=True)

# =============================================================================
# РАЗДЕЛ 3.1: 2D ЭКСПЕРИМЕНТЫ (Идеальное число компонент)
# =============================================================================
def section_3_1_2d_experiments():
    print("\n" + "="*50 + "\nРАЗДЕЛ 3.1: 2D Experiments\n" + "="*50)
    
    cases =[
        ('2d_3comp', 'fig1_3_comp.png'),
        ('2d_3comp_separated', 'fig2_3_comp_sep.png'),
        ('2d_5comp', 'fig3_5_comp.png'),
        ('2d_5comp_separated', 'fig4_5_comp_sep.png'),
        ('2d_10comp', 'fig5_10_comp.png')
    ]
    
    for cfg_name, filename in cases:
        print(f"Генерация {cfg_name}...")
        mu, m, sigma, meta = make_experiment_setup(cfg_name, seed=42)
        X_train, _ = sample_gmm(1000, mu, m, sigma, seed=42)
        
        metrics, model = run_single_experiment(
            mu, m, sigma, n_train=1000, verbose=False, seed=42
        )
        
        plt.figure(figsize=(8, 7))
        ax = plt.gca()
        title = (f"{meta['K_true']} components. $D_{{JS}}$={metrics['JS']:.4f}, "
                 f"TestLL={metrics['TestLL']:.2f}, $D_{{param}}$={metrics['PD']:.4f},\n"
                 f"CRR={metrics['CRR']:.2f}, $K_{{active}}$={metrics['K_active']}")
        
        plot_2d_result(X_train, model, mu, m, sigma, title=title, ax=ax)
        plt.savefig(f"graphics/3.1_2d_experiments/{filename}", dpi=150, bbox_inches='tight')
        plt.close()

# =============================================================================
# РАЗДЕЛ 3.2: OVERPARAMETERIZATION (В 2 раза больше компонент)
# =============================================================================
def section_3_2_overparameterized():
    print("\n" + "="*50 + "\nРАЗДЕЛ 3.2: 2x Number of Components\n" + "="*50)
    
    mu, m, sigma, _ = make_experiment_setup('2d_5comp', seed=42)
    X_train, _ = sample_gmm(1000, mu, m, sigma, seed=42)
    K_fit = 10 # В два раза больше
    
    configs =[
        ('No penalization', 'zero', 0.0, 'fig6_no_penalization.png'),
        (r'$\kappa$ penalization', 'default', 0.0, 'fig7_kappa_penalization.png'),
        ('Entropy penalization', 'default', 0.1, 'fig8_entropy_penalization.png')
    ]
    
    for name, k_strat, ent_reg, filename in configs:
        print(f"Генерация {name}...")
        
        # Ручной запуск через настройки fit_config
        fit_cfg = {'n_iter': 300, 'n_iter_phase2': 200, 'n_restarts': 3}
        test_cfg = {'n_test': 5000, 'n_js': 10000, 'active_threshold': 1e-3, 'q': 150}
        
        # Специальный вызов для разных регуляризаций
        from experiments import build_model
        from model import GMMIsotropic
        
        model_proto, xi_fine, s_fine = build_model(K_fit, X_train, test_cfg, kappa_strategy=k_strat, entropy_reg=ent_reg)
        model = GMMIsotropic(K=K_fit, xi=model_proto.xi.copy(), s=model_proto.s.copy(),
                             kappa2=model_proto.kappa2.copy(), entropy_reg=ent_reg)
        model.fit(X_train, n_iter=fit_cfg['n_iter'], seed=42, verbose=False)
        model.xi = xi_fine.copy(); model.s = s_fine.copy(); model.q = len(xi_fine)
        model.fit(X_train, n_iter=fit_cfg['n_iter_phase2'], warm_start=True, verbose=False)
        
        true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
        metrics = evaluate_all_metrics(model, {'mu': mu, 'm': m, 'sigma': sigma}, 
                                       true_sample_fn, true_predict_fn, seed=42)
        
        plt.figure(figsize=(8, 7))
        ax = plt.gca()
        title = (f"{name}. $D_{{JS}}$={metrics['JS']:.4f}, TestLL={metrics['TestLL']:.2f}, "
                 f"$D_{{param}}$={metrics['PD']:.4f},\n CRR={metrics['CRR']:.2f}, $K_{{active}}$={metrics['K_active']}")
        
        plot_2d_result(X_train, model, mu, m, sigma, title=title, ax=ax)
        plt.savefig(f"graphics/3.2_overparameterized/{filename}", dpi=150, bbox_inches='tight')
        plt.close()

# =============================================================================
# РАЗДЕЛ 3.3: ТАБЛИЦЫ (Bigger experiments)
# =============================================================================
def section_3_3_tables():
    print("\n" + "="*50 + "\nРАЗДЕЛ 3.3: Bigger Experiments (Таблицы)\n" + "="*50)
    
    tables =[
        ('R2_2comp', 'Table 1: 2 components in R^2'),
        ('R100_2comp', 'Table 2: 2 components in R^100'),
        ('R10_10comp_sep', 'Table 3: 10 well separated components in R^10'),
        ('R64_10comp_overlap', 'Table 4: 10 overlapping components in R^64')
    ]
    
    for cfg_name, title in tables:
        mu, m, sigma, _ = make_experiment_setup(cfg_name, seed=42)
        res_ours, res_sk = run_comparison_experiment(
            mu, m, sigma, n_train=2000, n_runs=3, seed=42
        )
        print_comparison_table(res_ours, res_sk, title=title)
        
    # Таблица 5: 20 компонент при 10 реальных (Сравнение с BayesianGMM)
    print("\n" + "="*60)
    print("Table 5: Fitted with 20 components, true is 10 in R^10")
    print("="*60)
    
    mu, m, sigma, _ = make_experiment_setup('R10_10comp_sep', seed=42)
    K_fit = 20
    X_train, _ = sample_gmm(2000, mu, m, sigma, seed=42)
    
    # --- Обучение нашей модели (Entropy Reg) ---
    from experiments import build_model
    from model import GMMIsotropic
    model_proto, xi_fine, s_fine = build_model(K_fit, X_train, {'q': 200}, kappa_strategy='default', entropy_reg=0.1)
    our_model = GMMIsotropic(K=K_fit, xi=model_proto.xi.copy(), s=model_proto.s.copy(), 
                             kappa2=model_proto.kappa2.copy(), entropy_reg=0.1)
    our_model.fit(X_train, n_iter=300, seed=42, verbose=False)
    
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
    metrics_ours = evaluate_all_metrics(our_model, {'mu': mu, 'm': m, 'sigma': sigma}, 
                                       true_sample_fn, true_predict_fn, seed=42)
    
    # --- Обучение SkLearn Bayesian GMM ---
    # ЗАМЕНИТЕ ВЕСЬ БЛОК С ОБУЧЕНИЕМ НАШЕЙ МОДЕЛИ И СБОРКОЙ БЕЙЗЛАЙНА НА ЭТОТ:
    
    true_sample_fn, true_predict_fn = make_true_fns(mu, m, sigma)
    metrics_ours = evaluate_all_metrics(our_model, {'mu': mu, 'm': m, 'sigma': sigma}, 
                                        true_sample_fn, true_predict_fn, seed=42)
    
    # --- Обучение SkLearn Bayesian GMM ---
    bgmm = BayesianGaussianMixture(n_components=K_fit, covariance_type='spherical', weight_concentration_prior=0.01, random_state=42)
    bgmm.fit(X_train)
    
    def bgmm_predict_fn(X): return np.exp(bgmm.score_samples(X))
    def bgmm_sample_fn(n): return bgmm.sample(n)[0]
    
    pd_val, match = parametric_distance(mu, m, sigma, bgmm.weights_, bgmm.means_, np.sqrt(bgmm.covariances_), D=10)
    metrics_bgmm = {
        'JS': jensen_shannon_divergence(true_predict_fn, bgmm_predict_fn, true_sample_fn, bgmm_sample_fn, n_samples=10000, seed=42),
        'TestLL': test_log_likelihood(bgmm_predict_fn, true_sample_fn(5000)),
        'PD': pd_val,
        'CRR': component_recovery_rate(mu, m, sigma, bgmm.weights_, bgmm.means_, np.sqrt(bgmm.covariances_), matching=match),
        'K_active': int(np.sum(bgmm.weights_ > 1e-3))
    }
    
    print(f"{'Metric':<30} {'Our GMM with Entropy':>25} {'SkLearn Bayesian GMM':>25}")
    print("-" * 82)
    for k in ['JS', 'TestLL', 'PD', 'CRR', 'K_active']:
        print(f"{k:<30} {metrics_ours[k]:>25.4f} {metrics_bgmm[k]:>25.4f}")

# =============================================================================
# РАЗДЕЛ 3.4: INCREASING DIFFICULTY (Графики масштабирования)
# =============================================================================
def plot_comparative_scaling(res_ours, res_sk, x_vals, x_label, title, filename):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics =[('JS', 'Jensen-Shannon'), ('TestLL', 'Test Log Likelihood'), ('CRR', 'Component Recovery Rate')]
    
    for ax, (m_key, m_name) in zip(axes, metrics):
        o_mean = [res_ours[x][m_key][0] for x in x_vals]
        o_std  = [res_ours[x][m_key][1] for x in x_vals]
        s_mean = [res_sk[x][m_key][0] for x in x_vals]
        s_std  = [res_sk[x][m_key][1] for x in x_vals]
        
        ax.errorbar(x_vals, o_mean, yerr=o_std, fmt='o-', label='OurGMM', capsize=4, color='darkorange')
        ax.errorbar(x_vals, s_mean, yerr=s_std, fmt='s-', label='SkLearnGMM', capsize=4, color='forestgreen')
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(m_key)
        ax.set_title(m_name)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    plt.suptitle(title, y=1.05, fontsize=14)
    plt.tight_layout()
    plt.savefig(f"graphics/3.4_scaling/{filename}", dpi=150, bbox_inches='tight')
    plt.close()

def section_3_4_scaling():
    print("\n" + "="*50 + "\nРАЗДЕЛ 3.4: Increasing Difficulty (Скейлинг)\n" + "="*50)
    
    # 1. Зависимость от размерности (Dimensionality)
    dims =[2, 10, 20, 50, 100]
    res_ours_dim, res_sk_dim = {}, {}
    
    print("Сбор данных: Dimensionality increasing...")
    for d in dims:
        print(f"  Оценка d={d}...")
        mu, m, sigma = make_gmm_params_random(K=5, d=d, separation=3.0, seed=42)
        ro, rs = run_comparison_experiment(mu, m, sigma, n_train=1500, n_runs=3, seed=42, test_config={'q': 150})
        res_ours_dim[d] = ro
        res_sk_dim[d] = rs
        
    plot_comparative_scaling(res_ours_dim, res_sk_dim, dims, 'Dimensionality', 
                             'Dimensionality increasing', 'fig9_dimensionality.png')

    # 2. Зависимость от перекрытия (Sigma)
    sigmas =[0.1, 0.5, 1.0, 2.0, 5.0]
    res_ours_sig, res_sk_sig = {}, {}
    
    print("\nСбор данных: Sigma increasing...")
    for s_val in sigmas:
        print(f"  Оценка sigma={s_val}...")
        # Принудительно ставим нужную сигму
        mu, m, sigma = make_gmm_params_random(K=5, d=10, separation=3.0, sigma_range=(s_val, s_val), seed=42)
        ro, rs = run_comparison_experiment(mu, m, sigma, n_train=1500, n_runs=3, seed=42, test_config={'q': 150})
        res_ours_sig[s_val] = ro
        res_sk_sig[s_val] = rs
        
    # В эталоне графики sigma обычно в log-scale по оси X
    plot_comparative_scaling(res_ours_sig, res_sk_sig, sigmas, 'Sigma', 
                             'Sigma increasing', 'fig10_sigma.png')


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore') # Убираем мусор в консоли от Sklearn и SciPy
    
    start_time = time.time()
    
    section_3_1_2d_experiments()
    section_3_2_overparameterized()
    section_3_3_tables()
    section_3_4_scaling()
    
    print(f"\nВСЕ ЭКСПЕРИМЕНТЫ УСПЕШНО ЗАВЕРШЕНЫ! Общее время: {(time.time()-start_time)/60:.1f} минут.")
    print("Посмотрите папку 'graphics' — там лежат все изображения для вашего отчета.")

