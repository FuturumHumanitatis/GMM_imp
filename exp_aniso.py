# """
# ИСПРАВЛЕНИЕ ПРОБЛЕМЫ 3: Анизотропное ядро должно тестироваться на данных,
# которые лежат в низкоразмерном подпространстве (r << d).

# В предыдущих экспериментах (Figure 5,6) данные были изотропными в R^d,
# поэтому анизотропное ядро не давало преимущества — оба метода работают
# одинаково на изотропных данных.

# Правильный тест: данные живут в r-мерном подпространстве внутри d-мерного
# пространства. Тогда анизотропное ядро, выровненное с этим подпространством,
# должно победить изотропное.
# """

# import numpy as np
# from kernels import generate_projection_matrix, make_test_points_multiscale, make_aniso_fns

# def generate_low_rank_gmm(n, K, d, r, seed=42):
#     """
#     Генерирует GMM данные в r-мерном подпространстве R^d.

#     Компоненты разнесены ТОЛЬКО вдоль первых r координат (подпространство P).
#     Вариация вдоль остальных (d-r) координат — чистый шум (малая дисперсия).
#     """
#     rng = np.random.default_rng(seed)

#     # Случайное r-мерное подпространство
#     P = generate_projection_matrix(d, r, seed=seed)

#     # Центры компонент — только в подпространстве P
#     means_low = rng.normal(0, 3.0, size=(K, d))
#     means = means_low @ P  # проецируем на подпространство

#     weights = rng.dirichlet(np.ones(K))
#     sigma_signal = 0.5   # дисперсия вдоль подпространства P
#     sigma_noise = 0.05   # МАЛАЯ дисперсия вдоль ортогонального дополнения

#     X = []
#     labels = []
#     for _ in range(n):
#         k = rng.choice(K, p=weights)
#         # Компонент в подпространстве + шум в ортогональном дополнении
#         noise_parallel = P @ rng.normal(0, sigma_signal, d)
#         noise_perp = (np.eye(d) - P) @ rng.normal(0, sigma_noise, d)
#         X.append(means[k] + noise_parallel + noise_perp)
#         labels.append(k)

#     return np.array(X), np.array(labels), means, weights, P


# def run_comparison(d=20, r=3, K=5, n=1000):
#     """
#     Сравнение изотропного и анизотропного ядра на low-rank данных.
#     """
#     print(f"\n{'='*60}")
#     print(f"Low-rank GMM: d={d}, r={r} (сигнал), K={K}, n={n}")
#     print(f"{'='*60}")

#     X, labels, true_means, true_weights, true_P = generate_low_rank_gmm(n, K, d, r)

#     # Разбивка train/test
#     n_train = int(0.8 * n)
#     X_train, X_test = X[:n_train], X[n_train:]

#     # Тестовые точки (мультимасштабные)
#     xi, s = make_test_points_multiscale(X_train, q=min(100, n_train // 5), seed=0)

#     from model import GMMIsotropic

#     # ── Изотропная модель ────────────────────────────────────────────────────
#     model_iso = GMMIsotropic(K=K, xi=xi, s=s)
#     model_iso.fit(X_train, n_outer=10, n_inner=50)
#     ll_iso = model_iso.log_likelihood(X_test)

#     # ── Анизотропная модель с ИСТИННЫМ подпространством ─────────────────────
#     # (best case: ядро знает правильное подпространство)
#     model_aniso_true = GMMIsotropic(K=K, xi=xi, s=s, P=true_P, rho=0.05)
#     model_aniso_true.fit(X_train, n_outer=10, n_inner=50)
#     ll_aniso_true = model_aniso_true.log_likelihood(X_test)

#     # ── Анизотропная модель с ОЦЕНИВАЕМЫМ подпространством ──────────────────
#     # PCA для оценки подпространства (реальный сценарий)
#     from sklearn.decomposition import PCA
#     pca = PCA(n_components=r)
#     pca.fit(X_train)
#     V = pca.components_.T   # (d, r)
#     P_estimated = V @ V.T
#     model_aniso_pca = GMMIsotropic(K=K, xi=xi, s=s, P=P_estimated, rho=0.05)
#     model_aniso_pca.fit(X_train, n_outer=10, n_inner=50)
#     ll_aniso_pca = model_aniso_pca.log_likelihood(X_test)

#     print(f"Test Log-Likelihood:")
#     print(f"  Isotropic kernel:           {ll_iso:.4f}")
#     print(f"  Anisotropic (true P):       {ll_aniso_true:.4f}  ← должно быть лучше!")
#     print(f"  Anisotropic (PCA-estimated):{ll_aniso_pca:.4f}")
#     print(f"\nPредполагаемый профит анизотропии (True P vs Iso): "
#           f"{ll_aniso_true - ll_iso:+.4f}")

#     return {
#         'iso': ll_iso,
#         'aniso_true': ll_aniso_true,
#         'aniso_pca': ll_aniso_pca,
#     }


# if __name__ == '__main__':
#     # Тест 1: умеренные размерности
#     run_comparison(d=20, r=2, K=5, n=1500)

#     # Тест 2: высокие размерности — здесь преимущество анизотропии максимально
#     run_comparison(d=100, r=3, K=5, n=2000)

#     # Тест 3: изотропные данные (контроль — разницы быть не должно)
#     print("\n[КОНТРОЛЬ] Изотропные данные (r=d=10 — анизотропия не должна помогать):")
#     run_comparison(d=10, r=10, K=5, n=1000)


"""
ИСПРАВЛЕНИЕ ПРОБЛЕМЫ 3: Анизотропное ядро должно тестироваться на данных,
которые лежат в низкоразмерном подпространстве (r << d).

В предыдущих экспериментах (Figure 5,6) данные были изотропными в R^d,
поэтому анизотропное ядро не давало преимущества — оба метода работают
одинаково на изотропных данных.

Правильный тест: данные живут в r-мерном подпространстве внутри d-мерного
пространства. Тогда анизотропное ядро, выровненное с этим подпространством,
должно победить изотропное.
"""

import numpy as np
from scipy.special import logsumexp
from kernels import generate_projection_matrix, make_test_points_multiscale
# Предполагаем, что метрика JS находится в файле metrics.py
from metrics import jensen_shannon_divergence
from model import GMMIsotropic


def generate_low_rank_gmm(n, K, d, r, seed=42):
    """
    Генерирует GMM данные в r-мерном подпространстве R^d.
    Возвращает данные и все параметры, необходимые для построения истинных функций.
    """
    rng = np.random.default_rng(seed)

    P = generate_projection_matrix(d, r, seed=seed)
    means_low = rng.normal(0, 3.0, size=(K, d))
    means = means_low @ P
    weights = rng.dirichlet(np.ones(K))
    sigma_signal = 0.5
    sigma_noise = 0.05

    # Генерация данных
    components = rng.choice(K, size=n, p=weights)
    X = np.zeros((n, d))
    for k in range(K):
        mask = (components == k)
        n_k = mask.sum()
        if n_k > 0:
            noise_parallel = P @ rng.normal(0, sigma_signal, size=(n_k, d)).T
            noise_perp = (np.eye(d) - P) @ rng.normal(0, sigma_noise, size=(n_k, d)).T
            X[mask] = means[k] + (noise_parallel + noise_perp).T

    true_params = {
        'means': means, 'weights': weights, 'P': P, 'd': d, 'r': r,
        'sigma_signal': sigma_signal, 'sigma_noise': sigma_noise
    }
    return X, true_params


def make_true_low_rank_fns(true_params):
    """
    Создает функции сэмплирования и предсказания плотности для истинной low-rank GMM.
    """
    d, r = true_params['d'], true_params['r']
    P = true_params['P']
    Q = np.eye(d) - P
    s_s, s_n = true_params['sigma_signal'], true_params['sigma_noise']
    s_s2, s_n2 = s_s**2, s_n**2
    means, weights = true_params['means'], true_params['weights']
    K = len(weights)
    
    # Precompute for PDF
    # log|Σ| = r*log(σ_s^2) + (d-r)*log(σ_n^2)
    log_det = r * np.log(s_s2) + (d - r) * np.log(s_n2)
    # Σ^-1 = P/σ_s^2 + Q/σ_n^2
    P_inv_s2 = P / s_s2
    Q_inv_s2 = Q / s_n2
    inv_cov = P_inv_s2 + Q_inv_s2
    log_norm_const = -0.5 * (d * np.log(2 * np.pi) + log_det)

    def true_predict_fn(X):
        log_probs = np.zeros((X.shape[0], K))
        for k in range(K):
            diff = X - means[k]
            # (X-μ)'Σ^-1(X-μ)
            exp_term = np.sum((diff @ inv_cov) * diff, axis=1)
            log_probs[:, k] = np.log(weights[k]) + log_norm_const - 0.5 * exp_term
        return np.exp(logsumexp(log_probs, axis=1))

    def true_sample_fn(n, seed=None):
        rng = np.random.default_rng(seed)
        components = rng.choice(K, size=n, p=weights)
        X_sample = np.zeros((n, d))
        for k in range(K):
            mask = (components == k)
            n_k = mask.sum()
            if n_k > 0:
                noise_p = P @ rng.normal(0, s_s, size=(n_k, d)).T
                noise_q = Q @ rng.normal(0, s_n, size=(n_k, d)).T
                X_sample[mask] = means[k] + (noise_p + noise_q).T
        return X_sample

    return true_predict_fn, true_sample_fn


def run_comparison(d=20, r=3, K=5, n=1000, seed=42):
    """
    Сравнение изотропного и анизотропного ядра на low-rank данных.
    Теперь включает и TestLL, и JS.
    """
    print(f"\n{'='*60}")
    print(f"Low-rank GMM: d={d}, r={r}, K={K}, n={n}")
    print(f"{'='*60}")

    X, true_params = generate_low_rank_gmm(n, K, d, r, seed=seed)
    n_train = int(0.8 * n)
    X_train, X_test = X[:n_train], X[n_train:]
    
    # Создаем "истинные" функции для вычисления JS
    true_predict_fn, true_sample_fn = make_true_low_rank_fns(true_params)

    xi, s = make_test_points_multiscale(X_train, q=min(100, n_train // 5), seed=0)

    results = {}
    fit_config = dict(n_outer=10, n_inner=50, seed=seed)

    # ── Изотропная модель ────────────────────────────────────────────────────
    model_iso = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy())
    model_iso.fit(X_train, **fit_config)
    results['iso_ll'] = model_iso.log_likelihood(X_test)
    results['iso_js'] = jensen_shannon_divergence(
        true_predict_fn, model_iso.predict_proba, true_sample_fn, model_iso.sample,
        n_samples=10000, seed=seed)

    # ── Анизотропная модель с ИСТИННЫМ подпространством ─────────────────────
    model_aniso_true = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy(), P=true_params['P'], rho=0.05)
    model_aniso_true.fit(X_train, **fit_config)
    results['aniso_true_ll'] = model_aniso_true.log_likelihood(X_test)
    results['aniso_true_js'] = jensen_shannon_divergence(
        true_predict_fn, model_aniso_true.predict_proba, true_sample_fn, model_aniso_true.sample,
        n_samples=10000, seed=seed)

    # ── Анизотропная модель с ОЦЕНИВАЕМЫМ подпространством ──────────────────
    from sklearn.decomposition import PCA
    pca = PCA(n_components=r).fit(X_train)
    P_estimated = pca.components_.T @ pca.components_
    model_aniso_pca = GMMIsotropic(K=K, xi=xi.copy(), s=s.copy(), P=P_estimated, rho=0.05)
    model_aniso_pca.fit(X_train, **fit_config)
    results['aniso_pca_ll'] = model_aniso_pca.log_likelihood(X_test)
    results['aniso_pca_js'] = jensen_shannon_divergence(
        true_predict_fn, model_aniso_pca.predict_proba, true_sample_fn, model_aniso_pca.sample,
        n_samples=10000, seed=seed)

    # --- Печать результатов ---
    print(f"Metric                       Isotropic     Anisotropic (True P)   Anisotropic (PCA P)")
    print("─" * 80)
    print(f"Test Log-Likelihood        {results['iso_ll']:>9.4f}           {results['aniso_true_ll']:>9.4f}              {results['aniso_pca_ll']:>9.4f}")
    print(f"Jensen-Shannon Div.        {results['iso_js']:>9.4f}           {results['aniso_true_js']:>9.4f}              {results['aniso_pca_js']:>9.4f}")
    
    print(f"\nПрофит TLL (True P vs Iso): {results['aniso_true_ll'] - results['iso_ll']:+.4f}")
    print(f"Профит JS (Iso vs True P): {results['iso_js'] - results['aniso_true_js']:+.4f}")

    return results


if __name__ == '__main__':
    # Тест 1: умеренные размерности
    run_comparison(d=20, r=2, K=5, n=1500, seed=42)

    # Тест 2: высокие размерности — здесь преимущество анизотропии максимально
    run_comparison(d=100, r=3, K=5, n=2000, seed=42)

    # Тест 3: изотропные данные (контроль — разницы быть не должно)
    print("\n[КОНТРОЛЬ] Изотропные данные (r=d=10 — анизотропия не должна помогать):")
    run_comparison(d=10, r=10, K=5, n=1000, seed=42)