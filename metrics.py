"""
metrics.py — Метрики оценки качества модели (Раздел 3 из gaussian_mixture2).

Реализованы четыре метрики:
    1. TestLL  — тестовое логарифмическое правдоподобие
    2. JS      — расстояние Йенсена–Шеннона (методом Монте-Карло)
    3. PD      — параметрическое расстояние (через венгерский алгоритм)
    4. CRR    — доля восстановленных компонент

Ссылка на формулы: gaussian_mixture2.pdf, страницы 6–7.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# =============================================================================
# 1. TEST LOG-LIKELIHOOD
# =============================================================================

def test_log_likelihood(model_predict_fn, X_test):
    """
    Тестовое логарифмическое правдоподобие.

    TestLL = (1/N) Σₙ log p̂(xₙ),  xₙ ~ p_true

    Параметры:
        model_predict_fn : функция x → p̂(x), density оценённой модели
        X_test           : тестовые данные из истинного распределения, shape (N, d)

    Возвращает:
        TestLL (скаляр, чем больше — тем лучше)
    """
    density = model_predict_fn(X_test)
    # Числовая защита от log(0)
    density = np.clip(density, 1e-300, None)
    return float(np.mean(np.log(density)))


# =============================================================================
# 2. JENSEN–SHANNON DIVERGENCE
# =============================================================================

def jensen_shannon_divergence(
    true_predict_fn,
    model_predict_fn,
    true_sample_fn,
    model_sample_fn,
    n_samples=10_000,
    seed=None,
):
    """
    Расстояние Йенсена–Шеннона между истинным p и оценённым p̂.

    JS(p ‖ p̂) = ½ E_{x~p}[log p(x) - log m(x)]
               + ½ E_{x~p̂}[log p̂(x) - log m(x)]
    где m(x) = ½(p(x) + p̂(x)).

    Оценивается методом Монте-Карло.

    Параметры:
        true_predict_fn  : функция x → p(x)
        model_predict_fn : функция x → p̂(x)
        true_sample_fn   : функция n → X ~ p, shape (n, d)
        model_sample_fn  : функция n → X ~ p̂, shape (n, d)
        n_samples        : число выборок Монте-Карло
        seed             : воспроизводимость

    Возвращает:
        JS (скаляр ∈ [0, log 2], чем меньше — тем лучше)
    """
    rng = np.random.default_rng(seed)

    # --- Первое слагаемое: E_{x~p}[log p(x) - log m(x)] ---
    X_true = true_sample_fn(n_samples)
    p_true = np.clip(true_predict_fn(X_true), 1e-300, None)
    p_hat_at_true = np.clip(model_predict_fn(X_true), 1e-300, None)
    m_at_true = 0.5 * (p_true + p_hat_at_true)
    term1 = np.mean(np.log(p_true) - np.log(m_at_true))

    # --- Второе слагаемое: E_{x~p̂}[log p̂(x) - log m(x)] ---
    X_hat = model_sample_fn(n_samples)
    p_hat = np.clip(model_predict_fn(X_hat), 1e-300, None)
    p_true_at_hat = np.clip(true_predict_fn(X_hat), 1e-300, None)
    m_at_hat = 0.5 * (p_true_at_hat + p_hat)
    term2 = np.mean(np.log(p_hat) - np.log(m_at_hat))

    js = 0.5 * term1 + 0.5 * term2
    # JS всегда ≥ 0, корректируем числовые ошибки
    return float(max(js, 0.0))


# =============================================================================
# 3. PARAMETRIC DISTANCE (венгерский алгоритм)
# =============================================================================

def parametric_distance(
    true_mu, true_m, true_sigma,
    est_mu, est_m, est_sigma,
    D,
    lambda_w=1.0,
):
    """
    Параметрическое расстояние между истинными и оценёнными компонентами.

    Строим двудольное соответствие (венгерский алгоритм) и считаем:
        PD = Σᵢ wᵢ · c_{i, π(i)}
    где стоимость между компонентами i и j:
        c_ij = ||µᵢ - µ̂_j||² + D·(σᵢ - σ̂_j)² + λ_w·(wᵢ - ŵ_j)²

    Первые два слагаемых — W₂² стоимость изотропной гауссианы.
    Третье — несоответствие весов.

    Параметры:
        true_mu, true_m, true_sigma : истинные параметры
        est_mu, est_m, est_sigma    : оценённые параметры
        D                           : размерность пространства
        lambda_w                    : вес несоответствия по µ

    Возвращает:
        pd        : параметрическое расстояние (скаляр, чем меньше — тем лучше)
        matching  : список пар (i_true, j_est) — оптимальное соответствие
    """
    K_true = len(true_mu)
    K_est  = len(est_mu)

    # Строим матрицу стоимостей
    # c[i, j] = W₂² расстояние между i-й истинной и j-й оценённой компонентами
    K_max = max(K_true, K_est)
    LARGE_PENALTY = 1e6  # штраф за фиктивное соответствие

    cost = np.full((K_max, K_max), LARGE_PENALTY)

    for i in range(K_true):
        for j in range(K_est):
            # ||µᵢ - µ̂_j||² — расстояние между центрами
            center_dist_sq = np.sum((true_m[i] - est_m[j])**2)
            # D·(σᵢ - σ̂_j)² — масштабированная разность дисперсий
            sigma_diff_sq = D * (true_sigma[i] - est_sigma[j])**2
            # λ_w·(wᵢ - ŵ_j)² — несоответствие весов
            weight_diff_sq = lambda_w * (true_mu[i] - est_mu[j])**2

            cost[i, j] = center_dist_sq + sigma_diff_sq + weight_diff_sq

    # Венгерский алгоритм (scipy minimize_cost)
    row_ind, col_ind = linear_sum_assignment(cost)
    matching = list(zip(row_ind.tolist(), col_ind.tolist()))

    # Взвешенное расстояние: только истинные компоненты
    pd = 0.0
    for i, j in matching:
        if i < K_true and j < K_est:
            # Взвешиваем по истинным весам wᵢ
            pd += true_mu[i] * cost[i, j]

    return float(pd), matching


# =============================================================================
# 4. COMPONENT RECOVERY RATE
# =============================================================================

def component_recovery_rate(
    true_mu, true_m, true_sigma,
    est_mu, est_m, est_sigma,
    matching,
    tau_mu=0.2,     # порог для центров: |µᵢ - µ̂_j| ≤ τ_µ · σᵢ√D
    tau_sigma=0.2,  # порог для σ: |σᵢ - σ̂_j| / σᵢ ≤ τ_σ
    tau_w=0.1,      # порог для весов: |wᵢ - ŵ_j| ≤ τ_w
):
    """
    Доля восстановленных компонент.

    Компонента i считается восстановленной, если:
        ||µᵢ - µ̂_π(i)|| ≤ τ_µ · σᵢ√D  (ошибка центра, нормированная на масштаб)
        |σᵢ - σ̂_π(i)| / σᵢ ≤ τ_σ       (относительная ошибка дисперсии)
        |wᵢ - ŵ_π(i)| ≤ τ_w              (ошибка веса)

    Параметры:
        true_mu, true_m, true_sigma : истинные параметры
        est_mu, est_m, est_sigma    : оценённые параметры
        matching  : список пар (i_true, j_est) из венгерского алгоритма
        tau_mu    : порог ошибки центра (в единицах σᵢ√D)
        tau_sigma : порог относительной ошибки σ
        tau_w     : порог ошибки веса

    Возвращает:
        crr : доля восстановленных компонент ∈ [0, 1]
    """
    K_true = len(true_mu)
    D = true_m.shape[1]

    n_recovered = 0
    for i, j in matching:
        if i >= K_true or j >= len(est_mu):
            continue  # фиктивное соответствие

        # Порог для центра: нормировка на σᵢ√D
        center_err = np.linalg.norm(true_m[i] - est_m[j])
        center_threshold = tau_mu * true_sigma[i] * np.sqrt(D)

        # Относительная ошибка дисперсии
        sigma_rel_err = abs(true_sigma[i] - est_sigma[j]) / true_sigma[i]

        # Ошибка веса
        weight_err = abs(true_mu[i] - est_mu[j])

        # Все три условия должны выполняться одновременно
        if (center_err <= center_threshold
                and sigma_rel_err <= tau_sigma
                and weight_err <= tau_w):
            n_recovered += 1

    return float(n_recovered / K_true) if K_true > 0 else 0.0


# =============================================================================
# ФУНКЦИЯ-ОБЁРТКА: вычисляет все метрики сразу
# =============================================================================

def evaluate_all_metrics(
    model,
    true_params,
    true_sample_fn,
    true_predict_fn,
    n_test=5_000,
    n_js=10_000,
    active_threshold=1e-3,
    seed=None,
):
    """
    Вычисляет все четыре метрики для оценённой модели.

    Параметры:
        model          : обученный GMMIsotropic (с методами predict_proba и sample)
        true_params    : dict с ключами 'mu', 'm', 'sigma' — истинные параметры
        true_sample_fn : функция n → X ~ p_true
        true_predict_fn: функция X → p_true(X)
        n_test         : число точек для TestLL
        n_js           : число точек для JS (Монте-Карло)
        active_threshold: порог для подсчёта активных компонент
        seed           : воспроизводимость

    Возвращает:
        metrics : dict со всеми метриками
    """
    rng = np.random.default_rng(seed)

    # --- Генерируем тестовые данные ---
    X_test = true_sample_fn(n_test)

    # --- 1. TestLL ---
    tll = test_log_likelihood(model.predict_proba, X_test)

    # --- 2. JS ---
    js = jensen_shannon_divergence(
        true_predict_fn=true_predict_fn,
        model_predict_fn=model.predict_proba,
        true_sample_fn=true_sample_fn,
        model_sample_fn=lambda n: model.sample(n, seed=rng.integers(1e9)),
        n_samples=n_js,
        seed=rng.integers(1e9),
    )

    # --- Убираем «мёртвые» компоненты из оценки перед PD и CRR ---
    active_mask = model.mu > active_threshold
    est_mu    = model.mu[active_mask]
    est_m     = model.m[active_mask]
    est_sigma = model.sigma[active_mask]

    # Нормируем веса активных компонент
    if est_mu.sum() > 0:
        est_mu = est_mu / est_mu.sum()

    # --- 3. Parametric Distance ---
    D = model.d
    pd, matching = parametric_distance(
        true_params['mu'], true_params['m'], true_params['sigma'],
        est_mu, est_m, est_sigma,
        D=D,
    )

    # --- 4. CRR ---
    crr = component_recovery_rate(
        true_params['mu'], true_params['m'], true_params['sigma'],
        est_mu, est_m, est_sigma,
        matching=matching,
    )

    # --- Число активных компонент ---
    k_active = int(active_mask.sum())

    return {
        'TestLL': tll,
        'JS': js,
        'PD': pd,
        'CRR': crr,
        'K_active': k_active,
    }