"""
data.py — Генерация синтетических данных из изотропной смеси гауссиан.

Функции:
    sample_gmm         — выборка из заданной GMM
    density_gmm        — плотность в точках X
    make_gmm_params    — генерация параметров GMM с заданными свойствами
    make_experiment_*  — заготовки для конкретных экспериментов
"""

import numpy as np


# =============================================================================
# БАЗОВЫЕ ФУНКЦИИ ДЛЯ РАБОТЫ С GMM
# =============================================================================

def density_gmm(X, mu, m, sigma):
    """
    Вычисляет плотность изотропной смеси гауссиан в точках X.

    f(x) = Σ_k µ_k · (2π)^(-d/2) · σ_k^(-d) · exp(-||x - m_k||² / (2σ_k²))

    Параметры:
        X     : shape (n, d) или (d,)
        mu    : веса компонент, shape (K,)
        m     : центры, shape (K, d)
        sigma : стандартные отклонения, shape (K,)

    Возвращает:
        density : shape (n,)
    """
    if X.ndim == 1:
        X = X[None, :]

    n, d = X.shape
    density = np.zeros(n)

    for k in range(len(mu)):
        # (2π)^(-d/2) · σ_k^(-d) — нормировочная константа
        norm_const = (2 * np.pi) ** (-d / 2.0) * sigma[k] ** (-d)
        diff = X - m[k][None, :]             # (n, d)
        exponent = -0.5 * np.sum(diff**2, axis=1) / sigma[k]**2
        density += mu[k] * norm_const * np.exp(exponent)

    return density


def sample_gmm(n, mu, m, sigma, seed=None):
    """
    Генерирует n точек из изотропной смеси гауссиан.

    Алгоритм:
        1. Выбираем компоненту k с вероятностью µ_k
        2. Сэмплируем X ~ N(m_k, σ_k² I)

    Параметры:
        n     : количество точек
        mu    : веса, shape (K,)
        m     : центры, shape (K, d)
        sigma : стандартные отклонения, shape (K,)
        seed  : воспроизводимость

    Возвращает:
        X      : shape (n, d)
        labels : shape (n,) — метки компонент (для диагностики)
    """
    rng = np.random.default_rng(seed)
    K, d = m.shape

    # Выбираем компоненту для каждой точки
    labels = rng.choice(K, size=n, p=mu)
    X = np.zeros((n, d))

    for k in range(K):
        mask = (labels == k)
        n_k = mask.sum()
        if n_k > 0:
            X[mask] = rng.normal(loc=m[k], scale=sigma[k], size=(n_k, d))

    return X, labels


# =============================================================================
# ГЕНЕРАТОРЫ ПАРАМЕТРОВ
# =============================================================================

def make_gmm_params_random(K, d, separation=3.0, sigma_range=(0.3, 1.0), seed=None):
    """
    Генерирует случайные параметры GMM с заданной степенью разделения компонент.

    Параметры:
        K          : количество компонент
        d          : размерность
        separation : желаемое расстояние между центрами (в единицах σ)
        sigma_range: (min_sigma, max_sigma) — диапазон σ_k
        seed       : воспроизводимость

    Возвращает:
        mu    : shape (K,)  — равные веса 1/K
        m     : shape (K, d)
        sigma : shape (K,)
    """
    rng = np.random.default_rng(seed)

    # Веса: равномерные (чтобы не усложнять)
    mu = np.ones(K) / K

    # Центры: генерируем последовательно, отталкиваясь друг от друга
    m = np.zeros((K, d))
    m[0] = rng.normal(0, 1, d)

    for k in range(1, K):
        # Пробуем найти точку с нужным расстоянием
        for _ in range(1000):
            candidate = rng.normal(0, separation * np.sqrt(d), d)
            dists = np.linalg.norm(m[:k] - candidate[None, :], axis=1)
            if dists.min() >= separation:
                m[k] = candidate
                break
        else:
            # Если не нашли — просто берём случайную точку
            m[k] = rng.normal(0, separation * k, d)

    # Дисперсии: случайные в заданном диапазоне
    sigma = rng.uniform(sigma_range[0], sigma_range[1], K)

    return mu, m, sigma


def make_gmm_params_grid(K, d, grid_spacing=3.0, sigma=0.5):
    """
    Размещает K компонент на регулярной сетке (только для d=1,2).

    Параметры:
        K            : количество компонент
        d            : размерность (1 или 2)
        grid_spacing : расстояние между соседними центрами
        sigma        : одинаковое σ для всех компонент

    Возвращает:
        mu    : shape (K,)
        m     : shape (K, d)
        sigma : shape (K,)
    """
    mu = np.ones(K) / K

    if d == 1:
        # Центры на прямой
        m = np.linspace(0, grid_spacing * (K - 1), K)[:, None]
    elif d == 2:
        # Центры на сетке
        n_per_side = int(np.ceil(np.sqrt(K)))
        xx, yy = np.meshgrid(
            np.arange(n_per_side) * grid_spacing,
            np.arange(n_per_side) * grid_spacing,
        )
        coords = np.stack([xx.ravel(), yy.ravel()], axis=1)[:K]
        m = coords
    else:
        raise NotImplementedError("Сетка реализована только для d=1,2")

    sigma_arr = np.full(K, sigma)
    return mu, m, sigma_arr


# =============================================================================
# ЗАГОТОВКИ ДЛЯ КОНКРЕТНЫХ ЭКСПЕРИМЕНТОВ (по мотивам gaussian_mixture2)
# =============================================================================

def make_experiment_setup(experiment_name, seed=None):
    """
    Возвращает параметры GMM для стандартных экспериментов.

    Доступные конфигурации:
        '2d_3comp'           — 3 компоненты в R², умеренное разделение
        '2d_3comp_separated' — 3 компоненты в R², хорошее разделение
        '2d_5comp'           — 5 компонент в R²
        '2d_5comp_separated' — 5 компонент в R², хорошее разделение
        '2d_10comp'          — 10 компонент в R²
        'Rd_2comp'           — 2 компоненты в R^d (d задаётся отдельно)
        'R10_10comp_sep'     — 10 хорошо разделённых компонент в R^10
        'R64_10comp_overlap' — 10 перекрывающихся компонент в R^64

    Параметры:
        experiment_name : строка из списка выше
        seed            : воспроизводимость

    Возвращает:
        mu, m, sigma, meta_info (dict)
    """
    configs = {
        '2d_3comp': dict(K=3, d=2, separation=2.5, sigma_range=(0.4, 0.8)),
        '2d_3comp_separated': dict(K=3, d=2, separation=5.0, sigma_range=(0.3, 0.6)),
        '2d_5comp': dict(K=5, d=2, separation=2.5, sigma_range=(0.3, 0.7)),
        '2d_5comp_separated': dict(K=5, d=2, separation=5.0, sigma_range=(0.3, 0.6)),
        '2d_10comp': dict(K=10, d=2, separation=2.0, sigma_range=(0.3, 0.6)),
        'R2_2comp': dict(K=2, d=2, separation=3.0, sigma_range=(0.5, 0.5)),
        'R100_2comp': dict(K=2, d=100, separation=3.0, sigma_range=(0.5, 0.5)),
        'R10_10comp_sep': dict(K=10, d=10, separation=5.0, sigma_range=(0.3, 0.5)),
        'R64_10comp_overlap': dict(K=10, d=64, separation=1.5, sigma_range=(1.5, 2.5)),
    }

    if experiment_name not in configs:
        raise ValueError(
            f"Неизвестный эксперимент: '{experiment_name}'. "
            f"Доступные: {list(configs.keys())}"
        )

    cfg = configs[experiment_name]
    mu, m, sigma = make_gmm_params_random(
        K=cfg['K'],
        d=cfg['d'],
        separation=cfg['separation'],
        sigma_range=cfg['sigma_range'],
        seed=seed,
    )

    meta = {
        'name': experiment_name,
        'K_true': cfg['K'],
        'd': cfg['d'],
        'separation': cfg['separation'],
    }

    return mu, m, sigma, meta


# =============================================================================
# ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ: замыкание для истинного распределения
# =============================================================================

def make_true_fns(mu, m, sigma, seed_offset=0):
    """
    Создаёт функции sample и predict для истинного распределения.

    Параметры:
        mu, m, sigma : истинные параметры GMM
        seed_offset  : сдвиг seed для независимости выборок

    Возвращает:
        true_sample_fn  : n → X, shape (n, d)
        true_predict_fn : X → p(X), shape (n,)
    """
    _counter = [seed_offset]  # счётчик для разных seed при многократных вызовах

    def true_sample_fn(n):
        _counter[0] += 1
        X, _ = sample_gmm(n, mu, m, sigma, seed=_counter[0])
        return X

    def true_predict_fn(X):
        return density_gmm(X, mu, m, sigma)

    return true_sample_fn, true_predict_fn

