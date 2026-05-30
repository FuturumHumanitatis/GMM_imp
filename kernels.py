# --- ЗАКИНЬ ЭТО С ПЕРЕЗАПИСЬЮ В kernels.py ---

import numpy as np
from scipy.spatial.distance import cdist

def kernel_at_data(X, xi, s, batch_size=2000):
    n = X.shape[0]
    q = xi.shape[0]
    K_mat = np.zeros((n, q), dtype=np.float64)
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        dists = cdist(X[i:end], xi, metric='sqeuclidean')
        K_mat[i:end] = np.exp(-dists / (2.0 * s[None, :]**2))
    return K_mat

def compute_observables(X, xi, s, V=None):
    """
    !!! НОВОВВЕДЕНИЕ !!!
    Если передана матрица случайных направлений V (d x L), 
    функция возвращает и базовые, и направленные (линейные) эмпирические моменты.
    """
    n = X.shape[0]
    q = xi.shape[0]
    z_base = np.zeros(q)
    
    if V is not None:
        L_dim = V.shape[1]
        z_lin = np.zeros((q, L_dim))
        
    batch_size = 2000
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        X_batch = X[i:end]
        
        # Разница X_i - \xi_j
        diff = X_batch[:, None, :] - xi[None, :, :]  # (B, q, d)
        dists = np.sum(diff**2, axis=-1)
        exp_term = np.exp(-dists / (2.0 * s[None, :]**2))  # (B, q)
        z_base += exp_term.sum(axis=0)
        
        if V is not None:
            # Линейная часть: <(X_i - \xi_j)/s_j, V> * exp(...)
            diff_scaled = diff / s[None, :, None]
            proj = diff_scaled @ V  # (B, q, d) @ (d, L) -> (B, q, L)
            z_lin += np.sum(proj * exp_term[:, :, None], axis=0)
            
    z_base /= n
    if V is not None:
        z_lin /= n
        return z_base, z_lin
    return z_base

def compute_psi_matrix(mu, m, sigma, xi, s):
    d = xi.shape[1]
    s2 = s**2
    sigma2 = sigma**2
    denom = sigma2[None, :] + s2[:, None] # (q, K)
    dist_sq = cdist(xi, m, metric='sqeuclidean') # (q, K)
    log_psi = (d / 2.0) * np.log(s2[:, None] / denom) - dist_sq / (2.0 * denom)
    Psi = np.exp(log_psi)
    return Psi @ mu, Psi, denom

def compute_gradients_iso(mu, m, sigma, z_star, xi, s, kappa2, g, V=None):
    """
    !!! НОВОВВЕДЕНИЕ !!!
    Вычисляет градиенты для Loss-функции. Если V передано, 
    считает аналитические градиенты для базовой и линейной частей одновременно (векторизованно).
    """
    q, d = xi.shape
    K = len(mu)
    M_base, Psi, denom = compute_psi_matrix(mu, m, sigma, xi, s)
    
    if V is None:
        res = M_base - z_star
        grad_mu = Psi.T @ res + kappa2 * mu
        res_psi_weight = (res[:, None] * Psi) / denom 
        diff = xi[:, None, :] - m[None, :, :] 
        grad_m = mu[:, None] * np.einsum('qk,qkd->kd', res_psi_weight, diff) + g[:, None] * m
        dist_sq = np.sum(diff**2, axis=-1)
        d_psi_dsigma = Psi * ((dist_sq / denom**2) - (d / denom)) * sigma[None, :]
        grad_sigma = (res[None, :] @ d_psi_dsigma).ravel() * mu
        loss = 0.5 * np.sum(res**2) + 0.5 * np.sum(kappa2 * mu**2) + 0.5 * np.sum(g * np.sum(m**2, axis=1))
        return grad_mu, grad_m, grad_sigma, loss

    # === РЕЖИМ С НАПРАВЛЕННЫМИ ЯДРАМИ ===
    z_star_base, z_star_lin = z_star
    res_base = M_base - z_star_base
    
    # 1. Считаем теоретические моменты M_lin
    diff = xi[:, None, :] - m[None, :, :] # (q, K, d)
    D_lin = -(diff @ V)                   # <m_k - xi_j, v_l> shape (q, K, L)
    E = (s[:, None] / denom) * Psi        # (q, K)
    M_lin = np.einsum('k,qk,qkl->ql', mu, E, D_lin)
    res_lin = M_lin - z_star_lin          # (q, L)

    # 2. Градиенты от Базовой части
    grad_mu_base = Psi.T @ res_base
    res_psi_weight = (res_base[:, None] * Psi) / denom
    grad_m_base = mu[:, None] * np.einsum('qk,qkd->kd', res_psi_weight, diff)
    dist_sq = np.sum(diff**2, axis=-1)
    d_psi_dsigma = Psi * ((dist_sq / denom**2) - (d / denom)) * sigma[None, :]
    grad_sigma_base = (res_base[None, :] @ d_psi_dsigma).ravel() * mu

    # 3. Градиенты от Линейной части
    grad_mu_lin = np.einsum('ql,qk,qkl->k', res_lin, E, D_lin)
    
    RD = np.einsum('ql,qkl->qk', res_lin, D_lin) # (q, K)
    R_V = res_lin @ V.T                          # (q, d)
    grad_m_lin = mu[:, None] * (np.einsum('qk,qkd->kd', E * (RD / denom), diff) + np.einsum('qk,qd->kd', E, R_V))
    
    dE_dsigma = E * sigma[None, :] * (dist_sq / (denom**2) - (d + 2) / denom)
    grad_sigma_lin = mu * np.sum(dE_dsigma * RD, axis=0)

    # 4. Объединяем градиенты
    grad_mu = grad_mu_base + grad_mu_lin + kappa2 * mu
    grad_m = grad_m_base + grad_m_lin + g[:, None] * m
    grad_sigma = grad_sigma_base + grad_sigma_lin
    
    loss = 0.5 * np.sum(res_base**2) + 0.5 * np.sum(res_lin**2) + 0.5 * np.sum(kappa2 * mu**2) + 0.5 * np.sum(g * np.sum(m**2, axis=1))
    
    return grad_mu, grad_m, grad_sigma, loss

# ... дальше в kernels.py оставь свои анизотропные функции без изменений ...


# =============================================================================
# АНИЗОТРОПНОЕ ЯДРО (Раздел 2 из gaussian_mixture2)
# =============================================================================

def psi_aniso(C, s, rho, P, m, sigma):
    """
    Замкнутая формула для анизотропного ядра с проектором P.

    Ядро в пространстве:
        ψ_j(x) = exp(-1/(2s) · (||P(x-C)||² + ρ||Q(x-C)||²))
    где Q = I - P — ортогональный проектор.

    Замкнутая формула (Лемма 1, gaussian_mixture2):
        ψ(m, σ) = (1 + σ²/s)^(-r/2) · (1 + ρσ²/s)^(-(d-r)/2)
                  · exp(-||Δ_∥||² / (2(s + σ²)) - ρ||Δ_⊥||² / (2(s + ρσ²)))
    где Δ = m - C, Δ_∥ = PΔ, Δ_⊥ = QΔ, r = rank(P).

    При ρ=1 и P=I совпадает с изотропным ядром (s здесь — не s², а s_j сам по себе).

    Параметры:
        C     : центр тестовой функции, shape (d,)
        s     : масштаб (скаляр) — параметр в матрице A = (1/s)(P + ρQ)
        rho   : коэффициент анизотропии, ρ ∈ (0, 1]
        P     : матрица-проектор, shape (d, d)
        m     : центр компоненты, shape (d,)
        sigma : стандартное отклонение (скаляр)

    Возвращает:
        Значение ψ (скаляр)
    """
    d = C.shape[0]
    Q = np.eye(d) - P
    r = int(np.round(np.trace(P)))  # ранг проектора

    Delta = m - C
    Delta_par = P @ Delta   # проекция вдоль подпространства P
    Delta_perp = Q @ Delta  # проекция на ортогональное дополнение

    sigma2 = sigma**2

    # Нормировочные множители
    factor_par  = (1.0 + sigma2 / s) ** (-r / 2.0)
    factor_perp = (1.0 + rho * sigma2 / s) ** (-(d - r) / 2.0)

    # Показатель экспоненты
    exp_par  = np.dot(Delta_par, Delta_par)  / (2.0 * (s + sigma2))
    exp_perp = rho * np.dot(Delta_perp, Delta_perp) / (2.0 * (s + rho * sigma2))

    return factor_par * factor_perp * np.exp(-exp_par - exp_perp)


def dpsi_aniso_dm(C, s, rho, P, m, sigma):
    """
    Градиент анизотропного ψ(m, σ) по m.

    ∂ψ/∂m = ψ · (P(C-m)/(s+σ²) + ρQ(C-m)/(s+ρσ²))
    """
    d = C.shape[0]
    Q = np.eye(d) - P
    psi_val = psi_aniso(C, s, rho, P, m, sigma)
    sigma2 = sigma**2
    delta = C - m  # ξ - m (направление к центру тест-функции)

    grad = psi_val * (P @ delta / (s + sigma2) + rho * Q @ delta / (s + rho * sigma2))
    return grad


def dpsi_aniso_dsigma(C, s, rho, P, m, sigma):
    """
    Градиент анизотропного ψ(m, σ) по σ.

    Получается дифференцированием log ψ по σ.
    """
    d = C.shape[0]
    Q = np.eye(d) - P
    r = int(np.round(np.trace(P)))
    psi_val = psi_aniso(C, s, rho, P, m, sigma)

    Delta = m - C
    Delta_par = P @ Delta
    Delta_perp = Q @ Delta
    sigma2 = sigma**2

    # d(log ψ)/dσ
    dlog = (
        -r * sigma / (s + sigma2)
        - (d - r) * rho * sigma / (s + rho * sigma2)
        + np.dot(Delta_par, Delta_par) * sigma / (s + sigma2)**2
        + rho**2 * np.dot(Delta_perp, Delta_perp) * sigma / (s + rho * sigma2)**2
    )
    return psi_val * dlog


def make_aniso_kernel_fn(P, rho=0.1):
    """
    Фабричная функция: возвращает изотропную функцию psi_matrix,
    но с анизотропным ядром (для удобства подключения к модели).

    Параметры:
        P   : матрица-проектор, shape (d, d)
        rho : коэффициент анизотропии

    Возвращает:
        функцию compute_psi_matrix_aniso(mu, m, sigma, xi, s) с той же сигнатурой
    """
    def compute_psi_matrix_aniso(mu, m, sigma, xi, s):
        """
        Аналог compute_psi_matrix для анизотропного ядра.

        Параметры:
            mu    : shape (K,)
            m     : shape (K, d)
            sigma : shape (K,)
            xi    : shape (q, d)
            s     : shape (q,)

        Возвращает:
            M   : shape (q,)
            Psi : shape (q, K)
            aux : None (нет простого «denom», оставляем None)
        """
        q = xi.shape[0]
        K = m.shape[0]
        Psi = np.zeros((q, K))

        # Считаем поэлементно — для анизотропного ядра нет простой матричной формы
        for j in range(q):
            for k in range(K):
                Psi[j, k] = psi_aniso(xi[j], s[j], rho, P, m[k], sigma[k])

        M = Psi @ mu
        return M, Psi, None

    return compute_psi_matrix_aniso


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ РАЗМЕЩЕНИЯ ТЕСТОВЫХ ТОЧЕК
# =============================================================================

def make_test_points_grid(d, n_per_dim, x_min, x_max, s=None):
    """
    Размещает тестовые точки на равномерной сетке (только для d=1,2,3).

    Параметры:
        d         : размерность
        n_per_dim : количество точек вдоль каждого измерения
        x_min     : нижняя граница (скаляр или array (d,))
        x_max     : верхняя граница
        s         : масштаб (если None — шаг сетки)

    Возвращает:
        xi : shape (q, d)
        s  : shape (q,)  — одинаковые масштабы
    """
    # Создаём линейные отрезки по каждому измерению
    axes = [np.linspace(x_min, x_max, n_per_dim) for _ in range(d)]
    # Декартово произведение — сетка точек
    grids = np.meshgrid(*axes, indexing='ij')
    xi = np.stack([g.ravel() for g in grids], axis=1)  # (q, d)

    # Масштаб по умолчанию — шаг сетки (чтобы соседние точки перекрывались)
    if s is None:
        step = (x_max - x_min) / max(n_per_dim - 1, 1)
        s = np.full(xi.shape[0], step)

    return xi, s


def make_test_points_random(d, q, X_data, scale_factor=0.15, seed=None):
    """
    Размещает q тестовых точек случайно — выборкой из данных.

    Параметры:
        d            : размерность
        q            : количество тестовых точек
        X_data       : данные для определения области, shape (n, d)
        scale_factor : множитель к стандартному отклонению данных
        seed         : для воспроизводимости

    Возвращает:
        xi : shape (q, d)
        s  : shape (q,)
    """
    rng = np.random.default_rng(seed)

    # Центры тестовых функций — случайная подвыборка из данных
    idx = rng.choice(len(X_data), size=q, replace=(q > len(X_data)))
    # xi = X_data[idx]
    xi = X_data

    # Масштаб — медианная ширина (правило большого пальца)
    data_std = np.std(X_data)
    s = np.full(q, scale_factor * data_std)

    return xi, s

def make_test_points_data_dependent(X_data, noise_std=0.15, scale_factor=0.4, seed=None):
    """
    Тестовые точки ξ_i = X_i + ε_i, ε_i ~ N(0, noise_std²·I).
    q = n (каждое наблюдение порождает одну тестовую функцию).
    """
    rng = np.random.default_rng(seed)
    n, d = X_data.shape
    
    # Гауссов шум вокруг каждого наблюдения
    xi = X_data + rng.normal(0, noise_std, size=(n, d))
    
    # Масштаб s — медианное расстояние до ближайшего соседа * scale_factor
    # (это типичный "радиус" локальной окрестности)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(X_data)
    dists, _ = nn.kneighbors(X_data)
    median_dist = np.median(dists[:, 1])
    s = np.full(n, scale_factor * max(median_dist, 1e-6))
    
    return xi, s


def make_aniso_fns(P, rho=0.1):
    """
    Возвращает полностью векторизованные функции для анизотропного ядра:
    (compute_psi_matrix_aniso, compute_gradients_aniso)
    """
    d_dim = P.shape[0]
    r = int(np.round(np.trace(P)))

    def compute_z_aniso(X, xi, s):
        # Проекции данных и тестовых точек
        X_P = X @ P
        xi_P = xi @ P
        X_Q = X - X_P
        xi_Q = xi - xi_P
        
        # Эффективное вычисление квадратов расстояний без больших 3D матриц
        dist_P_sq = np.maximum(
            np.sum(X_P**2, axis=1)[:, None] + np.sum(xi_P**2, axis=1)[None, :] - 2 * (X_P @ xi_P.T), 0
        )
        dist_Q_sq = np.maximum(
            np.sum(X_Q**2, axis=1)[:, None] + np.sum(xi_Q**2, axis=1)[None, :] - 2 * (X_Q @ xi_Q.T), 0
        )
        
        s2 = s**2
        exponent = -dist_P_sq / (2.0 * s2[None, :]) - rho * dist_Q_sq / (2.0 * s2[None, :])
        return np.exp(exponent).mean(axis=0)

    def compute_psi_matrix_aniso(mu, m, sigma, xi, s):
        s2 = s**2
        sigma2 = sigma**2
        
        # Тензор расстояний: (q, K, d)
        Delta = xi[:, None, :] - m[None, :, :]
        Delta_par = np.dot(Delta, P)
        Delta_perp = Delta - Delta_par
        
        norm_par_sq = np.sum(Delta_par**2, axis=-1)
        norm_perp_sq = np.sum(Delta_perp**2, axis=-1)
        
        term_par = sigma2[None, :] / s2[:, None]
        term_perp = rho * term_par
        
        factor_par = (1.0 + term_par) ** (-r / 2.0)
        factor_perp = (1.0 + term_perp) ** (-(d_dim - r) / 2.0)
        
        denom_par = s2[:, None] + sigma2[None, :]
        denom_perp = s2[:, None] + rho * sigma2[None, :]
        
        exp_par = norm_par_sq / (2.0 * denom_par)
        exp_perp = rho * norm_perp_sq / (2.0 * denom_perp)
        
        Psi = factor_par * factor_perp * np.exp(-exp_par - exp_perp)
        M = Psi @ mu
        return M, Psi, None

    def compute_gradients_aniso(mu, m, sigma, z, xi, s, kappa2, g):
        M, Psi, _ = compute_psi_matrix_aniso(mu, m, sigma, xi, s)
        res = M - z
        
        loss_fit = 0.5 * np.dot(res, res)
        loss_reg_mu = 0.5 * np.sum(kappa2 * mu**2)
        loss_reg_m  = 0.5 * np.sum(g * np.sum(m**2, axis=1))
        loss = loss_fit + loss_reg_mu + loss_reg_m
        
        grad_mu = Psi.T @ res + kappa2 * mu
        
        s2 = s**2
        sigma2 = sigma**2
        
        Delta = xi[:, None, :] - m[None, :, :]
        Delta_par = np.dot(Delta, P)
        Delta_perp = Delta - Delta_par
        
        norm_par_sq = np.sum(Delta_par**2, axis=-1)
        norm_perp_sq = np.sum(Delta_perp**2, axis=-1)
        
        denom_par = s2[:, None] + sigma2[None, :]
        denom_perp = s2[:, None] + rho * sigma2[None, :]
        
        res_Psi = res[:, None] * Psi
        weight_par = res_Psi / denom_par
        weight_perp = res_Psi * rho / denom_perp
        
        # Эффективная свертка по батчу q
        grad_m_par = np.einsum('qk,qkd->kd', weight_par, Delta_par)
        grad_m_perp = np.einsum('qk,qkd->kd', weight_perp, Delta_perp)
        
        grad_m = mu[:, None] * (grad_m_par + grad_m_perp) + g[:, None] * m
        
        dlog_dsigma = (
            -r * sigma[None, :] / denom_par
            - (d_dim - r) * rho * sigma[None, :] / denom_perp
            + norm_par_sq * sigma[None, :] / denom_par**2
            + (rho**2) * norm_perp_sq * sigma[None, :] / denom_perp**2
        )
        
        dpsi_dsigma = Psi * dlog_dsigma
        grad_sigma = mu * (res[:, None] * dpsi_dsigma).sum(axis=0)
        
        return grad_mu, grad_m, grad_sigma, loss

    return compute_z_aniso, compute_psi_matrix_aniso, compute_gradients_aniso


# Добавьте это в конец kernels.py

def generate_projection_matrix(d, r, seed=None):
    """
    Создает случайную ортогональную матрицу-проектор P ранга r.
    """
    rng = np.random.default_rng(seed)
    # Случайная матрица, находим ортонормированный базис через QR-разложение
    W = rng.normal(0, 1, (d, r))
    Q_mat, _ = np.linalg.qr(W)
    # Матрица проекции P = Q * Q^T
    P = Q_mat @ Q_mat.T
    return P

def make_test_points_multiscale(X_data, q=200, scale_multipliers=[0.3, 1.0, 3.0], seed=None):
    """
    Выбирает q случайных точек и для каждой создает несколько тестовых функций
    с разными масштабами (малый, средний, большой).
    Итоговое количество тестовых функций: q * len(scale_multipliers).
    """
    rng = np.random.default_rng(seed)
    n, d = X_data.shape
    
    # Выбираем базовые центры
    idx = rng.choice(n, size=min(q, n), replace=False)
    xi_base = X_data[idx]
    
    # Находим медианное расстояние до соседа для "базового" масштаба
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(X_data)
    dists, _ = nn.kneighbors(xi_base)
    base_s = np.maximum(dists[:, 1], 1e-5) # Защита от нулевых дистанций
    
    xi_all = []
    s_all =[]
    
    for mult in scale_multipliers:
        # Добавляем небольшой шум к центрам для каждого масштаба
        # (чтобы избежать идеального перекрытия и вырожденности)
        noise = rng.normal(0, 0.05 * np.mean(base_s), size=xi_base.shape)
        xi_all.append(xi_base + noise)
        s_all.append(base_s * mult)
        
    return np.vstack(xi_all), np.concatenate(s_all)


