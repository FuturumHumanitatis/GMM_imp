# --- ЗАКИНЬ ЭТО С ПЕРЕЗАПИСЬЮ В model.py ---

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from kernels import compute_observables, compute_psi_matrix, compute_gradients_iso, make_aniso_fns

class GMMIsotropic:
    def __init__(self, K, xi, s, kappa2=None, g=None, entropy_reg=0.0, P=None, rho=0.1, L=0):
        self.K, self.xi, self.s = K, xi, s
        self.q, self.d = xi.shape
        self.entropy_reg = entropy_reg
        self.kappa2 = kappa2 if kappa2 is not None else np.zeros(K)
        self.g = g if g is not None else np.zeros(K)
        self.P = P
        self.rho = rho
        
        # !!! НОВОВВЕДЕНИЕ !!!
        self.L = L
        self.V = None
        self.mu, self.m, self.sigma = None, None, None

    def _init_params(self, X, seed=None):
        kmeans = KMeans(n_clusters=self.K, init='k-means++', n_init=1, random_state=seed)
        labels = kmeans.fit_predict(X)
        self.m = kmeans.cluster_centers_
        self.mu = np.full(self.K, 1.0 / self.K)
        self.sigma = np.zeros(self.K)
        for k in range(self.K):
            mask = labels == k
            if np.sum(mask) > 1:
                var = np.var(X[mask], axis=0).mean()
                self.sigma[k] = np.sqrt(var) + 1e-3
            else:
                self.sigma[k] = np.std(X) * 0.1 + 1e-3

    def fit(self, X, n_outer=10, n_inner=50, warm_start=False, verbose=False, **kwargs):
        if not warm_start or self.m is None:
            self._init_params(X, seed=kwargs.get('seed'))

        # !!! НОВОВВЕДЕНИЕ !!! Создаем матрицу проекций
        if self.L > 0 and self.P is None:
            rng_v = np.random.default_rng(kwargs.get('seed', 42))
            V_raw = rng_v.normal(0, 1, (self.d, self.L))
            self.V = V_raw / np.linalg.norm(V_raw, axis=0, keepdims=True)

        if self.P is not None:
            if self.L > 0: raise NotImplementedError("Directional kernels + aniso P not implemented yet")
            fn_z, fn_psi, fn_grad = make_aniso_fns(self.P, self.rho)
            Z_base = fn_z(X, self.xi, self.s)
        else:
            fn_psi = compute_psi_matrix
            fn_grad = compute_gradients_iso
            if self.L > 0:
                Z_base, Z_lin = compute_observables(X, self.xi, self.s, V=self.V)
            else:
                Z_base = compute_observables(X, self.xi, self.s)

        eta = np.log(self.mu + 1e-10)
        log_sigma = np.log(self.sigma + 1e-10)
        params = np.concatenate([eta, self.m.ravel(), log_sigma])
        self.loss_history =[]

        def get_M_total(mu, m, sigma):
            M_b, Psi, denom = fn_psi(mu, m, sigma, self.xi, self.s)
            if self.L > 0:
                diff = self.xi[:, None, :] - m[None, :, :]
                D_lin = -(diff @ self.V)
                E = (self.s[:, None] / denom) * Psi
                M_l = np.einsum('k,qk,qkl->ql', mu, E, D_lin)
                return M_b, M_l, Psi, denom
            return M_b, None, Psi, denom

        # Стартовый Z anchor
        M_init_base, M_init_lin, _, _ = get_M_total(self.mu, self.m, self.sigma)
        z_current_base = 0.5 * (Z_base + M_init_base)
        if self.L > 0:
            z_current_lin = 0.5 * (Z_lin + M_init_lin)

        for outer_iter in range(n_outer):
            z_fixed = (z_current_base.copy(), z_current_lin.copy()) if self.L > 0 else z_current_base.copy()

            def obj_func(params):
                p_eta = params[:self.K]
                p_m = params[self.K:self.K * (1 + self.d)].reshape(self.K, self.d)
                p_ls = params[self.K * (1 + self.d):]

                ex = np.exp(p_eta - np.max(p_eta))
                cur_mu = ex / ex.sum()
                cur_sigma = np.exp(p_ls)

                kwargs_grad = {'V': self.V} if self.P is None else {}
                g_mu, g_m, g_sig, loss = fn_grad(
                    cur_mu, p_m, cur_sigma, z_fixed, self.xi, self.s,
                    self.kappa2, self.g, **kwargs_grad
                )

                if self.entropy_reg > 0:
                    safe_mu = np.clip(cur_mu, 1e-10, None)
                    loss -= self.entropy_reg * np.sum(safe_mu * np.log(safe_mu))
                    grad_mu_entropy = -self.entropy_reg * (np.log(safe_mu) + 1.0)
                    g_mu = g_mu + grad_mu_entropy

                grad_eta = cur_mu * (g_mu - np.dot(g_mu, cur_mu))
                grad_ls = g_sig * cur_sigma
                return loss, np.concatenate([grad_eta, g_m.ravel(), grad_ls])

            res = minimize(
                obj_func, params,
                method='L-BFGS-B', jac=True,
                options={'maxiter': n_inner, 'disp': verbose}
            )
            params = res.x
            self.loss_history.append(res.fun)

            # Обновление Target (Anchor Z)
            cur_mu = (lambda e: np.exp(e - e.max()) / np.exp(e - e.max()).sum())(params[:self.K])
            cur_m = params[self.K:self.K * (1 + self.d)].reshape(self.K, self.d)
            cur_sigma = np.exp(params[self.K * (1 + self.d):])

            M_val_base, M_val_lin, _, _ = get_M_total(cur_mu, cur_m, cur_sigma)
            z_current_base = 0.5 * (Z_base + M_val_base)
            if self.L > 0:
                z_current_lin = 0.5 * (Z_lin + M_val_lin)

        self.final_loss_ = self.loss_history[-1]
        self.mu = (lambda e: np.exp(e - e.max()) / np.exp(e - e.max()).sum())(params[:self.K])
        self.m = params[self.K:self.K * (1 + self.d)].reshape(self.K, self.d)
        self.sigma = np.exp(params[self.K * (1 + self.d):])
        return self

# ... дальше методы predict_proba, log_likelihood, sample и т.д. без изменений

    def predict_proba(self, X):
        dists = cdist(X, self.m, metric='sqeuclidean')
        prec = 1.0 / (self.sigma ** 2 + 1e-15)
        norm = (2 * np.pi) ** (-self.d / 2) * (self.sigma ** -self.d)
        return (self.mu * norm * np.exp(-0.5 * dists * prec)).sum(axis=1)

    def log_likelihood(self, X):
        density = self.predict_proba(X)
        density = np.clip(density, 1e-300, None)
        return np.mean(np.log(density))

    def sample(self, n, seed=None):
        rng = np.random.default_rng(seed)
        components = rng.choice(self.K, size=n, p=self.mu)
        X_sample = np.zeros((n, self.d))
        for k in range(self.K):
            mask = components == k
            n_k = mask.sum()
            if n_k > 0:
                X_sample[mask] = rng.normal(
                    loc=self.m[k], scale=self.sigma[k], size=(n_k, self.d)
                )
        return X_sample

    @property
    def active_components(self, threshold=1e-3):
        return int(np.sum(self.mu > threshold))

    def get_params(self):
        return {'mu': self.mu.copy(), 'm': self.m.copy(), 'sigma': self.sigma.copy(), 'K': self.K}

    def __repr__(self):
        return f"GMMIsotropic(K={self.K}, d={self.d}, q={self.q}, active={self.active_components})"