"""GRK-Means++ (risk-oriented clustering with a genetic search over K and feature weights) and the calibrated cluster risk rho(x)."""
from data_preprocessing.config import *
from models.alert_rule import *

class GRKMeansPP:
    """Fit(θ) = λ·Sil_w + (1−λ)·η²_risk − γ·k − Phạt(cụm < 3%), θ = (k, w), d_w(x, c) = Σ_j w_j (z_j − c_j)².
    Tuần 4: mẫu con cho GA được rút PHÂN TẦNG theo nhãn (giữ đúng tỷ lệ nguy cơ) để ước lượng η² ít nhiễu hơn."""
    def __init__(self, k_range=(3, 8), pop=18, gens=15, lam=0.35, gamma=0.003, sample=3000, seed=0, stratified=False):
        self.k_range, self.pop, self.gens, self.lam, self.gamma = k_range, pop, gens, lam, gamma
        self.sample, self.seed, self.stratified = sample, seed, stratified; self.rng = np.random.default_rng(seed)

    def _fitness(self, Zs, ys, k, w, sil_idx):
        Zw = Zs * np.sqrt(w)
        lab = KMeans(k, init="k-means++", n_init=2, max_iter=150, random_state=int(self.rng.integers(1e6))).fit(Zw).labels_
        share = np.bincount(lab, minlength=k) / len(lab)
        sil = silhouette_score(Zw[sil_idx], lab[sil_idx]) if len(np.unique(lab[sil_idx])) > 1 else -1
        yb = ys.mean(); ssb = sum((lab == j).sum() * (ys[lab == j].mean() - yb) ** 2 for j in range(k) if (lab == j).any())
        eta2 = ssb / max(1e-12, ((ys - yb) ** 2).sum())
        return self.lam * sil + (1 - self.lam) * eta2 - self.gamma * k - (1.0 if share.min() < 0.03 else 0.0), sil, eta2

    def _subsample(self, y):
        n = len(y); m = min(self.sample, n)
        if not self.stratified or m == n: return self.rng.choice(n, m, replace=False)
        idx = []
        for c in (0, 1):
            pool = np.where(y == c)[0]; idx.append(self.rng.choice(pool, int(round(m * len(pool) / n)), replace=False))
        return np.concatenate(idx)

    def fit(self, Z, y, prev=None, final_seed=0):
        n, d = Z.shape; self.d = d
        idx = self._subsample(y); Zs, ys = Z[idx], y[idx]
        sil_idx = self.rng.choice(len(idx), min(1500, len(idx)), replace=False)
        P = [(int(self.rng.integers(self.k_range[0], self.k_range[1] + 1)), self.rng.uniform(0.2, 1, d)) for _ in range(self.pop)]
        if prev is not None and prev.d == d: P[0] = (prev.k, prev.w.copy())                   # khởi tạo ấm từ mốc trước
        E = [self._fitness(Zs, ys, k, w, sil_idx) for k, w in P]
        for _ in range(self.gens):
            fit = np.array([e[0] for e in E]); o = np.argsort(-fit); nP, nE = [P[o[0]], P[o[1]]], [E[o[0]], E[o[1]]]
            while len(nP) < self.pop:
                def tour():
                    c = self.rng.choice(self.pop, 3, replace=False); return P[c[np.argmax(fit[c])]]
                (k1, w1), (k2, w2) = tour(), tour()
                w = np.where(self.rng.random(d) < 0.5, w1, w2); k = k1 if self.rng.random() < 0.5 else k2
                w = np.clip(w + (self.rng.random(d) < 0.3) * self.rng.normal(0, 0.15, d), 0.05, 1)
                if self.rng.random() < 0.25: k = int(np.clip(k + self.rng.choice([-1, 1]), *self.k_range))
                nP.append((k, w)); nE.append(self._fitness(Zs, ys, k, w, sil_idx))
            P, E = nP, nE
        fit = np.array([e[0] for e in E]); b = int(np.argmax(fit))
        self.k, self.w = P[b]; self.best_fit, self.sil, self.eta2 = E[b]
        Zw = Z * np.sqrt(self.w)
        km = KMeans(self.k, init="k-means++", n_init=5, random_state=final_seed).fit(Zw)
        self.labels_ = km.labels_; self.centers_w = km.cluster_centers_
        d2 = ((Zw[:, None, :] - self.centers_w[None]) ** 2).sum(-1); self.T0 = np.median(d2.min(1)) + 1e-9
        return self

    def d2(self, Z):
        Zw = Z * np.sqrt(self.w); return ((Zw[:, None, :] - self.centers_w[None]) ** 2).sum(-1)
    def predict(self, Z): return self.d2(Z).argmin(1)
    def soft(self, Z, T):
        a = -self.d2(Z) / T; a -= a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)



TAU_GRID, M_GRID = (0.25, 0.5, 1.0, 2.0, 4.0), (5, 10, 20, 50, 100)
def pi_of(lab, y, K, m):
    n = np.bincount(lab, minlength=K); pos = np.bincount(lab, weights=y, minlength=K); return (pos + m * y.mean()) / (n + m)

def calibrate(g, Ztr, y, splits):
    """(T*, m*) = argmin log-loss của ρ out-of-fold trên train; T = τ·T0 (T0 = trung vị khoảng cách tới tâm gần nhất)."""
    best = None
    for tau in TAU_GRID:
        s = g.soft(Ztr, tau * g.T0)
        for m in M_GRID:
            r = np.zeros(len(y))
            for a, b in splits: r[b] = s[b] @ pi_of(g.labels_[a], y[a], g.k, m)
            r = np.clip(r, 1e-6, 1 - 1e-6); ll = -np.mean(y * np.log(r) + (1 - y) * np.log(1 - r))
            if best is None or ll < best[0]: best = (ll, tau, m)
    return best[1] * g.T0, best[2]
