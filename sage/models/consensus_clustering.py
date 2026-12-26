"""GRK-Means++ (consensus): three genetic searches, the most frequent K (smallest in a tie), averaged feature weights,
and a final K-means++ clustering with 20 restarts."""
from collections import Counter
from data_preprocessing.config import *
from models.grk_means import *


class GRKStable(GRKMeansPP):
    """Consensus version of GRK-Means++ (Section 5.2)."""
    M = 3
    def fit(self, Z, y, prev=None, final_seed=0):
        runs = [GRKMeansPP(k_range=self.k_range, seed=self.seed * 31 + j).fit(Z, y, final_seed=final_seed) for j in range(self.M)]
        ks = Counter(r.k for r in runs); top = max(ks.values()); K = min(k for k, c in ks.items() if c == top)
        self.k, self.w, self.d = K, np.mean([r.w for r in runs if r.k == K], 0), Z.shape[1]
        Zw = Z * np.sqrt(self.w); km = KMeans(K, init="k-means++", n_init=20, random_state=0).fit(Zw)
        self.labels_, self.centers_w = km.labels_, km.cluster_centers_
        d2 = ((Zw[:, None, :] - self.centers_w[None]) ** 2).sum(-1); self.T0 = np.median(d2.min(1)) + 1e-9
        self.ks = [r.k for r in runs]; return self
