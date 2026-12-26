"""Genetic algorithm on the simplex that finds component weights maximising F2 under a precision floor."""
from data_preprocessing.config import *
from models.alert_rule import *

class GAWeights:
    """GA tìm w trên đơn hình cực đại F2 (q tốt nhất, Precision ≥ P_min): 40 cá thể, 40 thế hệ, lai lồi, đột biến Dirichlet, elitism 2."""
    def __init__(self, pop=40, gens=40, seed=0): self.pop, self.gens, self.rng = pop, gens, np.random.default_rng(seed)
    def fit(self, Rm, y, p_min):
        M = Rm.shape[1]; fit = lambda w: best_q(y, Rm @ w, p_min)[1]
        W = self.rng.dirichlet(np.ones(M), self.pop); W[:M] = np.eye(M); W[M] = 1 / M
        F = np.array([fit(w) for w in W])
        for _ in range(self.gens):
            o = np.argsort(-F); W, F = W[o], F[o]; new = [W[0], W[1]]
            while len(new) < self.pop:
                i, j = self.rng.choice(self.pop // 2, 2, replace=False); a = self.rng.random(); w = a * W[i] + (1 - a) * W[j]
                if self.rng.random() < .5: w = .8 * w + .2 * self.rng.dirichlet(np.ones(M))
                new.append(w / w.sum())
            W = np.array(new); F = np.array([fit(w) for w in W])
        self.w = W[np.argmax(F)]; return self
