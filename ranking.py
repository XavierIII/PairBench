"""Target-conditioned ranking objective and toy latent proposal model."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from model import Benchmark


def train_ranker(bench):
    rng = np.random.default_rng(13)
    differences = []
    for target in range(48):
        rows = np.flatnonzero(bench.train & (bench.pairs[:, 1] == target))
        pos, neg = (rows[bench.labels[rows] == label] for label in (1, 0))
        if len(pos) and len(neg):
            chosen = [rng.choice(group, size=64) for group in (pos, neg)]
            good, bad = [bench.features(bench.pairs[idx], True) for idx in chosen]
            differences.extend(good - bad)
    delta = np.array(differences)
    return LogisticRegression(fit_intercept=False).fit(
        np.vstack((delta, -delta)), np.repeat([1, 0], len(delta)))


def propose_vector(bench, target, seed=23):
    # Conditional ridge regression on positive observations, Gaussian residual model.
    positive = bench.train & (bench.labels == 1)
    ligand, protein = bench.blocks(bench.pairs[positive])
    design = np.column_stack((np.ones(len(protein)), protein))
    coef = np.linalg.solve(design.T @ design + np.eye(9), design.T @ ligand)
    mean = np.r_[1, bench.targets[target]] @ coef
    covariance = np.cov((ligand - design @ coef).T)
    return np.random.default_rng(seed).multivariate_normal(mean, covariance)


if __name__ == "__main__":
    b = Benchmark()
    ranker = train_ranker(b)
    scores = ranker.decision_function(b.features(b.pairs[b.test], True))
    print("Pooled double-cold average precision:", average_precision_score(b.labels[b.test], scores))
    print("Synthetic descriptor sample:", propose_vector(b, 60))
