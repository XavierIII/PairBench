"""Reproducible synthetic double-cold interaction benchmark."""
from functools import lru_cache
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss


class Benchmark:
    def __init__(self, seed=17):
        rng = np.random.default_rng(seed)
        self.ligands = self.entities(rng, 24)
        self.targets = self.entities(rng, 16)
        self.pairs = np.array([(i, j) for i in range(96) for j in range(64)])
        a, b = self.blocks(self.pairs)
        # Ground truth contains pair interactions and a modest ligand bias.
        logits = (a * b).sum(axis=1) / 2 + a[:, 0] * .4 - 1
        self.labels = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        self.train = (self.pairs[:, 0] < 72) & (self.pairs[:, 1] < 48)
        self.test = (self.pairs[:, 0] >= 72) & (self.pairs[:, 1] >= 48)

    @staticmethod
    def entities(rng, groups):
        centers = rng.normal(size=(groups, 8))
        return centers.repeat(4, axis=0) + rng.normal(0, .25, (groups * 4, 8))

    def blocks(self, pairs):
        return self.ligands[pairs[:, 0]], self.targets[pairs[:, 1]]

    def features(self, pairs, interaction):
        a, b = self.blocks(pairs)
        return np.column_stack((a, b, a*b)) if interaction else np.column_stack((a, b))

    def fit(self, indices, interaction=True):
        features = self.features(self.pairs[indices], interaction)
        return LogisticRegression(max_iter=500).fit(features, self.labels[indices])

    def metrics(self, model, interaction=True):
        prob = model.predict_proba(self.features(self.pairs[self.test], interaction))[:, 1]
        actual = self.labels[self.test]
        return dict(average_precision=float(average_precision_score(actual, prob)),
                    brier=float(brier_score_loss(actual, prob)))

    def replay(self, strategy):
        rng = np.random.default_rng(101)
        pool = rng.permutation(np.flatnonzero(self.train))
        seen, pool = pool[:128], pool[128:]
        history = []
        for step in range(4):
            model = self.fit(seen)
            history.append(dict(observations=len(seen), **self.metrics(model)))
            if step == 3:
                break
            scores = model.predict_proba(self.features(self.pairs[pool], True))[:, 1]
            order = (np.argsort(abs(scores - .5)) if strategy == "uncertain"
                     else rng.permutation(len(pool)))
            seen = np.r_[seen, pool[order[:64]]]
            pool = pool[order[64:]]
        return history


@lru_cache(maxsize=1)
def service():
    bench = Benchmark()
    return bench, bench.fit(bench.train)


def screen(target):
    if type(target) is not int or not 0 <= target < 64:
        raise ValueError("Expected a synthetic target ID from 0 through 63")
    bench, model = service()
    pairs = np.column_stack((np.arange(96), np.full(96, target)))
    probs = model.predict_proba(bench.features(pairs, True))[:, 1]
    return [dict(candidate=int(i), synthetic_score=float(probs[i]))
            for i in np.argsort(-probs)[:10]]


if __name__ == "__main__":
    import json
    bench = Benchmark()
    print(json.dumps(dict(prevalence=float(bench.labels[bench.test].mean()),
        additive=bench.metrics(bench.fit(bench.train, False), False),
        interaction=bench.metrics(bench.fit(bench.train)),
        random=bench.replay("random"), uncertain=bench.replay("uncertain")), indent=2))
