import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from api import app
from model import Benchmark
from runtime import Predictor
from train import publish


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = publish(self.root)
        self.token = "abcd" * 12
        env = patch.dict(os.environ, PAIRBENCH_MODEL=str(self.path),
                         PAIRBENCH_SHA256=self.path.stem, PAIRBENCH_TOKEN=self.token)
        env.start()
        self.addCleanup(env.stop)

    def test_groups_disjoint(self):
        bench = Benchmark()
        for col in (0, 1):
            train = set(bench.pairs[bench.train, col] // 4)
            test = set(bench.pairs[bench.test, col] // 4)
            self.assertTrue(train.isdisjoint(test))

    def test_concurrent_publication(self):
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(publish, [self.root]*2)), [self.path]*2)

    def test_corruption_blocks_startup(self):
        self.path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "integrity"), TestClient(app):
            pass

    def test_secret_required(self):
        with patch.dict(os.environ, PAIRBENCH_TOKEN="short"):
            with self.assertRaises(ValueError), TestClient(app):
                pass

    def test_all_rankings_match_trainer(self):
        bench = Benchmark()
        fitted = bench.fit(bench.train)
        predictor = Predictor(self.path, self.path.stem)
        for target in range(64):
            pairs = np.column_stack((np.arange(96), np.full(96, target)))
            prob = fitted.predict_proba(bench.features(pairs, True))[:, 1]
            rows = predictor.screen(target).ranking
            expected = np.argsort(-prob, kind="stable")[:10]
            np.testing.assert_array_equal([r.candidate for r in rows], expected)
            np.testing.assert_allclose([r.synthetic_score for r in rows], prob[expected])

    def test_http(self):
        with TestClient(app) as client:
            path = "/synthetic/screens/60"
            for headers in ({}, {"Authorization": "Bearer incorrect"}):
                self.assertEqual(client.get(path, headers=headers).status_code, 401)
            client.headers["Authorization"] = "Bearer " + self.token
            self.assertEqual(client.get("/synthetic/screens/64").status_code, 422)
            self.assertEqual(client.get(path).json()["release"], self.path.stem)
            self.assertEqual(client.get("/ready").status_code, 200)
