"""Data-only release format and inference. No training dependencies."""
import hashlib
import hmac
import json
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Candidate(BaseModel):
    candidate: int
    synthetic_score: float = Field(ge=0, le=1)


class Ranking(BaseModel):
    target: int
    domain: str = "synthetic"
    release: str
    ranking: list[Candidate]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    schema_version: int
    candidates: list[list[float]]
    targets: list[list[float]]
    weights: list[float]
    intercept: float


class Predictor:
    def __init__(self, path: Path, digest: str):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Expected a SHA-256 release digest")
        with path.open("rb") as source:
            raw = source.read(1_000_001)
        if len(raw) > 1_000_000 or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), digest):
            raise ValueError("Release integrity check failed")
        data = Payload.model_validate(json.loads(raw))
        self.candidates = np.asarray(data.candidates)
        self.targets = np.asarray(data.targets)
        self.weights = np.asarray(data.weights)
        self.intercept = data.intercept
        self.digest = digest
        if (data.schema_version != 1 or self.candidates.shape != (96, 8)
                or self.targets.shape != (64, 8) or self.weights.shape != (24,)):
            raise ValueError("Unsupported release schema or tensor dimensions")

    def screen(self, target: int) -> Ranking:
        b = self.targets[target]
        w1, w2, cross = np.split(self.weights, 3)
        logits = self.candidates @ (w1 + cross * b) + b @ w2 + self.intercept
        scores = np.exp(-np.logaddexp(0, -logits))
        indices = np.argsort(-scores, kind="stable")[:10]
        return Ranking(target=target, release=self.digest, ranking=[
            Candidate(candidate=int(i), synthetic_score=float(scores[i])) for i in indices])
