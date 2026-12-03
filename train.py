"""Offline fit and atomic publication to a content-addressed release directory."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from model import Benchmark


def publish(directory: Path) -> Path:
    bench = Benchmark()
    model = bench.fit(bench.train)
    raw = json.dumps(dict(schema_version=1, candidates=bench.ligands.tolist(),
                          targets=bench.targets.tolist(), weights=model.coef_[0].tolist(),
                          intercept=float(model.intercept_[0])), allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (digest + ".json")
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.chmod(tmp.name, 0o644)
        try:
            os.link(tmp.name, destination)
        except FileExistsError:
            if destination.read_bytes() != raw:
                raise ValueError("Conflicting release on disk")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(publish(parser.parse_args().directory))
