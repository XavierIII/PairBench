# PairBench
A reproducible engineering work sample for structure-free pair prediction. All IDs and descriptors are simulated. The conditional generator samples eight-dimensional vectors, with no chemical decoder.

## Run release 0.2

From the repository root on Linux with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python smoke.py
export PAIRBENCH_MODEL=$(python train.py releases)
export PAIRBENCH_SHA256=$(basename "$PAIRBENCH_MODEL" .json)
export PAIRBENCH_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
uvicorn api:app --host 127.0.0.1
```

Use the generated token in the Swagger UI at /docs or send an Authorization header with the Bearer scheme. The stdio MCP server runs with `python agent.py` and needs the same token. PAIRBENCH_API defaults to the local API. Use a trusted HTTPS endpoint for a remote deployment. The smoke test provisions ephemeral credentials and tests MCP initialization, tool discovery, a successful call and invalid input.

## Release and rollback

Each offline fit writes a data-only JSON artifact named by its SHA-256 digest. The API verifies a separately configured digest and tensor schema before accepting traffic. It never trains or loads executable model objects. Pin a reviewed digest in the deployment configuration, inject the token from the host secret manager, and roll out a new revision only after /ready succeeds. Roll back by restoring the previous image and release digest together. Scores carry their release digest. Restrict network access to the service and terminate TLS at the ingress. Authentication is service-level with one shared credential.

The included Dockerfile serves the bundled release with only inference dependencies. CI runs tests, builds the image and exercises it read-only as a non-root user. Locally run `docker build -t pairbench .`, then `docker run --rm --read-only -p 127.0.0.1:8000:8000 -e PAIRBENCH_TOKEN -e PAIRBENCH_MODEL -e PAIRBENCH_SHA256 pairbench` after setting the variables above. Rebuild after generating a release. For independent benchmark replay use `python model.py` and `python ranking.py`. The Git bundle contains the release history and can be cloned with `git clone PairBench.bundle checkout`.

## Benchmark and interpretation
The 96 synthetic candidates form 24 groups and the 64 targets form 16 groups. Training sees 18 candidate groups and 12 target groups. The 384 test pairs come entirely from the six and four remaining groups. Mixed quadrants are excluded. The additive baseline uses both entity vectors. The interaction head adds coordinatewise products. Both minimize regularized binary log loss. ranking.py trains on paired differences within targets, which sacrifices absolute probability calibration. Its conditional Gaussian generator fits positive training pairs only.

The simulator itself uses coordinatewise products to generate labels, so the interaction model has a known architectural advantage. Reported pooled scores can conceal poor rankings for individual targets. Group exclusivity here tests the split implementation. A real benchmark would require curated assay endpoints, molecular scaffold and protein homology groups, an untouched temporal cohort, and uncertainty intervals across groups. To compare docking and co-folding fairly, report accuracy on the same eligible pairs plus coverage over the entire test set. No structural comparator has been run.

## Acquisition replay
Both strategies start from the same 128 labels and acquire three batches of 64. Random acquisition and proximity to probability 0.5 compete at equal budgets. Held-out labels serve only for evaluation. See results.json. The final uncertainty-selected batch decreased average precision despite improving Brier score. Before a prospective round, record the frozen model version, ranked panel, selection rule, controls and scientist approval. Capture blinded observations including failed or inconclusive measurements as separate outcomes, then score the frozen predictions before any retraining. No prospective experiment has been conducted.

## Deployment scope
The included container recipe is a local deployment starting point. Real proteome data ingestion, molecular generation, independent assay validation, authenticated hosted endpoints, and production cloud training are outside this prototype.
