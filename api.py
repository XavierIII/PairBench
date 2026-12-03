import hmac
import os
import time
import logging
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from runtime import Predictor, Ranking

log = logging.getLogger("uvicorn.error")
bearer = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app):
    token = os.environ["PAIRBENCH_TOKEN"]
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        raise ValueError("Configure a random alphanumeric token of at least 32 characters")
    digest = os.environ["PAIRBENCH_SHA256"]
    predictor = Predictor(FilePath(os.environ["PAIRBENCH_MODEL"]), digest)
    app.state.token = token
    app.state.predictor = predictor
    yield


app = FastAPI(title="PairBench", version="0.2.0", lifespan=lifespan)


def authorize(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    if credentials is None or not hmac.compare_digest(
            credentials.credentials.encode(), request.app.state.token.encode()):
        raise HTTPException(401, "Invalid bearer token", headers={"WWW-Authenticate": "Bearer"})


@app.get("/ready")
def ready(request: Request):
    return {"release": request.app.state.predictor.digest}


@app.get("/synthetic/screens/{target}", response_model=Ranking, dependencies=[Depends(authorize)])
def synthetic_screen(request: Request, target: int = Path(ge=0, le=63)):
    start = time.monotonic()
    result = request.app.state.predictor.screen(target)
    log.info("screen target=%d release=%s elapsed_ms=%.2f", target, result.release,
             (time.monotonic() - start) * 1000)
    return result
