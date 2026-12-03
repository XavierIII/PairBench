import os

import httpx
from mcp.server.fastmcp import FastMCP

from runtime import Ranking

server = FastMCP("PairBench")


@server.tool()
def screen_demo(target: int) -> dict:
    """Rank ten synthetic candidates for one target (0–63). Scores refer to the identified release."""
    if not 0 <= target < 64:
        raise ValueError("Target must be between 0 and 63")
    url = os.environ.get("PAIRBENCH_API", "http://127.0.0.1:8000").rstrip("/")
    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(f"{url}/synthetic/screens/{target}",
                              headers={"Authorization": "Bearer " + os.environ["PAIRBENCH_TOKEN"]})
        response.raise_for_status()
    return Ranking.model_validate(response.json()).model_dump()


if __name__ == "__main__":
    server.run()
