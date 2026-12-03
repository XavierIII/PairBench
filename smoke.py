"""Start real HTTP and MCP processes and verify a tool call through both."""
import asyncio
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from train import publish


async def exercise(env):
    params = StdioServerParameters(command=sys.executable, args=["agent.py"], env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        assert "screen_demo" in [t.name for t in (await client.list_tools()).tools]
        result = await client.call_tool("screen_demo", {"target": 60})
        assert not result.isError, result.content
        expected = httpx.get(trust_env=False, url=env["PAIRBENCH_API"] + "/synthetic/screens/60",
                             headers={"Authorization": "Bearer " + env["PAIRBENCH_TOKEN"]}).json()
        import json
        assert json.loads(result.content[0].text) == expected
        assert (await client.call_tool("screen_demo", {"target": 64})).isError


def main():
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        path = publish(Path(tmp))
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        env = dict(os.environ, PAIRBENCH_TOKEN=secrets.token_hex(32), PAIRBENCH_MODEL=str(path),
                   PAIRBENCH_SHA256=path.stem, PAIRBENCH_API=f"http://127.0.0.1:{sock.getsockname()[1]}")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--fd", str(sock.fileno())],
                                env=env, pass_fds=(sock.fileno(),))
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    if httpx.get(trust_env=False, url=env["PAIRBENCH_API"] + "/ready", timeout=.5).is_success:
                        break
                except httpx.TransportError:
                    time.sleep(.1)
            else:
                raise RuntimeError("API startup failed")
            asyncio.run(asyncio.wait_for(exercise(env), 30))
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
