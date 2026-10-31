"""submit/cancel 매 호출 승인 선언과 SLURM_MCP_CONFIRM=0 옵트아웃.

선언은 import 때 정해지므로 env 를 바꾼 새 인터프리터에서 서버를 띄우고, 클라이언트가
tools/list 로 받는 그대로(annotations·_meta)를 본다.
"""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("fastmcp")

PROBE = r"""
import asyncio, json
from fastmcp import Client
from slurm_mcp import server

async def main():
    async with Client(server.mcp) as c:
        out = {}
        for t in await c.list_tools():
            ann = t.annotations.model_dump(exclude_none=True) if t.annotations else {}
            out[t.name] = {"ann": ann, "meta": t.meta or {}}
        print(json.dumps(out))

asyncio.run(main())
"""


def _tools(confirm):
    env = {k: v for k, v in os.environ.items() if k != "SLURM_MCP_CONFIRM"}
    if confirm is not None:
        env["SLURM_MCP_CONFIRM"] = confirm
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _asks(tool):
    return tool["meta"].get("anthropic/requiresUserInteraction") is True


@pytest.mark.parametrize("confirm", [None, "", "1"])
def test_기본값은_제출과_취소에_매_호출_승인(confirm):
    tools = _tools(confirm)
    for name in ("submit_job", "cancel_job"):
        assert _asks(tools[name])
        assert tools[name]["ann"].get("destructiveHint") is True
        assert tools[name]["ann"].get("readOnlyHint") is False
    assert not _asks(tools["get_queue"])


def test_CONFIRM_0이면_두_선언을_뺀다():
    tools = _tools("0")
    for name in ("submit_job", "cancel_job"):
        assert not _asks(tools[name])
        assert "destructiveHint" not in tools[name]["ann"]
        assert tools[name]["ann"].get("readOnlyHint") is False
    assert tools["get_queue"]["ann"].get("readOnlyHint") is True
