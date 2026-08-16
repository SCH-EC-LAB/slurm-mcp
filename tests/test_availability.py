"""GPU 가용성 병합(availability.merge_free/agent_map) 단위 테스트.

parse.parse_sinfo_gres/placement 모듈의 완성 여부와 무관하게 독립적으로 돌도록
slurm_rows는 dict를 직접 구성한다(파서 호출 없음). 네트워크/실제 agent 호출 없음
(fetch_agent 자체는 여기서 테스트하지 않는다 — stdlib urllib GET은 순수 로직이
아니라 이 파일의 범위 밖).
"""
from __future__ import annotations

from slurm_mcp import availability


def _row(node, state, partition, gres, gres_used=None):
    return {
        "node": node, "state": state, "partition": partition,
        "gres": gres, "gres_used": gres_used or {},
    }


def _gpu(idx, vram_pct=1.0, processes=None):
    return {
        "gpu_idx": idx, "name": "x", "util_pct": 0.0, "vram_used_gb": 0.0,
        "vram_total_gb": 48.0, "vram_pct": vram_pct, "temp_c": 40.0,
        "processes": processes or [],
    }


def _agent(nvml_ok=True, gpus=None):
    return {"server": "x", "nvml_ok": nvml_ok, "gpus": gpus or []}


# --- 실측 픽스처(2026-07-15 클러스터 캡처, idle 베이스라인) ---
AGENT_A6000_IDLE = {
    "server": "A6000", "nvml_ok": True,
    "gpus": [{"gpu_idx": 0, "name": "A6000", "util_pct": 0.0,
              "vram_used_gb": 0.6282958984375, "vram_total_gb": 47.98828125,
              "vram_pct": 1.3092694342694342, "temp_c": 51.0, "processes": []}],
}
AGENT_PRO6000_IDLE = {
    "server": "PRO6000", "nvml_ok": True,
    "gpus": [
        {"gpu_idx": 0, "name": "PRO 6000", "util_pct": 0.0, "vram_used_gb": 0.5992431640625,
         "vram_total_gb": 95.5927734375, "vram_pct": 0.626870779572364, "temp_c": 31.0, "processes": []},
        {"gpu_idx": 1, "name": "PRO 6000", "util_pct": 0.0, "vram_used_gb": 0.77392578125,
         "vram_total_gb": 95.5927734375, "vram_pct": 0.8096069958217128, "temp_c": 32.0, "processes": []},
    ],
}
AGENT_L40_IDLE = {
    "server": "L40", "nvml_ok": True,
    "gpus": [
        {"gpu_idx": i, "name": "L40", "util_pct": 0.0, "vram_used_gb": 0.59613037109375,
         "vram_total_gb": 44.98828125, "vram_pct": 1.3250792307024397, "temp_c": 38.0 + i, "processes": []}
        for i in range(3)
    ],
}


def test_all_idle_free_equals_total():
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1})]
    result = availability.merge_free(rows, {"node-a": AGENT_A6000_IDLE})
    node = result["nodes"][0]
    assert node["free"] == 1
    assert node["confidence"] == "both"
    assert node["ssh_occupied"] is False
    assert result["gpu_types"]["a6000"]["free"] == 1
    assert result["gpu_types"]["a6000"]["total"] == 1


def test_agent_busy_without_slurm_usage_is_squatter():
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1}, {"a6000": 0})]
    agent = _agent(gpus=[_gpu(0, vram_pct=40.0, processes=[{"pid": 123}])])
    result = availability.merge_free(rows, {"node-a": agent})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is True
    assert node["free"] == 0
    assert any("squatter" in w.lower() for w in result["warnings"])


def test_slurm_partial_use_matching_agent_busy_not_squatter():
    # pro6000 노드: total=2, slurm used=1, agent busy=1 → ConstrainDevices 신뢰, squatter 아님
    rows = [_row("node-b", "mix", "pro6000", {"rtxpro6000": 2}, {"rtxpro6000": 1})]
    agent = _agent(gpus=[_gpu(0, vram_pct=60.0, processes=[{"pid": 1}]), _gpu(1)])
    result = availability.merge_free(rows, {"node-b": agent})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is False
    assert node["free"] == 1  # total(2) - busy(1)
    assert node["confidence"] == "both"


def test_vram_pct_only_counts_as_busy():
    rows = [_row("node-remote", "idle", "l40", {"l40": 3}, {"l40": 0})]
    agent = _agent(gpus=[_gpu(0, vram_pct=50.0, processes=[]), _gpu(1), _gpu(2)])
    result = availability.merge_free(rows, {"node-remote": agent})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is True  # busy(1) > used(0)
    assert node["free"] == 0


def test_agent_none_fail_closed_by_default():
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1})]
    result = availability.merge_free(rows, {"node-a": None})
    node = result["nodes"][0]
    assert node["free"] == 0
    assert node["confidence"] == "none"


def test_agent_none_allow_slurm_only():
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1})]
    result = availability.merge_free(rows, {"node-a": None}, allow_slurm_only=True)
    node = result["nodes"][0]
    assert node["free"] == 1
    assert node["confidence"] == "slurm-only"
    assert any("agent 응답 없음" in w for w in result["warnings"])


def test_nvml_not_ok_treated_like_none():
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1})]
    agent = {"server": "A6000", "nvml_ok": False, "gpus": []}
    result = availability.merge_free(rows, {"node-a": agent})
    node = result["nodes"][0]
    assert node["free"] == 0
    assert node["confidence"] == "none"


def test_down_node_free_zero_state_exposed():
    rows = [_row("node-a", "down", "a6000", {"a6000": 1})]
    # agent가 살아있어도(idle) down이면 스케줄 불가 — free=0 강제, state 노출.
    result = availability.merge_free(rows, {"node-a": AGENT_A6000_IDLE})
    node = result["nodes"][0]
    assert node["free"] == 0
    assert node["state"] == "down"


def test_partition_duplicate_rows_dedup():
    rows = [
        _row("node-b", "mix", "pro6000", {"rtxpro6000": 2}, {"rtxpro6000": 0}),
        _row("node-b", "mix", "all", {"rtxpro6000": 2}, {"rtxpro6000": 0}),
        _row("node-b", "mix", "batch", {"rtxpro6000": 2}, {"rtxpro6000": 0}),
    ]
    result = availability.merge_free(rows, {"node-b": AGENT_PRO6000_IDLE})
    assert len(result["nodes"]) == 1
    assert result["gpu_types"]["pro6000"]["total"] == 2  # 3배로 합산되면 안 됨


def test_non_gpu_node_excluded():
    rows = [_row("cpu-only-01", "idle", "batch", {})]
    result = availability.merge_free(rows, {})
    assert result["nodes"] == []
    assert result["gpu_types"] == {}


def test_rtxpro6000_normalizes_to_pro6000():
    rows = [_row("node-b", "idle", "pro6000", {"rtxpro6000": 2}, {"rtxpro6000": 0})]
    result = availability.merge_free(rows, {"node-b": AGENT_PRO6000_IDLE})
    assert result["nodes"][0]["gpu_type"] == "pro6000"
    assert "pro6000" in result["gpu_types"]
    assert "rtxpro6000" not in result["gpu_types"]


def test_capacity_per_gpu_type():
    rows = [
        _row("node-a", "idle", "a6000", {"a6000": 1}),
        _row("node-b", "idle", "pro6000", {"rtxpro6000": 2}),
        _row("node-remote", "idle", "l40", {"l40": 3}),
    ]
    agents = {
        "node-a": AGENT_A6000_IDLE,
        "node-b": AGENT_PRO6000_IDLE,
        "node-remote": AGENT_L40_IDLE,
    }
    result = availability.merge_free(rows, agents)
    assert result["gpu_types"]["a6000"]["capacity"] == 1
    assert result["gpu_types"]["pro6000"]["capacity"] == 2
    assert result["gpu_types"]["l40"]["capacity"] == 3


def test_unknown_gres_type_falls_back_to_node_partition_and_warns():
    rows = [_row("weird-node", "idle", "special", {"quantumgpu": 1})]
    result = availability.merge_free(rows, {"weird-node": None}, allow_slurm_only=True)
    node = result["nodes"][0]
    assert node["gpu_type"] == "quantumgpu"
    assert result["gpu_types"]["quantumgpu"]["partition"] == "special"
    assert any("미지" in w for w in result["warnings"])


def test_agent_map_env_parsing_and_default(monkeypatch):
    monkeypatch.setenv(
        "SLURM_MCP_GPU_AGENTS",
        "node-a=http://node-a:7777,node-b=http://custom-host:9999/",
    )
    mapping = availability.agent_map(["node-a", "node-b", "node-remote"])
    assert mapping["node-a"] == "http://node-a:7777"
    assert mapping["node-b"] == "http://custom-host:9999"  # 끝 슬래시 제거
    assert mapping["node-remote"] == "http://node-remote:7777"  # 기본 유도


def test_agent_map_no_env_all_default(monkeypatch):
    monkeypatch.delenv("SLURM_MCP_GPU_AGENTS", raising=False)
    mapping = availability.agent_map(["node-remote"])
    assert mapping == {"node-remote": "http://node-remote:7777"}


# --- Slurm 관리 밖 카드 차감 ---
# 계기: 물리 2장 중 상주 서비스가 쥔 카드를 gres.conf 에서 빼 total=1 이 되자,
# busy(1) > used(0) 판정으로 **비어 있는 나머지 카드까지** 배치 후보에서 빠졌다.

AGENT_PRO6000_ONE_BUSY = {
    "server": "PRO6000", "nvml_ok": True,
    "gpus": [
        {"gpu_idx": 0, "name": "PRO 6000", "util_pct": 0.0, "vram_used_gb": 0.58,
         "vram_total_gb": 95.59, "vram_pct": 0.61, "temp_c": 31.0, "processes": []},
        {"gpu_idx": 1, "name": "PRO 6000", "util_pct": 0.0, "vram_used_gb": 85.93,
         "vram_total_gb": 95.59, "vram_pct": 89.89, "temp_c": 33.0,
         "processes": [{"pid": 4242, "script_name": "serving"}]},
    ],
}


def test_관리밖_카드는_squatter_판정에서_차감된다():
    """물리 2장 중 1장만 Slurm 이 관리(total=1) → 그 1장이 busy 여도 노드를 버리지 않는다."""
    rows = [_row("node-b", "idle", "pro6000", {"rtxpro6000": 1})]
    result = availability.merge_free(rows, {"node-b": AGENT_PRO6000_ONE_BUSY})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is False
    assert node["free"] == 1          # 비어 있는 카드를 쓸 수 있어야 한다
    assert node["slurm_free"] == 1
    assert any("Slurm 관리 밖" in w for w in result["warnings"])


def test_관리밖이_없으면_기존_squatter_판정_그대로():
    """물리=total 인 노드는 동작이 전혀 바뀌면 안 된다 — 회귀 방어."""
    rows = [_row("node-a", "idle", "a6000", {"a6000": 1})]
    agent = _agent(gpus=[_gpu(0, vram_pct=40.0, processes=[{"pid": 123}])])
    result = availability.merge_free(rows, {"node-a": agent})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is True
    assert node["free"] == 0
    assert any("squatter" in w.lower() for w in result["warnings"])


def test_관리밖_차감후에도_초과면_여전히_squatter():
    """물리 2·total 1 인데 2장 다 busy → 관리분에도 점유가 있다 → 방어 유지."""
    rows = [_row("node-b", "idle", "pro6000", {"rtxpro6000": 1})]
    agent = _agent(gpus=[
        _gpu(0, vram_pct=70.0, processes=[{"pid": 1}]),
        _gpu(1, vram_pct=90.0, processes=[{"pid": 4242}]),
    ])
    result = availability.merge_free(rows, {"node-b": agent})
    node = result["nodes"][0]
    assert node["ssh_occupied"] is True
    assert node["free"] == 0


def test_관리밖_차감은_음수로_내려가지_않는다():
    """total 이 물리보다 크게 잘못 잡혀도(설정 오류) 계산이 깨지지 않아야 한다."""
    rows = [_row("node-b", "idle", "pro6000", {"rtxpro6000": 4})]
    result = availability.merge_free(rows, {"node-b": AGENT_PRO6000_ONE_BUSY})
    node = result["nodes"][0]
    assert node["free"] >= 0
    assert node["ssh_occupied"] is True   # busy(1) > used(0), 차감 0
