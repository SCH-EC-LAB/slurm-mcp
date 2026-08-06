"""정책(config.Policy) 테스트 — 사이트 고유값이 코드 밖에서 주입되는지."""
import json

import pytest

from slurm_mcp.config import SCOPE_ALL, Policy, load_policy

SITE = {
    "gpu_types": [
        {"name": "h100", "partition": "hopper", "gres_type": "h100"},
        {"name": "mi300", "partition": "amd", "gres_type": "mi300x", "tags": ["remote"]},
    ],
    "any_partition": "default",
    "scopes": {"local-only": ["h100"]},
    "guards": [{"when_tag": "remote", "deny_paths": ["/scratch"], "message": "원격 노드"}],
}


def test_from_dict_기본_조회():
    p = Policy.from_dict(SITE)
    assert p.names == ["h100", "mi300"]          # 정의 순서 = failover 우선순위
    assert p.partition_of("mi300") == "amd"
    assert p.gres_of("mi300") == "mi300x"
    assert p.type_of_gres("mi300x") == "mi300"   # 역매핑(별칭 없으면 failover가 조용히 실패)
    assert p.type_of_gres("없는타입") is None


def test_scope_all은_예약어라_항상_전체():
    p = Policy.from_dict(SITE)
    assert p.scope_types(SCOPE_ALL) == frozenset({"h100", "mi300"})
    assert p.scope_types("local-only") == frozenset({"h100"})
    assert p.scope_types("모르는스코프") == frozenset()   # 예외 아님 — 호출측이 invalid 처리
    assert p.has_scope(SCOPE_ALL) and not p.has_scope("모르는스코프")


def test_guard는_태그로_걸린다():
    p = Policy.from_dict(SITE)
    assert [g.deny_paths for g in p.guards_for("mi300")] == [("/scratch",)]
    assert p.guards_for("h100") == []            # 태그 없는 타입엔 안 걸림


def test_discover는_sinfo_gres에서_유도한다():
    nodes = [
        {"partition": "gpu*", "gres": {"a100": 8}},
        {"partition": "big", "gres": {"a100": 8, "h200": 4}},   # 첫 등장 파티션을 쓴다
        {"partition": "cpu", "gres": {}},
    ]
    p = Policy.discover(nodes)
    assert p.names == ["a100", "h200"]
    assert p.partition_of("a100") == "gpu"       # 기본 파티션 마커 '*' 제거
    assert p.partition_of("h200") == "big"


def test_discover는_무타입_gres를_건너뛴다():
    # 'gpu:2'처럼 타입 없는 GRES는 사용자향 이름을 만들 수 없다.
    assert Policy.discover([{"partition": "p", "gres": {"": 2}}]).names == []


def test_load_policy_파일_없으면_None(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_MCP_POLICY", raising=False)
    assert load_policy(tmp_path / "없는파일.json") is None


def test_load_policy_env_경로_우선(tmp_path, monkeypatch):
    f = tmp_path / "policy.json"
    f.write_text(json.dumps(SITE), encoding="utf-8")
    monkeypatch.setenv("SLURM_MCP_POLICY", str(f))
    p = load_policy()
    assert p is not None and p.names == ["h100", "mi300"]


def test_정책이_없으면_이름을_모른다():
    """빈 정책 = 아무 GPU 타입도 모름. 호출측이 invalid로 떨어뜨려야 한다."""
    p = Policy()
    assert p.names == [] and p.get("a6000") is None
