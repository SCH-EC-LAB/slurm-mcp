"""server.py의 정책 연동 회귀 테스트.

이 파일이 없어서 R2-2 리팩터 중 `pol` 미정의(NameError)가 테스트를 통과했다.
서버 계층은 IO가 얽혀 통째 테스트가 어렵지만, **정책이 걸리는 분기**만은 막아둔다.
"""
import pytest

# 이 모듈만 fastmcp에 의존한다(server.py 임포트). 나머지 테스트는 stdlib만으로 돌아야
# 한다는 이 패키지의 성질을 깨지 않으려고, 없으면 건너뛴다.
pytest.importorskip("fastmcp")

from slurm_mcp import config, server  # noqa: E402


@pytest.fixture
def _fake_cluster(monkeypatch, policy):
    """availability.collect()를 고정 응답으로 대체 — 클러스터·네트워크 불필요."""
    monkeypatch.setattr(config, "_CACHED", policy)
    nodes = [
        {"node": "node-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1,
         "free": 1, "state": "idle", "confidence": "both", "ssh_occupied": False},
        {"node": "node-c", "gpu_type": "l40", "total": 3, "slurm_free": 3,
         "free": 3, "state": "idle", "confidence": "both", "ssh_occupied": False},
    ]
    avail = {
        "nodes": nodes,
        "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1},
                      "l40": {"partition": "l40", "free": 3, "total": 3}},
        "warnings": [],
    }
    monkeypatch.setattr(server.availability, "collect", lambda: dict(avail))
    return avail


def test_가드는_정책_태그로_걸린다(_fake_cluster):
    """l40에는 no-shared-data 태그가 있어 /data 참조 잡이 배치 단계에서 막힌다."""
    r = server.submit_job(
        command="python train.py", gpu="l40", gpus=1, dry_run=True,
        output="/data/out.log", allow_failover=False,
    )
    assert "error" in r and "/data" in r["error"]


def test_가드_없는_타입은_통과(_fake_cluster):
    """a6000엔 태그가 없으므로 같은 경로도 배치 단계에서 막지 않는다."""
    r = server.submit_job(
        command="python train.py", gpu="a6000", gpus=1, dry_run=True,
        output="/data/out.log", allow_failover=False,
    )
    assert "error" not in r or "/data" not in str(r.get("error", ""))


def test_scope는_정책에서_검증된다(_fake_cluster):
    r = server.gpu_availability(scope="없는스코프")
    assert "error" in r and "없는스코프" in r["error"]
    ok = server.gpu_availability(scope="asan")
    assert "l40" not in ok["gpu_types"]      # 정책 스코프가 제외
    all_ = server.gpu_availability(scope="all")
    assert "l40" in all_["gpu_types"]
