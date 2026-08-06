"""테스트 공용 픽스처.

⚠️ **사이트 값은 코드가 아니라 여기(테스트 픽스처)에만 있다.** 패키지 소스에는
GPU 타입·파티션·GRES 별칭이 없고(정책이 주입한다), 테스트는 "어떤 사이트 하나"를
가정해 동작을 검증한다. 실제 배포 사이트 값은 lab-infra `templates/slurm-mcp/policy.json`.
"""
import pytest

from slurm_mcp.config import Policy

#: 검증용 표본 사이트 — 타입 3종, 스코프 1개, 태그 기반 가드 1개.
#: 별칭(pro6000↔rtxpro6000)이 있는 타입을 일부러 포함한다 — 별칭 처리가 빠지면
#: failover가 조용히 실패하는 실측 함정(2026-07-15)을 회귀로 잡기 위해.
SAMPLE_SITE = {
    "gpu_types": [
        {"name": "a6000", "partition": "a6000", "gres_type": "a6000"},
        {"name": "pro6000", "partition": "pro6000", "gres_type": "rtxpro6000"},
        {"name": "l40", "partition": "l40", "gres_type": "l40",
         "tags": ["wan", "no-shared-data"]},
    ],
    "any_partition": "local",
    "scopes": {"asan": ["a6000", "pro6000"]},
    "guards": [{"when_tag": "no-shared-data", "deny_paths": ["/data"],
                "message": "이 노드에는 공유 스토리지(/data)가 마운트되지 않는다"}],
}


@pytest.fixture
def policy() -> Policy:
    return Policy.from_dict(SAMPLE_SITE)


@pytest.fixture(autouse=True)
def _isolate_process_policy(monkeypatch, tmp_path):
    """프로세스 캐시 정책이 테스트 간에 새지 않게 한다.

    `config.get_policy()`는 결과를 캐시하므로, 정책 파일이 있는 개발 머신에서
    테스트를 돌리면 결과가 달라질 수 있다. 환경을 비우고 캐시를 무효화한다.
    """
    from slurm_mcp import config as cfg

    monkeypatch.delenv(cfg.POLICY_ENV, raising=False)
    monkeypatch.setattr(cfg, "DEFAULT_POLICY_PATH", tmp_path / "없음.json")
    # 프로세스 정책 = 표본 사이트. 실제 운영에서도 "정책 파일이 로드된 상태"가
    # 기본이므로, 명시 주입 없는 호출(placement.decide 등)이 이 사이트를 본다.
    monkeypatch.setattr(cfg, "_CACHED", Policy.from_dict(SAMPLE_SITE))
    yield
    monkeypatch.setattr(cfg, "_CACHED", None)
