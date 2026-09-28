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
def _isolate_decisions_log(monkeypatch, tmp_path):
    """판정 로그를 테스트마다 임시 디렉토리로 격리한다.

    🔴 격리하지 않으면 테스트가 **개발 머신의 실사용 로그**
    `~/.slurm-mcp/decisions.jsonl`에 이벤트를 남긴다. `submit_job`을 직접 부르는
    테스트(`test_server_policy.py`)가 그렇게 새서, 라이브 로그의 제출 이벤트 18건 중
    14건이 테스트 산물이 된 실사고가 있었다(2026-09-08 발견). 그 로그는 「MCP 계층에서
    실제로 몇 건의 배치 사건이 있었나」를 세는 관측 데이터라, 오염되면 사후에
    출처를 추정해 걸러내야 한다.

    `SLURM_MCP_DECISIONS_DIR`는 원래 있던 기능이고(`decisions.py`), 로그 내용을
    검사하는 테스트는 이 픽스처 위에서 같은 변수를 자기 경로로 다시 덮어쓴다.
    """
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(tmp_path / "decisions"))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    # 🔴 공유 사본도 같이 격리한다. 개인 로그만 돌려놓고 공유본을 놔두면 테스트가
    #    **사이트 수집함**(/etc/slurm-mcp/site.json 의 shared_decisions_dir)에 그대로 쓴다.
    #    2026-09-11 실사고: 이 줄이 없어서 pytest 가 공유 수집함에 40줄을 남겼고,
    #    그중 `foo`·`injected-job-name`·`audit-fields` 는 제외 규칙(abx-·test-·claude-job)에
    #    걸리지 않아 논문 지표로 집계될 뻔했다. 공유본은 「누가 MCP 를 실제로 썼나」를
    #    세는 데이터라 한 줄만 섞여도 채택률·사건 수가 틀어진다.
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.delenv("SLURM_MCP_DECISIONS_SHARED", raising=False)


@pytest.fixture(autouse=True)
def _isolate_inflight_ledger(monkeypatch, tmp_path):
    """in-flight 장부(`inflight.py`)를 테스트마다 임시 파일로 격리한다.

    🔴 격리하지 않으면 제출 테스트가 **실제 장부** `~/.cache/slurm-mcp/inflight.jsonl` 에 가짜
    job_id 를 남긴다. 배포 호스트에서 테스트를 돌리면 그 뒤 TTL(180초) 동안 같은 계정의 실제
    서버가 그 항목을 「방금 낸 내 잡」으로 읽어 배치를 틀어 버린다(판정 로그 오염 2026-09-08 과
    같은 종류). 테스트끼리도 서로의 제출을 보면 안 된다 — 한 테스트의 제출이 다음 테스트의
    배치를 바꾼다.
    """
    monkeypatch.setenv("SLURM_MCP_INFLIGHT_PATH", str(tmp_path / "inflight" / "inflight.jsonl"))
    monkeypatch.delenv("SLURM_MCP_INFLIGHT", raising=False)
    monkeypatch.delenv("SLURM_MCP_INFLIGHT_TTL_S", raising=False)


#: 테스트 중 probe 에 나가려던 요청(URL). 테스트가 직접 가짜 urlopen 을 끼우면 여기엔 안 쌓인다.
PROBE_ATTEMPTS: list = []


@pytest.fixture(autouse=True)
def _isolate_interp_probe(monkeypatch):
    """인터프리터 확인(`interp.py`)이 테스트에서 **네트워크를 절대 타지 않게** 막고 캐시를 비운다.

    🔴 제출 테스트의 스크립트에 venv 경로가 있으면 서버가 가짜 노드 이름(`node-a` 등)으로 probe 에
    HTTP 를 건다 — 이름이 풀리는 망이면 실제 호스트에 닿는다. urlopen 을 「도달 불가」로 바꿔
    두면 서버 쪽 동작은 probe 가 없을 때와 같다(모름 → 경고 없음). probe 를 시험하는 테스트는 이
    위에서 자기 가짜 urlopen 을 다시 끼운다. 결과 캐시(프로세스 전역)도 테스트마다 비운다.
    """
    from slurm_mcp import interp

    def _no_network(req, *a, **kw):
        PROBE_ATTEMPTS.append(getattr(req, "full_url", req))
        raise OSError("테스트에서는 probe 에 접속하지 않는다")
    monkeypatch.setattr(interp, "urlopen", _no_network)
    for name in (interp.SWITCH_ENV, interp.AGENTS_ENV, interp.TOKEN_ENV, interp.TIMEOUT_ENV,
                 interp.PREFIXES_ENV):
        monkeypatch.delenv(name, raising=False)
    interp.clear_cache()
    yield
    interp.clear_cache()


@pytest.fixture(autouse=True)
def _isolate_process_policy(monkeypatch, tmp_path):
    """프로세스 캐시 정책이 테스트 간에 새지 않게 한다.

    `config.get_policy()`는 결과를 캐시하므로, 정책 파일이 있는 개발 머신에서
    테스트를 돌리면 결과가 달라질 수 있다. 환경을 비우고 캐시를 무효화한다.

    🔴 **사이트 정책 경로도 같이 치운다.** 개인 경로만 치우면 배포 호스트에서 테스트를
    돌릴 때 `/etc/slurm-mcp/policy.json`(사이트 실제 값)이 읽힌다 — 캐시를 우회해 파일을
    직접 읽는 경로(`load_policy` 를 쓰는 `idle_policy`·폭주 차단기 한도)가 그 값을 보고
    기대와 다른 결과를 낸다. 사이트 정책을 쓰는 테스트는 이 위에서 자기 경로로 덮어쓴다.
    """
    from slurm_mcp import config as cfg

    monkeypatch.delenv(cfg.POLICY_ENV, raising=False)
    monkeypatch.setattr(cfg, "DEFAULT_POLICY_PATH", tmp_path / "없음.json")
    monkeypatch.setattr(cfg, "SITE_POLICY_PATH", tmp_path / "사이트없음.json")
    # 프로세스 정책 = 표본 사이트. 실제 운영에서도 "정책 파일이 로드된 상태"가
    # 기본이므로, 명시 주입 없는 호출(placement.decide 등)이 이 사이트를 본다.
    monkeypatch.setattr(cfg, "_CACHED", Policy.from_dict(SAMPLE_SITE))
    yield
    monkeypatch.setattr(cfg, "_CACHED", None)
