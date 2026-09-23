"""세션 폭주 차단기(`limits.SessionLimiter`) — 슬라이딩 창·재시도 시각·한도의 출처.

시계는 monkeypatch 한다(`limits.time` 모듈 참조를 통째로 가짜로 교체 — `time.monotonic`
자체를 건드리면 서버의 경과시간 측정까지 흔들린다). 정책 파일은 tmp 에 쓰고
`SLURM_MCP_POLICY` 로 가리킨다. 사이트/개인 경로는 conftest 가 이미 없는 곳으로 치워둔다.
"""
from __future__ import annotations

import json

import pytest

from slurm_mcp import config, limits
from slurm_mcp.limits import RateLimited, SessionLimiter


class _Clock:
    """`limits` 모듈이 보는 시계. `t` 를 옮겨 창을 통과시킨다."""

    def __init__(self, t: float = 1_000.0):
        self.t = t

    def monotonic(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(limits, "time", c)
    return c


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    """정책 파일 하나를 쓰고 `SLURM_MCP_POLICY` 로 가리킨다."""
    def write(data: dict):
        f = tmp_path / "policy.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setenv(config.POLICY_ENV, str(f))
        return f
    return write


@pytest.fixture(autouse=True)
def _no_env_limit(monkeypatch):
    """한도 환경변수는 테스트마다 명시적으로만 존재한다(개발 머신 셸 값 차단)."""
    monkeypatch.delenv(limits.ENV_MAX_PER_MIN, raising=False)


# ── 슬라이딩 60초 창 ─────────────────────────────────────────────────────────

def test_window_blocks_after_limit_and_reopens_after_60s(clock):
    lim = SessionLimiter(max_per_minute=6)
    t0 = clock.t
    for i in range(6):
        lim.check()
        lim.record(str(i))
        clock.t += 1          # 6건을 6초에 걸쳐(=정상 스윕 속도)

    with pytest.raises(RateLimited):
        lim.check()           # 7번째 — 실사고와 같은 모양

    clock.t = t0 + 61         # 첫 제출만 창 밖으로
    lim.check()               # 한 자리가 나서 통과한다(예외 없음)
    assert len(lim._submits) == 5   # 나머지 5건은 아직 창 안이다


def test_window_slides_one_at_a_time(clock):
    """창이 통째로 비워지는 게 아니라 한 건씩 빠진다 — 61초 뒤 한 자리만 난다."""
    lim = SessionLimiter(max_per_minute=2)
    lim.check(); lim.record("1")
    clock.t += 10
    lim.check(); lim.record("2")
    with pytest.raises(RateLimited):
        lim.check()

    clock.t += 51             # 1번만 창 밖(t=1061 > 1000+60), 2번은 아직 안
    lim.check(); lim.record("3")
    with pytest.raises(RateLimited):
        lim.check()


# ── 재시도 가능 시각 ─────────────────────────────────────────────────────────

def test_retry_after_s_counts_down_to_the_oldest_submit(clock):
    lim = SessionLimiter(max_per_minute=1)
    lim.check(); lim.record("1")

    clock.t += 20
    with pytest.raises(RateLimited) as e:
        lim.check()
    assert e.value.retry_after_s == 40           # 60 - 20
    assert "40초 뒤 다시 시도" in str(e.value)

    clock.t += 39.5
    with pytest.raises(RateLimited) as e:
        lim.check()
    assert e.value.retry_after_s == 1            # 0.5 초 남았어도 올림(0 이면 곧장 또 막힌다)


def test_retry_after_s_is_zero_when_nothing_in_window(clock):
    assert SessionLimiter(max_per_minute=3).retry_after_s() == 0


def test_zero_limit_blocks_everything_and_says_waiting_wont_help(clock):
    """평가 하네스의 킬 스위치 — 기다려서 풀리는 상태가 아니라고 말해줘야 한다."""
    lim = SessionLimiter(max_per_minute=0)
    with pytest.raises(RateLimited) as e:
        lim.check()
    assert e.value.retry_after_s == 0
    assert "전면 차단" in str(e.value)


# ── 한도의 출처: env > 정책 파일 > 코드 기본값 ────────────────────────────────

def test_default_when_nothing_configured():
    lim = SessionLimiter()
    assert lim.max_per_minute == config.DEFAULT_MAX_SUBMITS_PER_MIN == 12
    assert lim.limit_source == "default"


def test_policy_file_sets_the_limit(policy_file):
    policy_file({"limits": {"max_submits_per_min": 3}})
    lim = SessionLimiter()
    assert lim.max_per_minute == 3 and lim.limit_source == "policy"


def test_policy_file_without_limits_block_falls_back_to_default(policy_file):
    policy_file({"gpu_types": [{"name": "gpu-x", "partition": "p", "gres_type": "g"}]})
    lim = SessionLimiter()
    assert lim.max_per_minute == config.DEFAULT_MAX_SUBMITS_PER_MIN
    assert lim.limit_source == "default"      # 파일은 있었지만 한도는 코드 기본값이다


def test_policy_can_set_the_default_value_explicitly(policy_file):
    """값이 기본값과 같아도 「사이트가 적었다」는 사실은 출처로 드러나야 한다."""
    policy_file({"limits": {"max_submits_per_min": 12}})
    lim = SessionLimiter()
    assert lim.max_per_minute == config.DEFAULT_MAX_SUBMITS_PER_MIN
    assert lim.limit_source == "policy"


def test_env_beats_policy(policy_file, monkeypatch):
    policy_file({"limits": {"max_submits_per_min": 3}})
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "9")
    lim = SessionLimiter()
    assert lim.max_per_minute == 9 and lim.limit_source == "env"


def test_env_zero_still_wins_over_policy(policy_file, monkeypatch):
    """🔴 `0` 은 「실제 제출이 일어나지 않게」 거는 킬 스위치다 — 정책이 덮으면 안 된다."""
    policy_file({"limits": {"max_submits_per_min": 50}})
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "0")
    lim = SessionLimiter()
    assert lim.max_per_minute == 0 and lim.limit_source == "env"
    with pytest.raises(RateLimited):
        lim.check()


def test_empty_env_is_not_a_setting(policy_file, monkeypatch):
    """빈 문자열은 「설정하지 않음」이다(export 만 해두고 값을 안 준 셸)."""
    policy_file({"limits": {"max_submits_per_min": 3}})
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "   ")
    assert SessionLimiter().max_per_minute == 3


def test_garbage_env_falls_through_to_policy(policy_file, monkeypatch, caplog):
    import logging

    policy_file({"limits": {"max_submits_per_min": 3}})
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "여섯")
    with caplog.at_level(logging.WARNING):
        lim = SessionLimiter()
        assert lim.max_per_minute == 3 and lim.limit_source == "policy"
    assert any(limits.ENV_MAX_PER_MIN in r.getMessage() for r in caplog.records), caplog.text


def test_negative_env_is_a_full_block_not_unlimited(monkeypatch):
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "-1")
    assert SessionLimiter().max_per_minute == 0


def test_explicit_argument_wins_over_everything(policy_file, monkeypatch):
    policy_file({"limits": {"max_submits_per_min": 3}})
    monkeypatch.setenv(limits.ENV_MAX_PER_MIN, "9")
    lim = SessionLimiter(max_per_minute=2)
    assert lim.max_per_minute == 2 and lim.limit_source == "explicit"


# ── 게으른 해석: import 가 아니라 첫 check() 때 ───────────────────────────────

def test_limit_is_resolved_lazily_not_at_construction(policy_file, monkeypatch):
    """생성 시점에는 아직 안 읽는다 — 호출측이 env·정책을 세우기 전에 값이 굳으면 안 된다."""
    lim = SessionLimiter()
    assert lim._limit is None and lim.limit_source is None   # 아직 아무것도 안 읽었다

    policy_file({"limits": {"max_submits_per_min": 4}})   # 생성 **뒤**에 정책이 생겼다
    assert lim.max_per_minute == 4


def test_limit_is_resolved_only_once(policy_file):
    """한 번 정해진 한도는 세션 중간에 바뀌지 않는다(사용자가 원인을 못 찾는다)."""
    policy_file({"limits": {"max_submits_per_min": 4}})
    lim = SessionLimiter()
    assert lim.max_per_minute == 4
    policy_file({"limits": {"max_submits_per_min": 99}})
    assert lim.max_per_minute == 4


def test_broken_policy_file_does_not_break_the_limiter(tmp_path, monkeypatch):
    """정책 파일이 깨져도 제출 경로는 살아야 한다 — 기본값으로 간다."""
    f = tmp_path / "policy.json"
    f.write_text("{깨진 json", encoding="utf-8")
    monkeypatch.setenv(config.POLICY_ENV, str(f))
    lim = SessionLimiter()
    assert lim.max_per_minute == config.DEFAULT_MAX_SUBMITS_PER_MIN
    assert lim.limit_source == "default"


def test_broken_limits_block_uses_default_and_keeps_the_rest(policy_file):
    """잘못된 `limits` 블록은 한도만 기본값으로 돌린다(정책 전체를 날리지 않는다)."""
    policy_file({"gpu_types": [{"name": "gpu-x", "partition": "p", "gres_type": "g"}],
                 "limits": {"max_submits_per_min": -5}})
    pol = config.load_policy()
    assert pol is not None and pol.names == ["gpu-x"]
    assert pol.limits.error and "limits.max_submits_per_min" in pol.limits.error
    assert SessionLimiter().max_per_minute == config.DEFAULT_MAX_SUBMITS_PER_MIN


# ── 기존 동작 회귀 ───────────────────────────────────────────────────────────

def test_session_job_ids_still_tracked(clock):
    lim = SessionLimiter(max_per_minute=2)
    lim.check(); lim.record("4242")
    assert lim.submitted_here("4242") and lim.submitted_here(4242)
    assert not lim.submitted_here("999")


def test_broken_limits_block_is_surfaced_to_the_caller(policy_file):
    """조용히 기본값으로 돌아가지 않는다 — 사이트가 「적었는데 안 먹는다」를 알 수 있게."""
    policy_file({"limits": {"max_submits_per_min": "열둘"}})
    lim = SessionLimiter()
    warnings = lim.policy_warnings()
    assert len(warnings) == 1 and "limits" in warnings[0]
    assert str(config.DEFAULT_MAX_SUBMITS_PER_MIN) in warnings[0]   # 지금 쓰는 한도도 말해준다


def test_no_policy_warning_when_the_block_is_fine(policy_file):
    policy_file({"limits": {"max_submits_per_min": 5}})
    assert SessionLimiter().policy_warnings() == []
    assert SessionLimiter(max_per_minute=5).policy_warnings() == []
