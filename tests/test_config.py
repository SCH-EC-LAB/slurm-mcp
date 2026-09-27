"""정책(config.Policy) 테스트 — 사이트 고유값이 코드 밖에서 주입되는지."""
import json

import pytest

from slurm_mcp import config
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


# ── 사이트 공통 정책 (2026-09-11 추가) ─────────────────────────────────────────
# 개인 홈에만 두면 정책을 쓴 사람만 도구가 제대로 돈다. 실측: 랩원 둘이 gpu= 를
# 세 번 시도해 전부 거부당하고 partition= 로 우회했다(배치 두뇌를 한 번도 못 씀).

SITE_SAMPLE = {
    "gpu_types": [{"name": "a6000", "partition": "a6000", "gres_type": "a6000"}],
    "any_partition": "local",
}
HOME_SAMPLE = {
    "gpu_types": [{"name": "home-only", "partition": "hp", "gres_type": "hg"}],
    "any_partition": "homepart",
}


def test_site_policy_is_used_when_user_has_none(tmp_path, monkeypatch):
    site = tmp_path / "site.json"
    site.write_text(json.dumps(SITE_SAMPLE), encoding="utf-8")
    monkeypatch.delenv(config.POLICY_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", tmp_path / "없음.json")
    monkeypatch.setattr(config, "SITE_POLICY_PATH", site)

    pol = config.load_policy()
    assert pol is not None, "개인 정책이 없으면 사이트 정책을 읽어야 한다"
    assert pol.names == ["a6000"]
    assert pol.any_partition == "local"


def test_user_policy_wins_over_site(tmp_path, monkeypatch):
    """사이트는 기본값이다 — 개인이 덮어쓸 수 있어야 한다."""
    site, home = tmp_path / "site.json", tmp_path / "home.json"
    site.write_text(json.dumps(SITE_SAMPLE), encoding="utf-8")
    home.write_text(json.dumps(HOME_SAMPLE), encoding="utf-8")
    monkeypatch.delenv(config.POLICY_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", home)
    monkeypatch.setattr(config, "SITE_POLICY_PATH", site)

    assert config.load_policy().names == ["home-only"]


def test_env_beats_both(tmp_path, monkeypatch):
    site, home, env = tmp_path / "s.json", tmp_path / "h.json", tmp_path / "e.json"
    for f, d in ((site, SITE_SAMPLE), (home, HOME_SAMPLE)):
        f.write_text(json.dumps(d), encoding="utf-8")
    env.write_text(json.dumps({"gpu_types": [{"name": "env-only", "partition": "ep", "gres_type": "eg"}]}),
                   encoding="utf-8")
    monkeypatch.setenv(config.POLICY_ENV, str(env))
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", home)
    monkeypatch.setattr(config, "SITE_POLICY_PATH", site)

    assert config.load_policy().names == ["env-only"]


def test_broken_user_policy_falls_through_to_site(tmp_path, monkeypatch):
    """개인 파일 하나가 깨졌다고 사이트 기본값까지 못 쓰게 되면 안 된다."""
    site, home = tmp_path / "site.json", tmp_path / "home.json"
    site.write_text(json.dumps(SITE_SAMPLE), encoding="utf-8")
    home.write_text("{깨진 json", encoding="utf-8")
    monkeypatch.delenv(config.POLICY_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", home)
    monkeypatch.setattr(config, "SITE_POLICY_PATH", site)

    assert config.load_policy().names == ["a6000"]


def test_no_policy_anywhere_is_still_none(tmp_path, monkeypatch):
    """둘 다 없으면 None — 호출측이 자동 발견으로 넘어간다(기존 동작 유지)."""
    monkeypatch.delenv(config.POLICY_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", tmp_path / "a.json")
    monkeypatch.setattr(config, "SITE_POLICY_PATH", tmp_path / "b.json")
    assert config.load_policy() is None


# ── 빈 정책을 캐시하면 프로세스가 통째로 망가진다 (2026-09-12 실사고) ──

def _no_policy_files(monkeypatch, tmp_path):
    """정책 파일이 하나도 없는 계정을 흉내낸다."""
    monkeypatch.setenv(config.POLICY_ENV, str(tmp_path / "없는파일.json"))
    config.get_policy(refresh=True)          # 캐시 비우기
    config._CACHED = None


SINFO_ROWS = [
    {"partition": "a6000", "gres": {"a6000": 2}},
    {"partition": "pro6000", "gres": {"rtxpro6000": 1}},
]


def test_빈_정책은_캐시되지_않는다(monkeypatch, tmp_path):
    """nodes 없이 먼저 불려 빈 정책이 나와도, 다음에 nodes 가 오면 복구돼야 한다.

    캐시되면 그 프로세스에서는 모든 gpu= 이름이 "알 수 없는 gpu" 가 되고 되돌릴 방법이 없다.
    """
    _no_policy_files(monkeypatch, tmp_path)
    assert config.get_policy().names == []            # 재료가 없으니 빈 정책
    assert config.get_policy(SINFO_ROWS).names == ["a6000", "rtxpro6000"]   # 복구된다
    config._CACHED = None


def test_자동_발견_결과는_캐시된다(monkeypatch, tmp_path):
    """빈 것만 캐시를 안 하는 것이지, 제대로 발견한 정책은 캐시해야 한다."""
    _no_policy_files(monkeypatch, tmp_path)
    first = config.get_policy(SINFO_ROWS)
    assert config.get_policy() is first               # nodes 없이 불러도 그대로
    config._CACHED = None


# ── 유휴 반납 정책 (idle_reclaim) ─────────────────────────────────────────────
# 남의 잡을 죽이는 기능이라 **사이트가 명시적으로 켜야** 하고, 값이 틀리면 조용히
# 기본값으로 떨어지는 대신 크게 실패해야 한다("적었는데 아무 일도 안 일어난다" 방지).

def test_idle_reclaim_defaults_to_disabled():
    p = Policy.from_dict(SITE)                      # 블록이 아예 없는 정책
    assert p.idle_reclaim == config.IdleReclaim()
    assert p.idle_reclaim.enabled is False and p.idle_reclaim.action == "warn"


def test_idle_reclaim_parsed():
    p = Policy.from_dict({**SITE, "idle_reclaim": {
        "enabled": True, "action": "cancel", "minutes": 30, "util_thr": 3,
        "cpu_thr_s": 1.5, "check_every_s": 30, "grace_s": 60,
        "exclude_job_name_prefixes": ["abx-", "bench-"]}})
    ir = p.idle_reclaim
    assert (ir.enabled, ir.action, ir.minutes) == (True, "cancel", 30)
    assert (ir.util_thr, ir.cpu_thr_s) == (3.0, 1.5)
    assert (ir.check_every_s, ir.grace_s) == (30, 60)
    assert ir.exclude_job_name_prefixes == ("abx-", "bench-")


def test_idle_reclaim_excludes_measurement_jobs():
    """기본 제외는 `abx-` — 측정 실험 잡에 감시자가 붙으면 그 자체가 교란이다."""
    ir = config.IdleReclaim()
    assert ir.excludes("abx-seminar-1") is True
    assert ir.excludes("train-resnet") is False
    assert ir.excludes(None) is False and ir.excludes("") is False


@pytest.mark.parametrize("bad", [
    {"action": "kill"},                 # warn|cancel 이 아님
    {"minutes": 0},                     # 1분 미만
    {"minutes": "60"},                  # 문자열
    {"check_every_s": 5},               # 하한(10초) 미만 — 감시자가 노드 부하가 된다
    {"util_thr": -1},                   # 음수 임계
    {"cpu_thr_s": -0.1},
    {"grace_s": -5},
    {"enabled": "yes"},                 # true/false 가 아님
    {"exclude_job_name_prefixes": "abx-"},   # 배열이어야 한다
])
def test_broken_idle_reclaim_fails_loudly(bad):
    """`IdleReclaim.from_dict` 자체는 크게 실패한다 — 값이 틀렸다는 걸 숨기지 않는다."""
    with pytest.raises(ValueError) as e:
        config.IdleReclaim.from_dict(bad)
    assert "idle_reclaim" in str(e.value)     # 어느 키가 문제인지 메시지에 있다


@pytest.mark.parametrize("bad", [{"action": "kill"}, {"minutes": 0}, {"enabled": "yes"}])
def test_broken_idle_block_does_not_take_the_rest_of_the_policy_down(bad, caplog):
    """🔴 폭발 반경은 블록 안에 가둔다.

    예전엔 `Policy.from_dict` 가 ValueError 를 올려 `load_policy` 가 **파일을 통째로**
    건너뛰었다 — idle_reclaim 오타 하나로 GPU 타입까지 사라져 2026-09-12 사고(모든 gpu=
    이름이 거부됨)가 재발한다. 이제 감시자만 끄고 사유를 들고 간다.
    """
    import logging

    with caplog.at_level(logging.WARNING):
        p = Policy.from_dict({**SITE, "idle_reclaim": bad})
    assert p.names == ["h100", "mi300"]              # GPU 타입은 정상 로드
    assert p.idle_reclaim.enabled is False
    assert p.idle_reclaim.error and "idle_reclaim" in p.idle_reclaim.error
    assert any("idle_reclaim" in r.getMessage() for r in caplog.records), caplog.text


def test_broken_idle_block_still_loads_the_file(tmp_path, monkeypatch):
    """파일을 건너뛰지 않는다 — 정책 파일의 나머지는 그대로 쓴다."""
    home = tmp_path / "home.json"
    home.write_text(json.dumps({**SITE, "idle_reclaim": {"action": "kill"}}), encoding="utf-8")
    monkeypatch.delenv(config.POLICY_ENV, raising=False)
    monkeypatch.setattr(config, "DEFAULT_POLICY_PATH", home)
    monkeypatch.setattr(config, "SITE_POLICY_PATH", tmp_path / "없음.json")
    pol = config.load_policy()
    assert pol is not None and pol.names == ["h100", "mi300"]
    assert pol.idle_reclaim.error is not None and pol.idle_reclaim.enabled is False


def test_idle_policy_reads_file_when_process_cache_is_empty(tmp_path, monkeypatch):
    """이스케이프 경로는 sinfo 를 안 읽는다 — 그래도 파일의 idle 설정은 살아야 한다."""
    f = tmp_path / "policy.json"
    f.write_text(json.dumps({**SITE, "idle_reclaim": {"enabled": True, "minutes": 15}}),
                 encoding="utf-8")
    monkeypatch.setenv(config.POLICY_ENV, str(f))
    monkeypatch.setattr(config, "_CACHED", None)
    ir = config.idle_policy()
    assert ir.enabled is True and ir.minutes == 15


def test_idle_policy_prefers_process_cache(monkeypatch):
    monkeypatch.setattr(config, "_CACHED",
                        Policy.from_dict({**SITE, "idle_reclaim": {"enabled": True}}))
    assert config.idle_policy().enabled is True
    monkeypatch.setattr(config, "_CACHED", Policy.from_dict(SITE))
    assert config.idle_policy().enabled is False


def test_idle_policy_without_any_policy_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv(config.POLICY_ENV, str(tmp_path / "없는파일.json"))
    monkeypatch.setattr(config, "_CACHED", None)
    assert config.idle_policy() == config.IdleReclaim()


# ── 제출 한도 (limits) ────────────────────────────────────────────────────────
# 적정 한도는 사이트의 사용 패턴이 정한다. 코드에 박아두면 계정마다 환경변수를 심는
# 수밖에 없고(아무도 안 심는다), 정상 스윕을 돌리던 사람이 60초 안에 막힌다(2026-09-23 실사고).

def test_limits_defaults_when_block_absent():
    p = Policy.from_dict(SITE)                      # 블록이 아예 없는 정책
    assert p.limits == config.Limits()
    assert p.limits.max_submits_per_min == config.DEFAULT_MAX_SUBMITS_PER_MIN == 12
    assert p.limits.configured is False and p.limits.error is None


def test_limits_parsed():
    p = Policy.from_dict({**SITE, "limits": {"max_submits_per_min": 20}})
    assert p.limits.max_submits_per_min == 20 and p.limits.configured is True


def test_limits_zero_is_a_valid_full_block():
    """정책으로도 전면 차단을 걸 수 있어야 한다(0 = 제출 금지). 하한은 0."""
    p = Policy.from_dict({**SITE, "limits": {"max_submits_per_min": 0}})
    assert p.limits.max_submits_per_min == 0 and p.limits.configured is True


@pytest.mark.parametrize("bad", [
    {"max_submits_per_min": -1},        # 음수
    {"max_submits_per_min": "12"},      # 문자열
    {"max_submits_per_min": True},      # bool 은 정수로 받지 않는다
    {"max_submits_per_min": 1.5},       # 정수가 아님
])
def test_broken_limits_fails_loudly(bad):
    with pytest.raises(ValueError) as e:
        config.Limits.from_dict(bad)
    assert "limits.max_submits_per_min" in str(e.value)     # 어느 키가 문제인지 메시지에 있다


def test_limits_block_must_be_an_object():
    with pytest.raises(ValueError) as e:
        config.Limits.from_dict([12])
    assert "limits" in str(e.value)


def test_broken_limits_block_does_not_take_the_rest_of_the_policy_down(caplog):
    """idle_reclaim 과 같은 처리 — 폭발 반경을 블록 안에 가둔다."""
    import logging

    with caplog.at_level(logging.WARNING):
        p = Policy.from_dict({**SITE, "limits": {"max_submits_per_min": -1}})
    assert p.names == ["h100", "mi300"]                      # GPU 타입은 정상 로드
    assert p.limits.max_submits_per_min == config.DEFAULT_MAX_SUBMITS_PER_MIN
    assert p.limits.error and "limits.max_submits_per_min" in p.limits.error
    assert p.limits.configured is False                      # 기본값으로 동작 중임을 출처가 말해준다
    assert any("limits" in r.getMessage() for r in caplog.records), caplog.text
