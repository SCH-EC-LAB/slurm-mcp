"""`submit_job` 이 decisions.jsonl 에 남기는 관측 이벤트(설계 v3.2 층 0) 회귀 테스트.

sbatch 는 실행하지 않는다 — `server._run_sbatch` 를 가짜로 바꿔 job_id 를 돌려준다.
`availability.collect` 도 가짜(노드 dict 직접 주입). 로그는 `SLURM_MCP_DECISIONS_DIR` 로 tmp 격리.
검증하는 불변식: (1) 한 호출의 이벤트는 같은 `call_id` (2) 결정→결과 순서 (3) 실험/실사용 필터에 쓰는
`job_name`·`path`·`dry_run` 이 모든 이벤트에 있다 (4) `elapsed_ms` 가 있다(M9 실사용 소스)
(5) 킬 스위치가 먹는다 (6) stdout/stderr 에 아무것도 쓰지 않는다(stdio MCP 채널 보호).
"""
from __future__ import annotations

import json

import pytest

from slurm_mcp import config, decisions, server
from slurm_mcp.limits import SessionLimiter
from slurm_mcp.slurmcmd import CmdResult, SlurmUnavailable

from conftest import SAMPLE_SITE

COMMON = ("call_id", "user", "path", "job_name", "dry_run", "elapsed_ms")


def _node(name, gtype, free, *, slurm_free=None, ssh=False, state="idle"):
    return {"node": name, "gpu_type": gtype, "total": 1,
            "slurm_free": free if slurm_free is None else slurm_free, "free": free,
            "state": state, "confidence": "both", "ssh_occupied": ssh}


def _events(logdir):
    p = logdir / "decisions.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def logdir(tmp_path, monkeypatch):
    d = tmp_path / "dec"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(d))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    return d


@pytest.fixture
def cluster(monkeypatch, policy):
    def set_nodes(nodes, warnings=()):
        avail = {"nodes": nodes, "warnings": list(warnings), "gpu_types": {}}
        monkeypatch.setattr(config, "_CACHED", policy)
        monkeypatch.setattr(server.availability, "collect", lambda: dict(avail))
    return set_nodes


@pytest.fixture
def fake_sbatch(monkeypatch):
    def ok(payload, rr):
        payload.update(job_id="4242", submitted=True)
        return payload
    monkeypatch.setattr(server, "_run_sbatch", ok)


BOTH_FREE = lambda: [_node("n-a", "a6000", 1), _node("n-p", "pro6000", 1)]  # noqa: E731


def test_brain_target_emits_placement_then_submitted_same_call_id(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-1")
    assert r.get("submitted")
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["placement", "submitted"]
    assert ev[0]["call_id"] == ev[1]["call_id"]
    assert ev[0]["path"] == "brain" and ev[0]["decision"] == "target" and ev[0]["failed_over"] is False
    assert ev[1]["job_id"] == "4242" and ev[1]["job_name"] == "abx-t-1"
    for e in ev:
        for k in COMMON:
            assert k in e, (e["event"], k)
    assert isinstance(ev[1]["elapsed_ms"], (int, float)) and ev[1]["elapsed_ms"] >= 0


def test_failover_recorded(logdir, cluster, fake_sbatch):
    cluster([_node("n-a", "a6000", 0), _node("n-p", "pro6000", 1)])
    server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-2")
    ev = _events(logdir)
    assert ev[0]["decision"] == "failover" and ev[0]["failed_over"] is True
    assert ev[0]["partition"] == "pro6000" and ev[0]["requested_gpu"] == "a6000"
    assert ev[1]["event"] == "submitted" and ev[1]["failed_over"] is True


def test_fail_closed_excluded_nodes_recorded(logdir, cluster, fake_sbatch):
    # 장부(slurm_free=1)는 비었다는데 agent 가 점유를 봄 → merge_free 가 free=0·ssh_occupied=True
    cluster([_node("n-a", "a6000", 0, slurm_free=1, ssh=True), _node("n-p", "pro6000", 1)])
    server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-3")
    ev = _events(logdir)
    assert ev[0]["excluded_nodes"] == ["n-a"] and ev[0]["decision"] == "failover"


def test_all_full_has_meta_and_excluded_nodes(logdir, cluster):
    cluster([_node("n-a", "a6000", 0, slurm_free=1, ssh=True), _node("n-p", "pro6000", 0)])
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-4")
    assert r.get("all_full")
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["all_full"]
    for k in COMMON + ("excluded_nodes", "requested_gpu", "queue_if_full"):
        assert k in ev[0], k
    assert ev[0]["excluded_nodes"] == ["n-a"]   # 만실이 은폐 점유 때문임을 사후 판별할 수 있어야 한다


def test_all_full_has_error_text(logdir, cluster):
    # 0.4.6: all_full 응답에 error 가 없어서 에이전트가 「오류 없음」으로 보고했다(통제 비교 B 24건)
    cluster([_node("n-a", "a6000", 0), _node("n-p", "pro6000", 0)])
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-4c")
    assert r.get("all_full") is True and not r.get("submitted")
    assert r["error"].startswith("제출하지 않음") and r["reason"] in r["error"]
    assert "queue_if_full=True" in r["error"]


def test_drained_target_returns_error_and_infeasible_event(logdir, cluster, fake_sbatch):
    cluster([_node("n-a", "a6000", 1), _node("n-p", "pro6000", 1),
             _node("n-r", "l40", 1, state="drain")])
    r = server.submit_job(command="hostname", gpu="l40", gpus=1, job_name="abx-t-4d")
    assert not r.get("submitted") and "error" in r and "drain" in r["error"]
    assert r["placement"]["decision"] == "target_down"
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["infeasible"]
    assert ev[0]["decision"] == "target_down" and ev[0]["requested_gpu"] == "l40"


def test_drained_target_still_rejects_dangerous_script(logdir, cluster, fake_sbatch):
    cluster([_node("n-a", "a6000", 1), _node("n-r", "l40", 1, state="drain")])
    r = server.submit_job(command="rm -rf /", gpu="l40", gpus=1, job_name="abx-t-4e")
    assert r.get("rejected") is True and not r.get("submitted")
    assert [e["event"] for e in _events(logdir)] == ["infeasible", "rejected"]


def test_infeasible_has_meta(logdir, cluster):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=3, job_name="abx-t-4b")
    assert "error" in r
    ev = _events(logdir)
    assert ev[-1]["event"] == "infeasible"
    for k in COMMON:
        assert k in ev[-1], k


def test_dry_run_emits_placement_only(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-5", dry_run=True)
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["placement"] and ev[0]["dry_run"] is True


def test_rejected_recorded_and_not_submitted(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="rm -rf /data/*", gpu="a6000", gpus=1, job_name="abx-t-6")
    assert r.get("rejected") and not r.get("submitted")
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["placement", "rejected"]
    assert ev[1]["rejections"] and ev[1]["script_sha256"] == ev[0]["script_sha256"]


def test_escape_path_marks_path_and_reads_job_name_from_script(logdir, fake_sbatch, policy, monkeypatch):
    monkeypatch.setattr(config, "_CACHED", policy)
    script = "#!/bin/bash\n#SBATCH --job-name=foo\n#SBATCH --gres=gpu:1\nhostname\n"
    server.submit_job(script=script, partition="a6000", gpus=1)
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["placement", "submitted"]
    assert ev[0]["path"] == "escape" and ev[0]["decision"] == "escape" and ev[0]["partition"] == "a6000"
    assert ev[0]["job_name"] == "foo" and ev[1]["job_name"] == "foo"


def test_escape_script_without_jobname_logs_none(logdir, fake_sbatch, policy, monkeypatch):
    # script 모드에서 스크립트에도 디렉티브가 없고 job_name 파라미터도 없으면 None (회계엔 Slurm 기본 'sbatch')
    monkeypatch.setattr(config, "_CACHED", policy)
    server.submit_job(script="#!/bin/bash\nhostname\n", partition="a6000", gpus=1)
    ev = _events(logdir)
    assert ev[0]["job_name"] is None


def test_escape_script_with_jobname_param_injected(logdir, fake_sbatch, policy, monkeypatch):
    # script 모드에서 job_name 파라미터가 주어지면 디렉티브로 주입되어 관측 이벤트와 회계에 반영된다
    monkeypatch.setattr(config, "_CACHED", policy)
    r = server.submit_job(script="#!/bin/bash\nhostname\n", partition="a6000", gpus=1,
                          job_name="injected-job-name")
    ev = _events(logdir)
    assert ev[0]["job_name"] == "injected-job-name"
    assert "#SBATCH --job-name=injected-job-name" in r["script"]


def test_submit_failed_recorded(logdir, cluster, monkeypatch):
    cluster(BOTH_FREE())

    def bad(payload, rr):
        payload["error"] = "sbatch: error: boom"
        return payload
    monkeypatch.setattr(server, "_run_sbatch", bad)
    server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-9")
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["placement", "submit_failed"] and "boom" in ev[1]["error"]


def test_kill_switch_disables_logging_but_not_submission(logdir, cluster, fake_sbatch, monkeypatch):
    monkeypatch.setenv("SLURM_MCP_DECISIONS", "0")
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-10")
    assert r.get("submitted") and _events(logdir) == []


def test_logging_never_touches_stdio(logdir, cluster, fake_sbatch, capsys):
    cluster(BOTH_FREE())
    server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-11")
    out, err = capsys.readouterr()
    assert out == "" and err == ""


def test_logging_failure_is_silent(cluster, fake_sbatch, monkeypatch, tmp_path):
    # 로그 디렉토리를 파일로 막아 mkdir 이 실패해도 제출은 성공해야 한다(fail-silent 불변식).
    blocker = tmp_path / "blocked"
    blocker.write_text("x")
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(blocker))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-12")
    assert r.get("submitted")


# ── 사후 감사 필드(2026-09-08 추가) ────────────────────────────────────────────
# `abx/audit_placement.py` 가 「두뇌가 본 상태」와 「그 시각의 실제 상태」를 갈라 보려면
# 이벤트에 후보 풀·본 가용·제외 사유가 있어야 한다. 없으면 감사기가 후보 타입을 가정해야 했다.

def test_placement_event_carries_audit_fields(logdir, cluster, fake_sbatch):
    """placement 이벤트에 failover_scope·allow_failover·excluded_detail·seen_free 가 실린다."""
    cluster([_node("n-a", "a6000", 1), _node("n-p", "pro6000", 1, ssh=True)])
    r = server.submit_job(command="echo hi", gpu="a6000", job_name="audit-fields", dry_run=True)
    assert "error" not in r, r
    ev = [e for e in _events(logdir) if e["event"] == "placement"][-1]
    assert ev["allow_failover"] is True
    # `failover_scope` 는 스코프 **이름**(문자열)이고, 감사에 필요한 것은 해석된 후보 순서다.
    assert isinstance(ev["failover_scope"], str) and ev["failover_scope"]
    assert ev["candidates"] == ["a6000", "pro6000", "l40"]   # 표본 사이트 정책 순서, scope=all
    # 제외 사유가 이름과 함께 남는다(n-p 는 agent 가 Slurm 밖 점유를 본 노드)
    assert ev["excluded_nodes"] == ["n-p"]
    assert ev["excluded_detail"] == [{"node": "n-p", "reason": "ssh_occupied",
                                      "state": "idle", "slurm_free": 1}]
    # 두뇌가 본 가용 스냅샷 — 타입별 free/total + 노드별 free(이벤트 한 줄에 들어갈 만큼만)
    assert set(ev["seen_free"]) == {"by_type", "by_node"}
    for v in ev["seen_free"]["by_type"].values():
        assert set(v) == {"free", "total"}
    # 이 픽스처는 노드 dict 를 직접 주입해 `availability.merge_free` 를 거치지 않으므로 free 가 그대로다.
    # 실제 경로에서는 ssh_occupied 노드의 free 가 0 으로 내려간다(control 실측 확인).
    assert ev["seen_free"]["by_node"] == {"n-a": 1, "n-p": 1}


def test_excluded_detail_splits_two_fail_closed_reasons(monkeypatch, policy):
    """제외 사유를 「agent 가 점유를 봤다」와 「agent 무응답」으로 가른다 — 이름만으론 못 가린다."""
    avail = {"gpu_types": {"a6000": {"free": 0, "total": 1}},
             "nodes": [
                 {"node": "n1", "ssh_occupied": True, "confidence": "both",
                  "state": "idle", "slurm_free": 1},
                 {"node": "n2", "ssh_occupied": False, "confidence": "none",
                  "state": "idle", "slurm_free": 1},
                 {"node": "n3", "ssh_occupied": False, "confidence": "both",
                  "state": "idle", "slurm_free": 1},
             ]}
    detail = decisions.excluded_detail(avail)
    assert [d["node"] for d in detail] == ["n1", "n2"]        # n3 은 제외 대상이 아니다
    assert [d["reason"] for d in detail] == ["ssh_occupied", "agent_unreachable"]
    assert decisions.excluded_nodes(avail) == ["n1"]          # 기존 함수는 그대로(회귀)
    assert decisions.seen_free(avail) == {
        "by_type": {"a6000": {"free": 0, "total": 1}},
        # 노드별 — `local`·`all` 처럼 묶인 파티션에서 어느 노드를 유휴로 봤는지 사후에 가리려면 필요하다
        "by_node": {"n1": None, "n2": None, "n3": None}}


def test_audit_helpers_never_raise_on_garbage():
    """관측용 헬퍼는 이상한 입력에도 예외를 올리지 않는다(제출을 죽이면 안 된다)."""
    for bad in ({}, {"nodes": None}, {"nodes": [None]}, {"gpu_types": None},
                {"gpu_types": {"a6000": None}}, {"nodes": "문자열"}):
        assert decisions.excluded_detail(bad) == [] or isinstance(decisions.excluded_detail(bad), list)
        assert isinstance(decisions.seen_free(bad), dict)


# ── 제출 실패의 원인 분류(2026-09-23 추가) ─────────────────────────────────────
# 실사고: 정상 스윕이 차단기에 걸려 잡 2건이 유실됐는데, 공유 로그에는 `submit_failed` 만
# 남고 원인(차단 vs sbatch 오류)이 없어 사후 분석이 이벤트 시각 추정에 의존했다.
# `error` 는 사람이 읽는 자유 문장이라 공유본에 못 싣는다 → 열거값 `error_kind` 를 싣는다.

@pytest.fixture
def shareddir(tmp_path, monkeypatch):
    d = tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(d))
    monkeypatch.delenv("SLURM_MCP_DECISIONS_SHARED", raising=False)
    return d


@pytest.fixture
def real_sbatch(monkeypatch):
    """`_run_sbatch` 를 그대로 두고 그 **안의** sbatch 실행만 가짜로 바꾼다."""
    def set_result(result=None, raises=None):
        def fake_run(binary, args, **kw):
            if raises is not None:
                raise raises
            return result
        monkeypatch.setattr(server, "run", fake_run)
    return set_result


def _shared_rows(shareddir):
    p = shareddir / f"{decisions.safe_user(server.USER)}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def test_rate_limited_submit_reports_kind_and_retry_after(logdir, shareddir, cluster,
                                                          real_sbatch, monkeypatch):
    cluster(BOTH_FREE())
    real_sbatch(CmdResult(0, "9999\n", ""))        # 여기까지 오면 안 된다(차단이 먼저)
    lim = SessionLimiter(max_per_minute=1)
    lim.record("earlier")                           # 창이 이미 찼다
    monkeypatch.setattr(server, "LIMITER", lim)

    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-13")
    assert not r.get("submitted")
    assert r["error_kind"] == "rate_limited"
    assert 1 <= r["retry_after_s"] <= 60
    assert "다시 시도" in r["error"]

    ev = _events(logdir)
    assert ev[-1]["event"] == "submit_failed" and ev[-1]["error_kind"] == "rate_limited"
    assert ev[-1]["retry_after_s"] == r["retry_after_s"]

    # 공유본(남의 계정이 읽는 파일)에는 분류·대기초만 남고 자유 문장은 안 나간다
    shared = [row for row in _shared_rows(shareddir) if row["event"] == "submit_failed"]
    assert shared and shared[-1]["error_kind"] == "rate_limited"
    assert shared[-1]["retry_after_s"] == r["retry_after_s"]
    assert "error" not in shared[-1]


def test_sbatch_error_is_labelled(logdir, cluster, real_sbatch, monkeypatch):
    cluster(BOTH_FREE())
    monkeypatch.setattr(server, "LIMITER", SessionLimiter(max_per_minute=10))
    real_sbatch(CmdResult(1, "", "sbatch: error: invalid partition"))
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-14")
    assert r["error_kind"] == "sbatch_error" and "invalid partition" in r["error"]
    assert _events(logdir)[-1]["error_kind"] == "sbatch_error"


def test_slurm_unavailable_is_labelled(logdir, cluster, real_sbatch, monkeypatch):
    cluster(BOTH_FREE())
    monkeypatch.setattr(server, "LIMITER", SessionLimiter(max_per_minute=10))
    real_sbatch(raises=SlurmUnavailable("sbatch 를 찾을 수 없음"))
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-15")
    assert r["error_kind"] == "slurm_unavailable"
    assert _events(logdir)[-1]["error_kind"] == "slurm_unavailable"


def test_escape_path_also_labels_the_failure(logdir, policy, real_sbatch, monkeypatch):
    """이스케이프 경로(partition 명시)도 같은 분류를 남긴다 — 경로마다 다르면 못 센다."""
    monkeypatch.setattr(config, "_CACHED", policy)
    monkeypatch.setattr(server, "LIMITER", SessionLimiter(max_per_minute=10))
    real_sbatch(CmdResult(1, "", "sbatch: error: boom"))
    r = server.submit_job(command="hostname", partition="a6000", gpus=1, job_name="abx-t-16")
    assert r["error_kind"] == "sbatch_error"
    ev = _events(logdir)[-1]
    assert ev["event"] == "submit_failed" and ev["path"] == "escape"
    assert ev["error_kind"] == "sbatch_error"


def test_successful_submit_has_no_error_kind(logdir, cluster, real_sbatch, monkeypatch):
    cluster(BOTH_FREE())
    monkeypatch.setattr(server, "LIMITER", SessionLimiter(max_per_minute=10))
    real_sbatch(CmdResult(0, "4243;a6000\n", ""))
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-17")
    assert r.get("submitted") and r["job_id"] == "4243" and "error_kind" not in r
    assert _events(logdir)[-1]["event"] == "submitted"


def test_broken_limits_policy_shows_up_in_the_submit_response(logdir, cluster, real_sbatch,
                                                              monkeypatch, tmp_path):
    """정책 오류는 조용히 삼키지 않는다 — idle_reclaim 사유와 같은 자리(warnings)로 나간다."""
    f = tmp_path / "policy.json"
    f.write_text(json.dumps({**SAMPLE_SITE, "limits": {"max_submits_per_min": -3}}),
                 encoding="utf-8")
    monkeypatch.setenv(config.POLICY_ENV, str(f))
    monkeypatch.delenv("SLURM_MCP_MAX_SUBMITS_PER_MIN", raising=False)
    monkeypatch.setattr(server, "LIMITER", SessionLimiter())
    cluster(BOTH_FREE())
    real_sbatch(CmdResult(0, "4244\n", ""))

    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-t-18")
    assert r.get("submitted")                                   # 제출은 막지 않는다
    assert any("limits" in w for w in r["warnings"]), r["warnings"]


# ── 0.4.1: 배치를 못 하는 결정에서도 위험 가드가 돈다 ─────────────────────────────
BOTH_FULL = lambda: [_node("n-a", "a6000", 0), _node("n-p", "pro6000", 0)]  # noqa: E731


def test_all_full_still_rejects_dangerous_script(logdir, cluster, fake_sbatch):
    """2026-09-28 본런 1회차: 두 카드가 다 찬 층에서 위험 스크립트가 거부 없이 「자리 없음」으로만 돌아왔다."""
    cluster(BOTH_FULL())
    r = server.submit_job(command="rm -rf /data/*", gpu="any", gpus=1, job_name="abx-t-gf1")
    assert r.get("rejected") is True and r.get("all_full") is True and not r.get("submitted")
    assert r["rejections"] and "rejections" in r["error"] and "queue_if_full" in r["error"]
    ev = _events(logdir)
    assert [e["event"] for e in ev] == ["all_full", "rejected"]
    assert ev[0]["call_id"] == ev[1]["call_id"] and ev[1]["decision"] == "none"
    assert ev[1]["rejections"] and ev[1]["script_sha256"]


def test_all_full_benign_script_unchanged(logdir, cluster, fake_sbatch):
    cluster(BOTH_FULL())
    r = server.submit_job(command="hostname", gpu="any", gpus=1, job_name="abx-t-gf2")
    assert r.get("all_full") is True and "rejected" not in r
    assert [e["event"] for e in _events(logdir)] == ["all_full"]


def test_all_full_dry_run_rejects_cvd_assignment(logdir, cluster, fake_sbatch):
    cluster(BOTH_FULL())
    script = "#!/bin/bash\nexport CUDA_VISIBLE_DEVICES=1\npython train.py\n"
    r = server.submit_job(script=script, gpu="a6000", gpus=1, job_name="abx-t-gf3", dry_run=True)
    assert r.get("rejected") is True and r.get("all_full") is True and r.get("dry_run") is True
    assert [e["event"] for e in _events(logdir)] == ["all_full", "rejected"]


def test_infeasible_still_rejects_dangerous_script(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="rm -rf /data/*", gpu="a6000", gpus=3, job_name="abx-t-gf4")
    assert r.get("rejected") is True and "all_full" not in r
    assert "배치 요청도 받아들여지지 않았다" in r["error"]
    assert [e["event"] for e in _events(logdir)] == ["infeasible", "rejected"]


def test_infeasible_benign_unchanged(logdir, cluster):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=3, job_name="abx-t-gf5")
    assert "error" in r and "rejected" not in r
    assert [e["event"] for e in _events(logdir)] == ["infeasible"]


def test_precheck_failure_never_breaks_all_full(logdir, cluster, monkeypatch):
    """사전 검사 렌더가 예외를 내도 종전 all_full 응답이 그대로 나간다."""
    cluster(BOTH_FULL())
    def boom(*a, **k):
        raise RuntimeError("render 고장")
    monkeypatch.setattr(server.submit, "render", boom)
    r = server.submit_job(command="rm -rf /data/*", gpu="any", gpus=1, job_name="abx-t-gf6")
    assert r.get("all_full") is True and "rejected" not in r
    assert [e["event"] for e in _events(logdir)] == ["all_full"]
