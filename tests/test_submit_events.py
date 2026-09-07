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

from slurm_mcp import config, server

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
