"""서버 계층의 유휴 반납 연동 — 정책 분기·주입·알림.

기존 서버 테스트와 같은 방식으로 mock 한다: `availability.collect`·`_run_sbatch`·`run` 을
가짜로 바꾸고 정책은 `config._CACHED` 로 주입한다. 판정 로그·마커는 conftest 의 autouse
픽스처가 `SLURM_MCP_DECISIONS_DIR` 로 tmp 에 격리해 둔 것을 그대로 쓴다(개발 머신의
실사용 로그를 건드리면 안 된다 — 2026-09-08 실사고).
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("fastmcp")

from slurm_mcp import config, decisions, server  # noqa: E402
from slurm_mcp.config import Policy  # noqa: E402
from slurm_mcp.slurmcmd import CmdResult  # noqa: E402

from conftest import SAMPLE_SITE  # noqa: E402

IDLE_ON = {"enabled": True, "action": "cancel", "minutes": 45, "check_every_s": 60}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """서버가 보는 홈을 tmp 로 — `ensure_watchdog` 가 개발자 홈에 쓰면 안 된다."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setattr(server, "HOME", str(h))
    return h


@pytest.fixture
def idle_policy(monkeypatch):
    def set_policy(block=IDLE_ON):
        data = dict(SAMPLE_SITE)
        if block is not None:
            data["idle_reclaim"] = block
        monkeypatch.setattr(config, "_CACHED", Policy.from_dict(data))
    return set_policy


@pytest.fixture
def cluster(monkeypatch):
    nodes = [{"node": "node-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1,
              "free": 1, "state": "idle", "confidence": "both", "ssh_occupied": False}]
    avail = {"nodes": nodes, "warnings": [],
             "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1}}}
    monkeypatch.setattr(server.availability, "collect", lambda: dict(avail))


@pytest.fixture
def fake_sbatch(monkeypatch):
    def ok(payload, rr):
        payload.update(job_id="4242", submitted=True)
        return payload
    monkeypatch.setattr(server, "_run_sbatch", ok)


def _has_watchdog(payload) -> bool:
    return "idle_watch.py" in payload.get("script", "")


# ── 두뇌 경로 ────────────────────────────────────────────────────────────────

def test_policy_enabled_injects_watchdog(home, idle_policy, cluster):
    idle_policy()
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1,
                          job_name="train", dry_run=True)
    assert "error" not in r and _has_watchdog(r)
    assert r["idle_reclaim"] == {"enabled": True, "action": "cancel", "minutes": 45}
    assert r["resources"]["idle_reclaim"] == "cancel:45m"
    assert "--minutes 45" in r["script"] and "--action cancel" in r["script"]
    assert str(decisions.log_path()) in r["script"]     # 로그 경로는 서버가 해석해 넘긴다


def test_policy_disabled_injects_nothing(home, idle_policy, cluster):
    idle_policy(None)                                   # idle_reclaim 블록 없는 사이트
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1, dry_run=True)
    assert not _has_watchdog(r)
    assert r["idle_reclaim"] == {"enabled": False, "action": None, "minutes": None}


def test_per_job_opt_out(home, idle_policy, cluster):
    idle_policy()
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1,
                          idle_reclaim=False, dry_run=True)
    assert not _has_watchdog(r) and r["idle_reclaim"]["enabled"] is False
    assert not any("idle" in w for w in r["warnings"])  # 본인이 끈 것이니 경고하지 않는다


def test_explicit_request_when_site_disabled_warns(home, idle_policy, cluster):
    idle_policy(None)
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1,
                          idle_reclaim=True, dry_run=True)
    assert not _has_watchdog(r)
    assert any("꺼져 있어" in w for w in r["warnings"]), r["warnings"]


def test_excluded_job_name_is_not_watched(home, idle_policy, cluster):
    """`abx-` 는 측정 실험 잡이다 — 감시자가 붙으면 그 자체가 교란이 된다."""
    idle_policy()
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1,
                          job_name="abx-seminar-3", dry_run=True)
    assert not _has_watchdog(r)


def test_excluded_name_from_script_directive(home, idle_policy, cluster):
    """script 모드는 스크립트가 적은 이름이 유효값 — 제외 판정도 그걸 봐야 한다."""
    idle_policy()
    r = server.submit_job(script="#!/bin/bash\n#SBATCH --job-name=abx-x\nsrun t\n",
                          gpu="a6000", gpus=1, dry_run=True)
    assert not _has_watchdog(r)


def test_dry_run_does_not_touch_home(home, idle_policy, cluster):
    """검토가 부작용을 남기면 안 된다 — 감시자 파일은 실제 제출 때만 쓴다."""
    idle_policy()
    server.submit_job(command="python t.py", gpu="a6000", gpus=1, dry_run=True)
    assert not (home / "slurm-mcp").exists() and not (home / ".slurm-mcp").exists()


def test_real_submit_installs_watchdog(home, idle_policy, cluster, fake_sbatch):
    idle_policy()
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1, job_name="train")
    assert r.get("submitted") and _has_watchdog(r)
    installed = home / ".slurm-mcp" / "bin" / "idle_watch.py"
    assert installed.is_file() and "idle_watch" in installed.read_text(encoding="utf-8")


def test_watchdog_install_failure_does_not_block_submission(home, idle_policy, cluster,
                                                            fake_sbatch, monkeypatch):
    """감시자 설치 실패가 제출을 막으면 안 된다 — 주입만 생략하고 경고로 알린다."""
    idle_policy()
    monkeypatch.setattr(server.submit, "ensure_watchdog", lambda h: None)
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1)
    assert r.get("submitted") and not _has_watchdog(r)
    assert any("설치하지 못해" in w for w in r["warnings"]), r["warnings"]


# ── 이스케이프 경로(partition 명시 — 두뇌·가용성 수집 없음) ──────────────────

def test_escape_path_also_gets_the_watchdog(home, idle_policy):
    """🔴 이 경로는 availability 를 아예 수집하지 않는다 — 정책을 파일/캐시에서 읽어야 한다."""
    idle_policy()
    r = server.submit_job(command="python t.py", partition="a6000", gpus=1, dry_run=True)
    assert _has_watchdog(r) and r["idle_reclaim"]["enabled"] is True


def test_escape_path_opt_out(home, idle_policy):
    idle_policy()
    r = server.submit_job(command="python t.py", partition="a6000", gpus=1,
                          idle_reclaim=False, dry_run=True)
    assert not _has_watchdog(r)


def test_escape_path_with_no_policy_at_all(home, monkeypatch, tmp_path):
    """정책이 없는 사이트(자동 발견)에서는 감시자도 없다 — 파일이 유일한 출처다."""
    monkeypatch.setattr(config, "_CACHED", None)
    monkeypatch.setenv(config.POLICY_ENV, str(tmp_path / "없는파일.json"))
    r = server.submit_job(command="python t.py", partition="a6000", gpus=1, dry_run=True)
    assert not _has_watchdog(r) and r["idle_reclaim"]["enabled"] is False


# ── 감시자 이벤트 회수(get_job_status·notices) ───────────────────────────────

def _write_events(*records):
    path = decisions.log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _idle_event(ts, event="idle_warn", job_id="4242", **kw):
    base = {"ts": ts, "event": event, "user": "tester", "call_id": "c1", "job_id": job_id,
            "job_name": "train", "path": "watchdog", "idle_minutes": 45, "action": "cancel"}
    base.update(kw)
    return base


@pytest.fixture
def no_slurm(monkeypatch):
    monkeypatch.setattr(server, "run", lambda *a, **kw: CmdResult(0, "", ""))


def test_get_job_status_returns_idle_events(no_slurm):
    _write_events(
        {"ts": "2026-09-17T00:00:00+00:00", "event": "submitted", "job_id": "4242"},
        _idle_event("2026-09-17T01:00:00+00:00"),
        _idle_event("2026-09-17T01:02:00+00:00", event="idle_cancel"),
        _idle_event("2026-09-17T01:05:00+00:00", job_id="9999"),
    )
    r = server.get_job_status("4242")
    assert [e["event"] for e in r["idle_events"]] == ["idle_warn", "idle_cancel"]
    assert r["idle_events"][0]["idle_minutes"] == 45
    assert set(r["idle_events"][0]) == {"ts", "event", "idle_minutes", "action", "idle_reason"}


def test_get_job_status_without_log_is_empty(no_slurm):
    assert server.get_job_status("1")["idle_events"] == []


def test_notices_are_delivered_once(no_slurm):
    _write_events(_idle_event("2026-09-17T01:00:00+00:00"))
    first = server.get_queue()
    assert [n["event"] for n in first["notices"]] == ["idle_warn"]
    assert first["notices"][0]["job_id"] == "4242"

    second = server.get_queue()
    assert "notices" not in second            # 마커가 갱신돼 같은 것을 다시 보여주지 않는다

    _write_events(_idle_event("2026-09-17T02:00:00+00:00", event="idle_cancel"))
    third = server.get_queue()
    assert [n["event"] for n in third["notices"]] == ["idle_cancel"]


def test_watch_started_is_not_a_notice_but_stays_in_idle_events(no_slurm):
    """0.4.4 부착 기록은 잡마다 생긴다 — 알림으로 띄우지 않고 `idle_events` 에만 남긴다."""
    _write_events(_idle_event("2026-09-17T00:30:00+00:00", event="idle_watch_started"))
    assert "notices" not in server.get_queue()
    r = server.get_job_status("4242")
    assert [e["event"] for e in r["idle_events"]] == ["idle_watch_started"]
    _write_events(_idle_event("2026-09-17T01:00:00+00:00"))
    assert [n["event"] for n in server.get_queue()["notices"]] == ["idle_warn"]   # 경고는 그대로 알린다


def test_notices_ride_along_with_submit(home, idle_policy, cluster, fake_sbatch):
    idle_policy()
    _write_events(_idle_event("2026-09-17T03:00:00+00:00"))
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1, job_name="train")
    assert r.get("submitted") and r["notices"][0]["event"] == "idle_warn"


def test_broken_log_never_breaks_the_response(no_slurm):
    path = decisions.log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"event": "idle_warn" 깨진 줄\n쓰레기\n', encoding="utf-8")
    r = server.get_job_status("4242")
    assert r["idle_events"] == [] and "notices" not in r


def test_unwritable_marker_still_returns_notices(no_slurm, monkeypatch):
    """마커를 못 써도 알림은 준다(다음 호출에 또 보일 뿐) — 응답을 깨지 않는다."""
    _write_events(_idle_event("2026-09-17T04:00:00+00:00"))
    real_write = server.decisions.log_dir

    class _Boom:
        def __truediv__(self, other):
            raise OSError("읽기 전용")

    monkeypatch.setattr(server.decisions, "log_dir", lambda: _Boom())
    r = server.get_queue()
    assert "notices" not in r          # 로그 경로 자체를 못 구하면 조용히 넘어간다
    monkeypatch.setattr(server.decisions, "log_dir", real_write)


def test_notices_are_capped_but_the_marker_advances(no_slurm):
    """첫 호출이 몇 달치를 쏟아내지 않는다 — 최신 N건만, 마커는 끝까지 민다."""
    _write_events(*[_idle_event(f"2026-09-17T05:{i:02d}:00+00:00") for i in range(7)])
    first = server.get_queue()
    assert len(first["notices"]) == server.NOTICE_MAX
    assert first["notices"][-1]["ts"] == "2026-09-17T05:06:00+00:00"   # 최신이 들어온다
    assert "notices" not in server.get_queue()                         # 남은 것도 다시 안 보여준다


def test_broken_policy_block_warns_on_every_submit(home, cluster, monkeypatch):
    """🔴 오타는 조용히 삼키지도, GPU 배치까지 깨지도 않는다 — 제출 응답의 경고로 드러난다."""
    monkeypatch.setattr(config, "_CACHED",
                        Policy.from_dict({**SAMPLE_SITE, "idle_reclaim": {"action": "kill"}}))
    r = server.submit_job(command="python t.py", gpu="a6000", gpus=1, dry_run=True)
    assert "error" not in r and not _has_watchdog(r)          # 배치 자체는 정상 동작
    assert any("정책 블록이 잘못돼" in w for w in r["warnings"]), r["warnings"]


def test_broken_policy_block_warns_even_when_opted_out(home, cluster, monkeypatch):
    monkeypatch.setattr(config, "_CACHED",
                        Policy.from_dict({**SAMPLE_SITE, "idle_reclaim": {"minutes": 0}}))
    r = server.submit_job(command="python t.py", partition="a6000", gpus=1,
                          idle_reclaim=False, dry_run=True)
    assert any("정책 블록이 잘못돼" in w for w in r["warnings"]), r["warnings"]
