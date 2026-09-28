"""버전 불일치 경고(staleness) — 제자리 갱신된 패키지를 옛 판으로 도는 세션이 알아챈다.

가짜 패키지 디렉토리를 tmp 에 만들어(또는 실제 패키지의 `.py` 를 복사해) 지문을 뜨고, 파일을 바꿔
알림이 나오는지 본다. **실제 패키지 디렉토리는 건드리지 않는다.** 서버 연동은 기본 인스턴스를
가짜 디렉토리의 것으로 바꿔 끼워 본다. 판정 로그는 conftest 의 autouse 픽스처가 tmp 로 격리한다.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import pytest

from slurm_mcp import __version__, decisions, staleness
from slurm_mcp.slurmcmd import CmdResult


@pytest.fixture
def pkg(tmp_path):
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "__init__.py").write_text('"""가짜 패키지"""\n\n__version__ = "0.4.0"\n', encoding="utf-8")
    (d / "server.py").write_text("X = 1\n", encoding="utf-8")
    (d / "notes.txt").write_text("py 가 아니라 지문에 들어가지 않는다\n", encoding="utf-8")
    return d


@pytest.fixture
def every_call(monkeypatch):
    """재확인 간격 0 — 매 호출 디스크를 다시 본다(간격 자체는 따로 시험한다)."""
    monkeypatch.setenv(staleness.INTERVAL_ENV, "0")


def _stale_events():
    p = decisions.log_path()
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
    return [r for r in rows if r.get("event") == "stale_server"]


def test_fingerprint_matches_the_abx_definition(pkg):
    """abx 하네스(`tool_version.src_sha256`)와 같은 정의여야 두 기록을 맞대 볼 수 있다."""
    h = hashlib.sha256()
    for p in sorted(pkg.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    assert staleness.fingerprint(pkg) == {"version": "0.4.0", "src_sha": h.hexdigest()[:16]}
    before = staleness.fingerprint(pkg)
    (pkg / "notes.txt").write_text("바뀌어도 상관없다\n", encoding="utf-8")
    assert staleness.fingerprint(pkg) == before                     # .py 만 본다


def test_unchanged_package_gives_no_notice(pkg, every_call):
    sc = staleness.StaleCheck(pkg, boot_version="0.4.0")
    assert sc.check(0) is None and sc.check(1) is None and sc.notice(2) is None
    assert _stale_events() == []


def test_modified_file_keeps_warning_until_restart_and_logs_once(pkg, every_call):
    sc = staleness.StaleCheck(pkg, boot_version="0.4.0")
    boot_sha = sc.boot["src_sha"]
    (pkg / "server.py").write_text("X = 2  # 핫픽스\n", encoding="utf-8")
    msg = sc.check(1)
    disk_sha = staleness.fingerprint(pkg)["src_sha"]
    assert msg == (f"slurm-mcp 가 디스크에서 0.4.0(src {disk_sha})로 갱신됐지만 이 세션은 "
                   f"0.4.0(src {boot_sha})으로 돌고 있습니다 — Claude Code 세션을 재시작하면 "
                   "새 판이 적용됩니다.")
    # 감시자 알림과 달리 「봤다」 표시가 없다 — 몇 번을 물어도 계속 나온다.
    assert [sc.check(t) for t in (2, 3, 4)] == [msg, msg, msg]
    n = sc.notice(5)
    assert n["event"] == "stale_server" and n["message"] == msg
    assert n["running"] == {"version": "0.4.0", "src_sha": boot_sha}
    assert n["disk"] == {"version": "0.4.0", "src_sha": disk_sha}
    ev = _stale_events()
    assert len(ev) == 1                                             # 이벤트는 처음 한 번만
    assert (ev[0]["boot_version"], ev[0]["disk_version"]) == ("0.4.0", "0.4.0")
    assert (ev[0]["boot_src_sha"], ev[0]["disk_src_sha"]) == (boot_sha, disk_sha)
    assert ev[0]["path"] == "server" and ev[0]["pid"] == os.getpid()


def test_version_bump_names_both_versions(pkg, every_call):
    sc = staleness.StaleCheck(pkg, boot_version="0.4.0")
    (pkg / "__init__.py").write_text('__version__ = "0.4.1"\n', encoding="utf-8")
    msg = sc.check(1)
    assert "디스크에서 0.4.1(src " in msg and "이 세션은 0.4.0(src " in msg


def test_boot_version_comes_from_memory_not_disk(pkg, every_call):
    """기동 판은 메모리에 올라온 `__version__` 이다 — 디스크 텍스트만 바뀐 경우도 잡는다."""
    sc = staleness.StaleCheck(pkg, boot_version="0.3.2")
    assert "디스크에서 0.4.0(src " in sc.check(0) and "이 세션은 0.3.2(src " in sc.check(1)


def test_recheck_is_throttled(pkg, monkeypatch):
    monkeypatch.setenv(staleness.INTERVAL_ENV, "60")
    sc = staleness.StaleCheck(pkg, boot_version="0.4.0")
    assert sc.check(100) is None
    original = (pkg / "server.py").read_bytes()
    (pkg / "server.py").write_text("X = 3\n", encoding="utf-8")
    assert sc.check(130) is None                                    # 60초 안 — 디스크를 안 본다
    msg = sc.check(161)
    assert msg and "재시작" in msg
    (pkg / "server.py").write_bytes(original)                       # 원래대로 되돌렸다
    assert sc.check(200) == msg                                     # 간격 안에서는 마지막 판정 유지
    assert sc.check(222) is None                                    # 재확인 → 기동 판과 같다


@pytest.mark.parametrize("raw,want", [("", 60.0), ("5", 5.0), ("0", 0.0), ("x", 60.0), ("-1", 60.0)])
def test_interval_env(monkeypatch, raw, want):
    monkeypatch.setenv(staleness.INTERVAL_ENV, raw)
    assert staleness.interval_s() == want


def test_missing_or_unreadable_dir_is_unknown_not_stale(pkg, tmp_path, every_call):
    assert staleness.fingerprint(tmp_path / "없는디렉토리") is None
    assert staleness.StaleCheck(tmp_path / "없는디렉토리").check(0) is None
    sc = staleness.StaleCheck(pkg, boot_version="0.4.0")
    if os.geteuid() != 0:                                           # root 는 권한을 무시한다
        pkg.chmod(0)
        try:
            assert sc.check(1) is None
        finally:
            pkg.chmod(0o755)
    shutil.rmtree(pkg)                                              # 설치 도중 디렉토리가 비는 순간
    assert sc.check(2) is None
    assert _stale_events() == []


def test_copy_of_the_real_package(tmp_path, every_call):
    """실제 패키지의 `.py` 를 복사해도 같은 지문 — 복사본을 고치면 알림이 나온다."""
    copy = tmp_path / "copy"
    copy.mkdir()
    for p in staleness.PKG_DIR.glob("*.py"):
        shutil.copy2(p, copy / p.name)
    sc = staleness.StaleCheck(copy, boot_version=__version__)
    assert sc.boot == staleness.fingerprint(staleness.PKG_DIR)
    assert sc.check(0) is None
    with open(copy / "placement.py", "a", encoding="utf-8") as fh:
        fh.write("\n# 제자리 갱신 흉내\n")
    assert sc.check(1).startswith(f"slurm-mcp 가 디스크에서 {__version__}(src ")


def test_this_process_is_not_stale():
    """테스트 도중 패키지를 고치지 않았다면 기본 인스턴스는 조용해야 한다."""
    assert staleness.check() is None and staleness.notice() is None


def test_module_helpers_never_raise(monkeypatch):
    class Broken:
        def check(self, now=None):
            raise RuntimeError("boom")

        notice = check
    monkeypatch.setattr(staleness, "_DEFAULT", Broken())
    assert staleness.check() is None and staleness.notice() is None
    monkeypatch.setattr(staleness, "_DEFAULT", None)
    assert staleness.check() is None and staleness.notice() is None


# ── 서버 연동: 모든 도구 응답에 실린다 ─────────────────────────────────────────

@pytest.fixture
def srv(monkeypatch, pkg, tmp_path):
    pytest.importorskip("fastmcp")
    from slurm_mcp import server
    stale = staleness.StaleCheck(pkg, boot_version="0.3.2")         # 디스크는 0.4.0 → 불일치
    monkeypatch.setattr(staleness, "_DEFAULT", stale)
    monkeypatch.setattr(server, "HOME", str(tmp_path / "home"))
    monkeypatch.setattr(server, "run", lambda *a, **kw: CmdResult(0, "", ""))
    nodes = [{"node": "n-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1, "free": 1,
              "state": "idle", "confidence": "both", "ssh_occupied": False}]
    monkeypatch.setattr(server.availability, "collect", lambda: {
        "nodes": [dict(n) for n in nodes], "warnings": [],
        "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1}}})
    return server


def _all_tools(server):
    return {
        "get_queue": server.get_queue(),
        "gpu_availability": server.gpu_availability(),
        "get_job_status": server.get_job_status("1"),
        "get_job_log": server.get_job_log("1"),
        "submit_job": server.submit_job(command="hostname", gpu="a6000", dry_run=True),
        "cancel_job": server.cancel_job("1"),
    }


def test_every_tool_response_carries_the_stale_notice_every_time(srv):
    for rnd in range(2):                                            # 두 바퀴 — 한 번 보고 끝나지 않는다
        for name, r in _all_tools(srv).items():
            assert isinstance(r, dict), name
            notes = r.get("notices") or []
            assert notes and notes[0]["event"] == "stale_server", (rnd, name, r)
            assert "0.3.2" in notes[0]["message"] and "재시작" in notes[0]["message"]
    assert len(_stale_events()) == 1


def test_idle_notices_stay_one_shot_next_to_the_stale_notice(srv):
    path = decisions.log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": "2026-09-28T01:00:00+00:00", "event": "idle_warn",
                             "job_id": "4242", "job_name": "t", "idle_minutes": 45,
                             "action": "warn"}) + "\n")
    first = srv.get_queue()["notices"]
    assert [n["event"] for n in first] == ["stale_server", "idle_warn"]
    second = srv.gpu_availability()["notices"]
    assert [n["event"] for n in second] == ["stale_server"]


def test_quiet_when_not_stale(srv, monkeypatch, pkg):
    monkeypatch.setattr(staleness, "_DEFAULT", staleness.StaleCheck(pkg, boot_version="0.4.0"))
    for name, r in _all_tools(srv).items():
        assert "notices" not in r, name
