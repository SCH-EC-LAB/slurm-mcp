"""공유 사본(사이트 수집용)에 새로 나가는 필드 — 경로 문자열은 절대 나가지 않는다.

0.4.0 에서 늘어난 관측 필드 중 **값에 사용자 경로가 섞일 수 없는 것만** 공유본에 싣는다:
inflight_adjust 의 n_entries·demand·adjustments·squeue_ok, placement·all_full 의 inflight_demand,
stale_server 의 판·소스 해시, placement 의 interp_summary(개수·노드 이름만). 경로가 들어 있는
interp_check 원본과 stale_server 의 pkg_dir 은 개인 로그에만 남는다.

검사는 눈에 띄는 가짜 경로 조각(`zz-secret`)과 tmp 경로 자체로 한다 — 개인 로그에는 **있고**
(검사가 헛돌지 않는다는 증거) 공유본에는 **없어야** 한다. 판정 로그·공유 디렉토리·장부·probe 는
conftest 가 테스트마다 tmp 로 격리하고 네트워크를 막는다.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse

import pytest

from slurm_mcp import decisions, idle_watch, interp, staleness
from slurm_mcp.slurmcmd import CmdResult

SECRET = "zz-secret"


def _shared_rows():
    d = decisions.shared_dir()
    rows = []
    for p in sorted(d.glob("*.jsonl")) if d and d.exists() else []:
        rows += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
    return rows


def _private_rows():
    p = decisions.log_path()
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


# ── 화이트리스트(패키지 없이도 도는 단위) ─────────────────────────────────────

def test_new_fields_are_whitelisted_and_path_fields_are_not():
    for f in decisions.INFLIGHT_SHARED_FIELDS + decisions.STALE_SHARED_FIELDS + ("interp_summary",):
        assert f in decisions.SHARED_FIELDS, f
    for f in ("interp_check", "pkg_dir", "script_path", "hit", "message", "error", "reason"):
        assert f not in decisions.SHARED_FIELDS, f
    assert idle_watch.SHARED_FIELDS == decisions.SHARED_FIELDS      # 감시자 사본도 같이 늘었다


def test_shared_record_keeps_numbers_and_names_but_drops_paths():
    secret_py = f"/home/{SECRET}-user/{SECRET}-venv/bin/python"
    summary = {"candidates": [secret_py], "nodes": ["gpu-local-02"], "node_local": ["/usr/bin/python3.10"],
               "shared_missing": [], "shared_not_executable": [],
               "missing": {"gpu-local-02": [secret_py]}, "not_executable": {},
               "unknown": {"gpu-local-01": "timeout"}, "skipped": None}
    decisions.log_event("placement", user="tester", call_id="c1", path="brain", job_name="j",
                        dry_run=True, inflight_demand={"a6000": 1}, interp_check=summary,
                        interp_summary=interp.share_summary(summary))
    decisions.log_event("inflight_adjust", user="tester", call_id="c1", path="brain", job_name="j",
                        dry_run=True, n_entries=2, demand={"a6000": 1}, squeue_ok=False,
                        adjustments=[{"node": "gpu-local-01", "gpu_type": "a6000",
                                      "before": 1, "after": 0}])
    decisions.log_event("stale_server", user="tester", path="server", pid=4242,
                        pkg_dir=f"/opt/{SECRET}/venv/lib/python3.10/site-packages/slurm_mcp",
                        boot_version="0.4.0", boot_src_sha="97104d473630d504",
                        disk_version="0.4.1", disk_src_sha="3791630c6000121c")
    place, adj, stale = _shared_rows()
    assert place["inflight_demand"] == {"a6000": 1} and "interp_check" not in place
    assert place["interp_summary"] == {
        "n_candidates": 1, "n_node_local": 1, "n_shared_missing": 0, "n_shared_not_executable": 0,
        "missing_nodes": ["gpu-local-02"], "not_executable_nodes": [],
        "unknown_nodes": ["gpu-local-01"], "skipped": None}
    assert (adj["n_entries"], adj["demand"], adj["squeue_ok"]) == (2, {"a6000": 1}, False)
    assert adj["adjustments"] == [{"node": "gpu-local-01", "gpu_type": "a6000", "before": 1, "after": 0}]
    assert (stale["boot_version"], stale["disk_version"]) == ("0.4.0", "0.4.1")
    assert (stale["boot_src_sha"], stale["disk_src_sha"]) == ("97104d473630d504", "3791630c6000121c")
    assert "pkg_dir" not in stale and "pid" not in stale
    blob = json.dumps(_shared_rows(), ensure_ascii=False)
    assert SECRET not in blob and "/usr/bin/python" not in blob
    assert SECRET in json.dumps(_private_rows(), ensure_ascii=False)   # 개인 로그에는 그대로 있다


def test_share_summary_never_carries_a_path():
    assert interp.share_summary(None) is None
    weird = {"candidates": ["/a/bin/python"], "missing": {"/evil/path": ["/x"], "n1": ["/y"]},
             "unknown": {"control": "unreadable"}, "not_executable": ["/z"], "skipped": "/boom"}
    got = interp.share_summary(weird)
    assert got["missing_nodes"] == ["n1"] and got["unknown_nodes"] == ["control"]
    assert got["not_executable_nodes"] == [] and got["skipped"] is None
    assert "/" not in json.dumps(got)
    assert interp.share_summary({"skipped": "error"})["n_candidates"] == 0   # 서버의 대체 요약도 된다


# ── 서버를 거친 실제 제출 경로(두뇌·이스케이프·장부 보정·버전 불일치) ─────────────────

class _Resp:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode()

    def read(self, n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def site(tmp_path, monkeypatch, policy):
    """공유 접두사가 가짜 비밀 경로인 사이트 + 두 노드 + 가짜 probe·sinfo·squeue·sbatch."""
    pytest.importorskip("fastmcp")
    from slurm_mcp import config, server
    home = tmp_path / f"{SECRET}-home"
    b = home / f"{SECRET}-user" / f"{SECRET}-venv" / "bin"
    b.mkdir(parents=True)
    os.symlink("/usr/bin/python3.10", str(b / "python3"))
    os.symlink("python3", str(b / "python"))
    monkeypatch.setenv(interp.PREFIXES_ENV, f"{home}/")
    monkeypatch.setattr(config, "_CACHED", policy)
    monkeypatch.setattr(server, "HOME", str(home / f"{SECRET}-user"))
    nodes = [{"node": "gpu-local-01", "gpu_type": "a6000", "total": 1, "slurm_free": 1, "free": 1,
              "state": "idle", "confidence": "both", "ssh_occupied": False},
             {"node": "gpu-local-02", "gpu_type": "pro6000", "total": 1, "slurm_free": 1, "free": 1,
              "state": "idle", "confidence": "both", "ssh_occupied": False}]
    monkeypatch.setattr(server.availability, "collect", lambda: {
        "nodes": [dict(n) for n in nodes], "warnings": [], "collected_at": time.time(),
        "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1},
                      "pro6000": {"partition": "pro6000", "free": 1, "total": 1}}})

    def fake_urlopen(req, timeout=None):                      # gpu-local-02 에만 python3.10 이 없다
        u = urllib.parse.urlparse(req.full_url)
        have = u.hostname == "gpu-local-01"
        checks = [{"path": p, "normalized": p, "exists": have, "executable": have, "real": p if have else None,
                   "reason": "ok" if have else "not_found"}
                  for p in urllib.parse.parse_qs(u.query).get("path", [])]
        return _Resp({"ok": True, "host_view": True, "node": u.hostname, "checks": checks,
                      "interpreters": [{"path": "/usr/bin/python3", "real": "/usr/bin/python3.12",
                                        "executable": True}]})
    monkeypatch.setattr(interp, "urlopen", fake_urlopen)

    def fake_run(binary, args, **kw):
        if binary == "sinfo":                                  # 이스케이프 경로의 파티션 → 노드
            return CmdResult(0, "gpu-local-02\n", "")
        if binary == "squeue":                                 # 장부의 직전 제출은 아직 PENDING
            return CmdResult(0, "4001|PENDING|\n", "")
        raise AssertionError(binary)
    monkeypatch.setattr(server, "run", fake_run)
    issued = []

    def ok(payload, rr):
        issued.append(str(4001 + len(issued)))
        payload.update(job_id=issued[-1], submitted=True)
        return payload
    monkeypatch.setattr(server, "_run_sbatch", ok)
    return {"server": server, "venv": str(b / "python"), "tmp": str(tmp_path)}


def test_no_path_ever_reaches_the_shared_copy(site, tmp_path, monkeypatch):
    srv, venv = site["server"], site["venv"]
    # 1) 두뇌 경로 — 첫 잡(보정 없음) → 곧바로 venv 잡(장부 보정 + 인터프리터 경고)
    assert srv.submit_job(command="python a.py", gpu="any", gpus=1, job_name="share-1")["submitted"]
    r2 = srv.submit_job(command=f"{venv} train.py", gpu="any", gpus=1, job_name="share-2")
    assert r2["submitted"] and r2["placement"]["node_hint"] == "gpu-local-02"
    assert any("gpu-local-02 에 없습니다" in w for w in r2["warnings"])
    # 2) 이스케이프 경로 dry_run — sinfo 로 노드를 얻어 같은 확인
    r3 = srv.submit_job(command=f"{venv} t.py", partition="pro6000", gpus=1, dry_run=True,
                        job_name="share-3")
    assert r3["interp_check"]["missing"] == {"gpu-local-02": [venv]}
    # 3) 버전 불일치 — 설치 경로에도 비밀 조각이 들어간 가짜 패키지를 제자리 갱신
    pkg = tmp_path / f"{SECRET}-site-packages" / "slurm_mcp"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.4.0"\n', encoding="utf-8")
    monkeypatch.setattr(staleness, "_DEFAULT", staleness.StaleCheck(pkg, boot_version="0.4.0"))
    (pkg / "__init__.py").write_text('__version__ = "0.4.1"\n', encoding="utf-8")
    assert srv.get_queue()["notices"][0]["event"] == "stale_server"

    shared = _shared_rows()
    by_event = {}
    for row in shared:
        by_event.setdefault(row["event"], []).append(row)
    # 늘어난 필드가 실제로 나갔다
    (adj,) = by_event["inflight_adjust"]
    assert adj["n_entries"] == 1 and adj["demand"] == {"a6000": 1} and adj["squeue_ok"] is True
    assert adj["adjustments"] == [{"node": "gpu-local-01", "gpu_type": "a6000", "before": 1, "after": 0}]
    places = {r["job_name"]: r for r in by_event["placement"]}
    assert places["share-1"]["inflight_demand"] is None
    assert places["share-2"]["inflight_demand"] == {"a6000": 1}
    for name in ("share-2", "share-3"):
        s = places[name]["interp_summary"]
        assert (s["n_candidates"], s["n_node_local"], s["missing_nodes"]) == (1, 1, ["gpu-local-02"])
        assert "interp_check" not in places[name]
    (stale,) = by_event["stale_server"]
    assert (stale["boot_version"], stale["disk_version"]) == ("0.4.0", "0.4.1")
    assert "pkg_dir" not in stale
    # 🔴 경로는 어떤 줄에도 없다 — 개인 로그에는 있으니 검사가 헛돌지 않는다
    blob = json.dumps(shared, ensure_ascii=False)
    for leaked in (SECRET, site["tmp"], "/usr/bin/python3.10", venv):
        assert leaked not in blob, leaked
    private = json.dumps(_private_rows(), ensure_ascii=False)
    assert venv in private and SECRET in private
