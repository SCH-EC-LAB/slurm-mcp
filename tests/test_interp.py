"""인터프리터 부재 확인 — venv 의 python 이 노드에 없는 시스템 파이썬을 가리키는 사고를 미리 잡는다.

실사고(2026-09-23): venv `bin/python` → `/usr/bin/python3.10` 심링크였고 gpu-local-02 에는
`/usr/bin/python3.12` 만 있었다. 잡은 첫 줄에서 죽었는데 `set -e` 가 없어 「완료」를 찍고 0초
COMPLETED 로 남았다.

공유 경로(`/home`·`/data`)는 tmp 디렉토리로 흉내 낸다(`SLURM_MCP_SHARED_PREFIXES`). 노드 probe 는
가짜 urlopen 이다 — conftest 가 기본으로 네트워크를 막아 두고, 여기서 계약 JSON 을 돌려주는 가짜를
다시 끼운다. **실제 노드·네트워크에는 절대 닿지 않는다.**
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse

import pytest

from slurm_mcp import interp

HOME = "/home/u"


# ── 후보 추출(순수) ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("script,want", [
    ("#!/home/u/venv/bin/python -u\nprint(1)\n", ["/home/u/venv/bin/python"]),
    ("#!/usr/bin/python3.10\nprint(1)\n", ["/usr/bin/python3.10"]),
    ("#!/usr/bin/env python3\nprint(1)\n", []),                       # env 형식은 노드 PATH 가 정한다
    ("#!python3\nprint(1)\n", []),                                    # 맨 이름
    ("#!/bin/bash\nhostname\n", []),                                  # 셸은 묻지 않는다
    ("#!/bin/bash\nPY=~/venv/bin/python\n$PY train.py\n", ["/home/u/venv/bin/python"]),
    ('#!/bin/bash\n"$HOME/x/bin/python3" -u a.py\n', ["/home/u/x/bin/python3"]),
    ("#!/bin/bash\n'${HOME}/y/bin/python3.12' a.py\n", ["/home/u/y/bin/python3.12"]),
    ("#!/bin/bash\nsource ~/venv/bin/activate\npython t.py\n", ["/home/u/venv/bin/python"]),
    ("#!/bin/bash\n. /data/env/bin/activate && python t.py\n", ["/data/env/bin/python"]),
    ("#!/bin/bash\n/usr/bin/env python3 t.py\n", []),
    ("#!/bin/bash\n$OTHER/bin/python t.py\n${VENV}/bin/python t.py\n", []),   # 값을 모르는 변수
    ("#!/bin/bash\n#SBATCH --comment=/home/u/v/bin/python\n# /home/u/w/bin/python\n", []),
    ("#!/bin/bash\naccelerate launch --python=/home/u/v/bin/python3 t.py\n", ["/home/u/v/bin/python3"]),
    ("#!/bin/bash\nsrun /home/u/v/bin/python3.10-config; (/home/u/v/bin/python3.1 x)\n",
     ["/home/u/v/bin/python3.1"]),
], ids=["shebang-abs", "shebang-sys", "shebang-env", "shebang-bare", "shebang-shell", "assign",
        "quoted-home", "brace-home", "source", "dot-source", "env-cmd", "other-var", "comments",
        "opt-assign", "suffix-exact"])
def test_extract_candidates(script, want):
    assert interp.extract_candidates(script, HOME) == want


def test_extract_dedupes_keeps_order_and_caps():
    lines = [f"/home/u/v{i}/bin/python x" for i in range(12)]
    script = "#!/bin/bash\n/home/u/v3/bin/python a\n" + "\n".join(lines) + "\n"
    got = interp.extract_candidates(script, HOME)
    assert got[0] == "/home/u/v3/bin/python" and len(got) == interp.MAX_CANDIDATES
    assert len(set(got)) == len(got)


def test_extract_without_home_ignores_tilde():
    assert interp.extract_candidates("#!/bin/bash\n~/v/bin/python t\n", "") == []


# ── control 쪽 해석(tmp 디렉토리가 공유 경로 역할) ───────────────────────────────

@pytest.fixture
def fs(tmp_path):
    """<tmp>/home, <tmp>/data 를 공유 접두사로 쓰는 작은 파일시스템."""
    home, data = tmp_path / "home", tmp_path / "data"
    (home / "u" / "venv" / "bin").mkdir(parents=True)
    (data / "py" / "bin").mkdir(parents=True)
    real = data / "py" / "bin" / "python3.12"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    return {"home": home, "data": data, "real": real,
            "prefixes": (str(home) + "/", str(data) + "/")}


def _ln(target, link):
    os.symlink(str(target), str(link))


def test_venv_python_leaving_the_shared_tree_is_node_local(fs):
    """🔴 실사고의 모양 — venv/bin/python → python3 → /usr/bin/python3.10(노드 로컬)."""
    b = fs["home"] / "u" / "venv" / "bin"
    _ln("/usr/bin/python3.10", b / "python3")
    _ln("python3", b / "python")                                      # 상대 링크(링크 디렉토리 기준)
    r = interp.resolve_on_control(str(b / "python"), fs["prefixes"])
    assert r["status"] == "node_local" and r["node_path"] == "/usr/bin/python3.10"
    assert r["hops"] == [str(b / "python"), str(b / "python3"), "/usr/bin/python3.10"]


def test_shared_link_chain_ending_in_a_real_executable_is_ok(fs):
    b = fs["home"] / "u" / "venv" / "bin"
    _ln(fs["real"], b / "python")                                     # /home → /data 로 건너간다
    r = interp.resolve_on_control(str(b / "python"), fs["prefixes"])
    assert r["status"] == "shared_ok" and r["real"] == str(fs["real"])


def test_shared_missing_is_missing_everywhere(fs):
    p = fs["home"] / "u" / "없는venv" / "bin" / "python"
    r = interp.resolve_on_control(str(p), fs["prefixes"])
    assert r["status"] == "missing" and r["where"] == str(fs["home"] / "u" / "없는venv")
    b = fs["home"] / "u" / "venv" / "bin"
    _ln(fs["data"] / "gone" / "python3", b / "python")                # 끊긴 링크
    r = interp.resolve_on_control(str(b / "python"), fs["prefixes"])
    assert r["status"] == "missing" and r["where"] == str(fs["data"] / "gone")


def test_not_executable_loop_and_parent_dir_links(fs):
    b = fs["home"] / "u" / "venv" / "bin"
    (b / "python").write_text("x")                                    # 실행 권한 없음
    assert interp.resolve_on_control(str(b / "python"), fs["prefixes"])["status"] == "not_executable"
    _ln(b / "b", b / "a")
    _ln(b / "a", b / "b")
    assert interp.resolve_on_control(str(b / "a"), fs["prefixes"])["status"] == "loop"
    # 부모 디렉토리가 링크 — /home/u/env → /data/py (그 아래 bin/python3.12)
    _ln(fs["data"] / "py", fs["home"] / "u" / "env")
    r = interp.resolve_on_control(str(fs["home"] / "u" / "env" / "bin" / "python3.12"), fs["prefixes"])
    assert r["status"] == "shared_ok" and r["real"] == str(fs["real"])
    # 부모 디렉토리 링크가 공유 밖을 가리키면 거기서 멈춘다
    _ln("/opt/venvs/u", fs["home"] / "u" / "optenv")
    r = interp.resolve_on_control(str(fs["home"] / "u" / "optenv" / "bin" / "python"), fs["prefixes"])
    assert r["status"] == "node_local" and r["node_path"] == "/opt/venvs/u/bin/python"


def test_dotdot_escaping_the_prefix_is_node_local(fs):
    b = fs["home"] / "u" / "venv" / "bin"
    depth = len(b.relative_to(fs["home"]).parts) + 1                  # 접두사 위까지 올라가는 단계 수
    _ln("../" * depth + "usr/bin/python3", b / "python")
    r = interp.resolve_on_control(str(b / "python"), fs["prefixes"])
    assert r["status"] == "node_local"
    assert r["node_path"] == str(fs["home"].parent / "usr" / "bin" / "python3")


def test_path_outside_prefixes_never_touches_the_fs(fs, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("공유 밖 경로를 control 에서 lstat 하면 안 된다")
    monkeypatch.setattr(interp.os, "lstat", boom)
    r = interp.resolve_on_control("/usr/bin/python3.10", fs["prefixes"])
    assert r == {"path": "/usr/bin/python3.10", "status": "node_local",
                 "node_path": "/usr/bin/python3.10", "hops": ["/usr/bin/python3.10"]}


def test_prefix_directory_itself_is_not_followed(tmp_path):
    """접두사 자체가 control 에서 링크여도(예: /home → /export/home) 따라가지 않는다 —
    따라가면 control 에만 있는 경로가 되어 노드에 「없다」는 거짓 경고가 난다."""
    real_home = tmp_path / "export" / "home"
    (real_home / "u" / "bin").mkdir(parents=True)
    exe = real_home / "u" / "bin" / "python"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    _ln(real_home, tmp_path / "home")
    r = interp.resolve_on_control(str(tmp_path / "home" / "u" / "bin" / "python"),
                                  (str(tmp_path / "home") + "/",))
    assert r["status"] == "shared_ok"
    assert r["real"] == str(tmp_path / "home" / "u" / "bin" / "python")   # /export 로 새지 않았다


@pytest.mark.skipif(os.geteuid() == 0, reason="root 는 권한을 무시한다")
def test_unreadable_is_unknown(fs):
    locked = fs["home"] / "other"
    (locked / "venv" / "bin").mkdir(parents=True)
    locked.chmod(0)
    try:
        r = interp.resolve_on_control(str(locked / "venv" / "bin" / "python"), fs["prefixes"])
        assert r["status"] == "unreadable"
    finally:
        locked.chmod(0o755)


def test_prefixes_env(monkeypatch):
    monkeypatch.delenv(interp.PREFIXES_ENV, raising=False)
    assert interp.prefixes_from_env() == ("/home/", "/data/")
    monkeypatch.setenv(interp.PREFIXES_ENV, "/home, /data/,relative,/scratch")
    assert interp.prefixes_from_env() == ("/home/", "/data/", "/scratch/")


# ── 노드 probe(가짜 urlopen — 계약 JSON) ─────────────────────────────────────

class _Resp:
    def __init__(self, raw: bytes):
        self._raw = raw

    def read(self, n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


PY312 = [{"path": "/usr/bin/python3", "real": "/usr/bin/python3.12", "executable": True},
         {"path": "/usr/bin/python3.12", "real": "/usr/bin/python3.12", "executable": True}]
PY310 = [{"path": "/usr/bin/python3", "real": "/usr/bin/python3.10", "executable": True},
         {"path": "/usr/bin/python3.10", "real": "/usr/bin/python3.10", "executable": True}]


@pytest.fixture
def probe(monkeypatch):
    """호스트 이름별 가짜 probe. nodes[host] = {have: {경로: 실경로}, interpreters, host_view, outside}.
    fail[host] = timeout|url_timeout|refused|401|garbage|not_ok 면 그 방식으로 실패한다."""
    st = {"nodes": {}, "fail": {}, "calls": []}

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        st["calls"].append({"url": url, "headers": dict(req.header_items()), "timeout": timeout})
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname
        mode = st["fail"].get(host)
        if mode == "timeout":
            raise TimeoutError("timed out")
        if mode == "url_timeout":
            raise urllib.error.URLError(TimeoutError("timed out"))
        if mode == "refused":
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        if mode == "401":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        if mode == "garbage":
            return _Resp(b"<html>not json")
        if mode == "not_ok":
            return _Resp(json.dumps({"ok": False, "error": "boom"}).encode())
        assert parsed.path == "/interpreters", parsed.path
        node = st["nodes"][host]
        checks = []
        for p in urllib.parse.parse_qs(parsed.query).get("path", []):
            if p in node.get("outside", ()):
                checks.append({"path": p, "normalized": p, "exists": None, "executable": None,
                               "real": None, "reason": "outside_allowed"})
            elif p in node.get("have", {}):
                checks.append({"path": p, "normalized": p, "exists": True, "executable": True,
                               "real": node["have"][p], "reason": "ok"})
            else:
                checks.append({"path": p, "normalized": p, "exists": False, "executable": False,
                               "real": None, "reason": "not_found"})
        return _Resp(json.dumps({"ok": True, "host_view": node.get("host_view", True), "node": host,
                                 "interpreters": node.get("interpreters", []),
                                 "checks": checks}).encode())
    monkeypatch.setattr(interp, "urlopen", fake_urlopen)
    return st


@pytest.fixture
def venv310(fs, monkeypatch):
    """실사고 모양의 venv(<home>/u/venv/bin/python → python3 → /usr/bin/python3.10) + 공유 접두사 env."""
    b = fs["home"] / "u" / "venv" / "bin"
    _ln("/usr/bin/python3.10", b / "python3")
    _ln("python3", b / "python")
    monkeypatch.setenv(interp.PREFIXES_ENV, ",".join(fs["prefixes"]))
    return str(b / "python")


def _two_nodes(probe):
    probe["nodes"]["gpu-local-01"] = {"have": {"/usr/bin/python3.10": "/usr/bin/python3.10"},
                                      "interpreters": PY310}
    probe["nodes"]["gpu-local-02"] = {"have": {}, "interpreters": PY312}


def test_missing_on_one_node_ok_on_the_other(probe, venv310, fs):
    _two_nodes(probe)
    rep = interp.check_script(f"#!/bin/bash\n{venv310} train.py\n", str(fs["home"] / "u"),
                              ["gpu-local-01", "gpu-local-02"])
    s = rep["summary"]
    assert s["candidates"] == [venv310] and s["node_local"] == ["/usr/bin/python3.10"]
    assert s["missing"] == {"gpu-local-02": [venv310]} and s["unknown"] == {}
    assert s["shared_missing"] == [] and s["nodes"] == ["gpu-local-01", "gpu-local-02"]
    (w,) = rep["warnings"]
    assert "gpu-local-02 에 없습니다" in w and "gpu-local-02 에는 python3.12 만 있습니다" in w
    assert f"{venv310} → " in w and "/usr/bin/python3.10" in w     # 어떤 링크를 따라갔는지 보인다
    assert "COMPLETED" in w
    urls = sorted(c["url"] for c in probe["calls"])
    assert urls == [f"http://{n}:7779/interpreters?path=%2Fusr%2Fbin%2Fpython3.10"
                    for n in ("gpu-local-01", "gpu-local-02")]


def test_host_view_false_is_unknown_never_missing(probe, venv310, fs):
    probe["nodes"]["gpu-local-02"] = {"have": {}, "host_view": False, "interpreters": PY312}
    rep = interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-02"])
    assert rep["warnings"] == [] and rep["summary"]["missing"] == {}
    assert rep["summary"]["unknown"] == {"gpu-local-02": "no_host_view"}


@pytest.mark.parametrize("mode,reason", [("timeout", "timeout"), ("url_timeout", "timeout"),
                                         ("refused", "unreachable"), ("401", "http_401"),
                                         ("garbage", "bad_response"), ("not_ok", "probe_error")])
def test_unreachable_probe_is_unknown(probe, venv310, fs, mode, reason):
    probe["fail"]["gpu-local-02"] = mode
    rep = interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-02"])
    assert rep["warnings"] == [] and rep["summary"]["unknown"] == {"gpu-local-02": reason}


def test_outside_allowed_is_unknown(probe, venv310, fs):
    probe["nodes"]["gpu-local-02"] = {"have": {}, "outside": {"/usr/bin/python3.10"}}
    rep = interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-02"])
    assert rep["warnings"] == [] and rep["summary"]["unknown"] == {"gpu-local-02": "outside_allowed"}


def test_shared_missing_needs_no_probe(probe, fs, monkeypatch):
    monkeypatch.setenv(interp.PREFIXES_ENV, ",".join(fs["prefixes"]))
    gone = str(fs["home"] / "u" / "old-venv" / "bin" / "python")
    rep = interp.check_script(f"{gone} t.py", str(fs["home"] / "u"), ["gpu-local-02"])
    assert rep["summary"]["shared_missing"] == [gone] and probe["calls"] == []
    (w,) = rep["warnings"]
    assert "old-venv" in w and "어느 노드에 배치돼도" in w


def test_probe_urls_token_and_timeout_come_from_env(probe, venv310, fs, monkeypatch):
    monkeypatch.setenv(interp.AGENTS_ENV, "gpu-local-02=http://10.9.9.2:9999/, bad, =x")
    monkeypatch.setenv(interp.TOKEN_ENV, "s3cret")
    monkeypatch.setenv(interp.TIMEOUT_ENV, "0.7")
    probe["nodes"]["10.9.9.2"] = {"have": {"/usr/bin/python3.10": "/usr/bin/python3.10"}}
    probe["nodes"]["gpu-local-01"] = {"have": {"/usr/bin/python3.10": "/usr/bin/python3.10"}}
    interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-01", "gpu-local-02"])
    by_host = {urllib.parse.urlparse(c["url"]).netloc: c for c in probe["calls"]}
    assert set(by_host) == {"10.9.9.2:9999", "gpu-local-01:7779"}
    for c in by_host.values():
        assert c["headers"].get("Authorization") == "Bearer s3cret" and c["timeout"] == 0.7


def test_results_are_cached_and_down_probes_are_not_retried(probe, venv310, fs):
    _two_nodes(probe)
    home = str(fs["home"] / "u")
    interp.check_script(f"{venv310} t.py", home, ["gpu-local-01", "gpu-local-02"], now=1000.0)
    interp.check_script(f"{venv310} t.py", home, ["gpu-local-01", "gpu-local-02"], now=1100.0)
    assert len(probe["calls"]) == 2                                    # 300초 안 — 다시 안 묻는다
    interp.check_script(f"{venv310} t.py", home, ["gpu-local-02"], now=1301.0)
    assert len(probe["calls"]) == 3                                    # 캐시 만료 → 다시 묻는다
    probe["fail"]["gpu-local-01"] = "timeout"
    interp.clear_cache()
    interp.check_script(f"{venv310} t.py", home, ["gpu-local-01"], now=2000.0)
    rep = interp.check_script(f"{venv310} t.py", home, ["gpu-local-01"], now=2030.0)
    assert len(probe["calls"]) == 4                                    # 실패한 probe 는 60초간 안 묻는다
    assert rep["summary"]["unknown"] == {"gpu-local-01": "timeout"}


def test_total_wait_is_bounded_even_if_a_probe_hangs(monkeypatch, venv310, fs):
    """probe 하나가 멈춰도(예: DNS) 제출은 타임아웃 + 1초 남짓 안에 돌아온다."""
    release = threading.Event()

    def hang(req, timeout=None):
        release.wait(10)
        raise OSError("풀려남")
    monkeypatch.setattr(interp, "urlopen", hang)
    monkeypatch.setenv(interp.TIMEOUT_ENV, "0.2")
    t = time.monotonic()
    try:
        rep = interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-02"])
    finally:
        release.set()
    assert time.monotonic() - t < 3.0
    assert rep["summary"]["unknown"] == {"gpu-local-02": "timeout"} and rep["warnings"] == []
    # 풀려난 스레드가 뒤늦게 실패 캐시를 쓴다 — 다음 테스트로 새지 않게 끝날 때까지 기다렸다 비운다.
    deadline = time.monotonic() + 5
    while "http://gpu-local-02:7779" not in interp._DOWN and time.monotonic() < deadline:
        time.sleep(0.01)
    interp.clear_cache()


def test_disabled_makes_no_calls(probe, venv310, fs, monkeypatch):
    monkeypatch.setenv(interp.SWITCH_ENV, "0")
    _two_nodes(probe)
    assert interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), ["gpu-local-02"]) == \
        {"warnings": [], "summary": None}
    assert probe["calls"] == []


def test_no_target_nodes_skips_the_probe_with_a_reason(probe, venv310, fs):
    rep = interp.check_script(f"{venv310} t.py", str(fs["home"] / "u"), [], skip_reason="why")
    assert rep["summary"]["skipped"] == "why" and probe["calls"] == [] and rep["warnings"] == []


def test_interpreter_names_sorted_by_version():
    assert interp.interpreter_names(
        [{"real": "/usr/bin/python3.12", "executable": True},
         {"path": "/usr/bin/python3.9", "real": None, "executable": True},
         {"real": "/usr/bin/python3.11", "executable": False}]) == ["python3.9", "python3.12"]


# ── 서버 연동(두뇌·이스케이프, dry_run·실제 제출) ─────────────────────────────────

@pytest.fixture
def srv(monkeypatch, policy, fs):
    pytest.importorskip("fastmcp")
    from slurm_mcp import config, server
    monkeypatch.setattr(config, "_CACHED", policy)
    monkeypatch.setattr(server, "HOME", str(fs["home"] / "u"))
    nodes = [
        {"node": "gpu-local-01", "gpu_type": "a6000", "total": 1, "slurm_free": 1, "free": 1,
         "state": "idle", "confidence": "both", "ssh_occupied": False},
        {"node": "gpu-local-02", "gpu_type": "pro6000", "total": 1, "slurm_free": 1, "free": 1,
         "state": "idle", "confidence": "both", "ssh_occupied": False},
    ]
    monkeypatch.setattr(server.availability, "collect", lambda: {
        "nodes": [dict(n) for n in nodes], "warnings": [], "collected_at": time.time(),
        "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1},
                      "pro6000": {"partition": "pro6000", "free": 1, "total": 1}}})
    return server


@pytest.fixture
def fake_sbatch(srv, monkeypatch):
    def ok(payload, rr):
        payload.update(job_id="5151", submitted=True)
        return payload
    monkeypatch.setattr(srv, "_run_sbatch", ok)


def _placement_events():
    from slurm_mcp import decisions
    p = decisions.log_path()
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
    return [r for r in rows if r["event"] == "placement"]


def test_brain_dry_run_warns_in_warnings_and_note(srv, probe, venv310):
    _two_nodes(probe)
    r = srv.submit_job(command=f"{venv310} train.py", gpu="pro6000", gpus=1, dry_run=True)
    assert "error" not in r and r["placement"]["node_hint"] == "gpu-local-02"
    assert any("gpu-local-02 에는 python3.12 만 있습니다" in w for w in r["warnings"]), r["warnings"]
    assert r["note"].startswith("인터프리터 확인 경고 1건")
    assert r["interp_check"]["missing"] == {"gpu-local-02": [venv310]}
    assert [urllib.parse.urlparse(c["url"]).hostname for c in probe["calls"]] == ["gpu-local-02"]
    ev = _placement_events()[-1]
    assert ev["interp_check"]["missing"] == {"gpu-local-02": [venv310]}
    assert ev["interp_check"]["nodes"] == ["gpu-local-02"]


def test_brain_queue_checks_every_node_of_the_type(srv, probe, venv310, monkeypatch):
    """큐 대기는 어느 노드에 뜰지 모른다 — 그 타입의 가동 중 노드 전부에 묻는다."""
    _two_nodes(probe)
    monkeypatch.setattr(srv, "_inflight_nodes",
                        lambda *a, **k: ([dict(n, free=0) for n in srv.availability.collect()["nodes"]],
                                         None))
    r = srv.submit_job(command=f"{venv310} t.py", gpu="any", gpus=1, queue_if_full=True,
                       failover_scope="asan", dry_run=True)
    assert r["placement"]["decision"] == "queue"
    assert r["interp_check"]["nodes"] == ["gpu-local-01", "gpu-local-02"]
    assert r["interp_check"]["missing"] == {"gpu-local-02": [venv310]}


def test_real_submission_is_never_blocked(srv, probe, venv310, fake_sbatch):
    _two_nodes(probe)
    r = srv.submit_job(command=f"{venv310} train.py", gpu="pro6000", gpus=1)
    assert r["submitted"] and r["job_id"] == "5151"
    assert any("gpu-local-02 에 없습니다" in w for w in r["warnings"])
    assert r["note"].startswith("인터프리터 확인 경고 1건")


def test_escape_dry_run_warns_on_shared_missing_and_skips_nodes(srv, probe, venv310, fs):
    _two_nodes(probe)
    gone = str(fs["home"] / "u" / "old" / "bin" / "python3")
    r = srv.submit_job(command=f"{gone} a.py && {venv310} b.py", partition="pro6000", gpus=1,
                       dry_run=True)
    assert any("어느 노드에 배치돼도" in w for w in r["warnings"]), r["warnings"]
    assert r["note"].startswith("인터프리터 확인 경고 1건")
    assert probe["calls"] == []                                        # 소속 노드를 몰라 안 묻는다
    ev = _placement_events()[-1]
    assert ev["path"] == "escape"
    assert ev["interp_check"]["shared_missing"] == [gone]
    assert ev["interp_check"]["node_local"] == ["/usr/bin/python3.10"]
    assert ev["interp_check"]["skipped"] == "escape_no_partition_nodes"


def test_clean_script_adds_nothing(srv, probe):
    r = srv.submit_job(command="python train.py", gpu="a6000", gpus=1, dry_run=True)
    assert "interp_check" not in r and r["note"].startswith("dry_run")
    assert probe["calls"] == []
    assert _placement_events()[-1]["interp_check"]["candidates"] == []


def test_watchdog_line_is_not_checked(srv, probe, monkeypatch):
    """렌더러가 넣은 감시자 줄(/usr/bin/python3, 백그라운드)은 없어도 잡이 죽지 않는다 — 묻지 않는다."""
    from conftest import SAMPLE_SITE
    from slurm_mcp import config
    from slurm_mcp.config import Policy
    monkeypatch.setattr(config, "_CACHED", Policy.from_dict(
        {**SAMPLE_SITE, "idle_reclaim": {"enabled": True, "action": "warn", "minutes": 60}}))
    r = srv.submit_job(command="python train.py", gpu="a6000", gpus=1, dry_run=True)
    assert "idle_watch.py" in r["script"] and "/usr/bin/python3" in r["script"]
    assert probe["calls"] == [] and "interp_check" not in r


def test_disabled_env_no_http_and_event_is_none(srv, probe, venv310, monkeypatch):
    monkeypatch.setenv(interp.SWITCH_ENV, "0")
    _two_nodes(probe)
    r = srv.submit_job(command=f"{venv310} t.py", gpu="pro6000", gpus=1, dry_run=True)
    assert probe["calls"] == [] and "interp_check" not in r
    assert not any("인터프리터" in w for w in r["warnings"])
    assert _placement_events()[-1]["interp_check"] is None


def test_check_crash_never_breaks_submission(srv, monkeypatch, fake_sbatch):
    def boom(*a, **k):
        raise RuntimeError("버그")
    monkeypatch.setattr(interp, "check_script", boom)
    r = srv.submit_job(command="python t.py", gpu="a6000", gpus=1)
    assert r["submitted"]
