"""판정 영속 로그(decisions.jsonl) 단위 테스트 — 정량지표 ③(c).

로그 경로는 전부 `SLURM_MCP_DECISIONS_DIR`로 tmp에 격리한다(사용자 홈 오염 금지).
`collect()`는 sinfo 실행과 agent HTTP를 monkeypatch로 막아 네트워크·클러스터 없이 돈다.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from datetime import datetime, timezone

import pytest

from slurm_mcp import availability, decisions
from slurm_mcp.slurmcmd import CmdResult


def _sinfo_line(node: str, state: str, partition: str, gres: str, gres_used: str) -> str:
    """SINFO_GRES_FMT(NodeHost:30,StateLong:20,Partition:25,Gres:80,GresUsed:80) 고정폭 한 줄."""
    return f"{node:<30}{state:<20}{partition:<25}{gres:<80}{gres_used:<80}"


def _agent(nvml_ok=True, busy=0, total=1):
    gpus = [
        {"gpu_idx": i, "name": "x", "util_pct": 0.0, "vram_used_gb": 0.5,
         "vram_total_gb": 48.0, "vram_pct": 60.0 if i < busy else 1.0,
         "temp_c": 40.0, "processes": [{"pid": 1}] if i < busy else []}
        for i in range(total)
    ]
    return {"server": "x", "nvml_ok": nvml_ok, "gpus": gpus}


@pytest.fixture()
def decisions_dir(tmp_path, monkeypatch):
    """로그 디렉토리를 tmp로 격리 + 관련 env를 결정론적으로 초기화."""
    d = tmp_path / "slurm-mcp-home"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(d))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    monkeypatch.delenv("SLURM_MCP_ALLOW_SLURM_ONLY", raising=False)
    monkeypatch.delenv("SLURM_MCP_GPU_AGENTS", raising=False)
    return d


def _fake_cluster(monkeypatch, lines, agents_by_node):
    """availability.run(sinfo)과 fetch_agent를 대체(네트워크·slurm 불필요)."""
    monkeypatch.setattr(
        availability, "run",
        lambda binary, args, **kw: CmdResult(0, "\n".join(lines) + "\n", ""),
    )
    # agent_map은 노드명 → http://<node>:7777 유도 → URL에서 노드명을 되짚는다.
    def fake_fetch(url):
        node = url.removeprefix("http://").split(":")[0]
        return agents_by_node.get(node)
    monkeypatch.setattr(availability, "fetch_agent", fake_fetch)


IDLE_A6000 = _sinfo_line("node-a", "idle", "a6000", "gpu:a6000:1", "gpu:a6000:0(IDX:N/A)")


def _read_lines(path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# --- (a) 정상 기록·스키마 -------------------------------------------------

def test_writes_one_line_with_expected_schema(decisions_dir, monkeypatch):
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent(busy=0, total=1)})

    result = availability.collect()
    assert result["nodes"][0]["free"] == 1  # 기존 반환값 불변

    records = _read_lines(decisions_dir / "decisions.jsonl")
    assert len(records) == 1
    rec = records[0]
    assert set(rec) == {"ts", "event", "nodes", "warnings", "squatter_detected"}
    assert rec["event"] == "availability"
    assert rec["squatter_detected"] is False
    assert rec["warnings"] == []
    ts = datetime.fromisoformat(rec["ts"])
    assert ts.tzinfo is not None and ts.utcoffset() == timezone.utc.utcoffset(None)

    node = rec["nodes"][0]
    assert node == {
        "node": "node-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1,
        "free": 1, "state": "idle", "confidence": "both", "ssh_occupied": False,
    }


def test_dir_700_file_600(decisions_dir, monkeypatch):
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent()})
    availability.collect()
    assert stat.S_IMODE(decisions_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((decisions_dir / "decisions.jsonl").stat().st_mode) == 0o600


def test_appends_across_calls(decisions_dir, monkeypatch):
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent()})
    availability.collect()
    availability.collect()
    assert len(_read_lines(decisions_dir / "decisions.jsonl")) == 2


# --- (b) squatter 시나리오 -------------------------------------------------

def test_squatter_detected_true_and_warning_captured(decisions_dir, monkeypatch):
    # slurm used=0인데 agent가 busy=1 → SSH 직접점유 의심 → 노드 배제
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent(busy=1, total=1)})

    result = availability.collect()
    assert result["nodes"][0]["ssh_occupied"] is True
    assert result["nodes"][0]["free"] == 0

    rec = _read_lines(decisions_dir / "decisions.jsonl")[0]
    assert rec["squatter_detected"] is True
    assert rec["nodes"][0]["ssh_occupied"] is True
    assert rec["nodes"][0]["free"] == 0
    assert any("squatter" in w.lower() for w in rec["warnings"])


def test_fail_closed_degradation_recorded_without_squatter(decisions_dir, monkeypatch):
    # agent 무응답 → fail-closed 강등(free=0)이지만 squatter는 아님(구분 가능해야 함)
    _fake_cluster(monkeypatch, [IDLE_A6000], {})  # fetch_agent → None
    availability.collect()
    rec = _read_lines(decisions_dir / "decisions.jsonl")[0]
    assert rec["squatter_detected"] is False
    assert rec["nodes"][0]["confidence"] == "none"
    assert rec["nodes"][0]["free"] == 0


# --- (c) env 끄기 ----------------------------------------------------------

def test_env_switch_off_writes_nothing(decisions_dir, monkeypatch):
    monkeypatch.setenv("SLURM_MCP_DECISIONS", "0")
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent(busy=1, total=1)})

    result = availability.collect()
    assert result["nodes"][0]["ssh_occupied"] is True  # 판정은 그대로
    assert not decisions_dir.exists()  # 디렉토리조차 만들지 않는다


def test_env_switch_other_values_stay_on(decisions_dir, monkeypatch):
    monkeypatch.setenv("SLURM_MCP_DECISIONS", "1")
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent()})
    availability.collect()
    assert (decisions_dir / "decisions.jsonl").exists()


# --- (d) 쓰기 실패에도 availability 정상 ------------------------------------

@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root는 읽기전용 디렉토리를 무시하고 써버린다")
def test_readonly_parent_does_not_break_availability(tmp_path, monkeypatch):
    parent = tmp_path / "readonly"
    parent.mkdir()
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(parent / "nested"))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    monkeypatch.delenv("SLURM_MCP_ALLOW_SLURM_ONLY", raising=False)
    _fake_cluster(monkeypatch, [IDLE_A6000], {"node-a": _agent(busy=1, total=1)})

    os.chmod(parent, 0o500)
    try:
        result = availability.collect()  # 예외 없이 정상 반환되어야 한다
        assert result["nodes"][0]["ssh_occupied"] is True
        assert result["nodes"][0]["free"] == 0
        assert result["gpu_types"]["a6000"]["free"] == 0
        assert any("squatter" in w.lower() for w in result["warnings"])
        assert not (parent / "nested").exists()
    finally:
        os.chmod(parent, 0o700)  # tmp 정리를 위해 복구


def test_log_decision_swallows_unserializable_payload(decisions_dir):
    class Weird:
        def __repr__(self):
            return "<weird>"

    decisions.log_decision("availability", {"nodes": [], "warnings": [Weird()],
                                            "squatter_detected": False})
    rec = _read_lines(decisions_dir / "decisions.jsonl")[0]
    assert rec["warnings"] == ["<weird>"]  # default=str 폴백, 예외 없음


def test_log_decision_never_raises_on_bad_dir(monkeypatch, tmp_path):
    # 디렉토리 자리에 일반 파일이 있어 mkdir이 실패하는 경우
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(blocker))
    monkeypatch.delenv("SLURM_MCP_DECISIONS", raising=False)
    decisions.log_decision("availability", {"nodes": [], "warnings": [],
                                            "squatter_detected": False})
    assert blocker.read_text() == "not a dir"


# --- 기타: 판정이 없으면 기록도 없다 ----------------------------------------

def test_sinfo_error_writes_nothing(decisions_dir, monkeypatch):
    monkeypatch.setattr(availability, "run",
                        lambda binary, args, **kw: CmdResult(1, "", "sinfo: boom"))
    result = availability.collect()
    assert "error" in result
    assert not decisions_dir.exists()


# ── 공유 사본(사이트 수집용) — 2026-09-09 추가 ────────────────────────────────
# 개인 로그가 0600 이라 **남의 계정 로그를 아무도 못 읽는다**. 여러 사람이 쓰는 사이트에서
# "MCP 계층에서 몇 건의 배치 사건이 있었나"를 셀 수 없었다. 공유 사본으로 해결하되,
# 남이 읽는 파일이므로 나가는 필드를 화이트리스트로 고정한다.

def _shared_rows(shared, user="tester"):
    p = shared / f"{user}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def test_shared_copy_is_written_next_to_private_log(tmp_path, monkeypatch):
    priv, shared = tmp_path / "priv", tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(priv))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(shared))
    decisions.log_decision("placement", {"user": "tester", "job_name": "abx-1",
                                         "partition": "a6000", "decision": "target"})
    assert (priv / "decisions.jsonl").exists()          # 개인 로그는 그대로
    rows = _shared_rows(shared)
    assert len(rows) == 1 and rows[0]["job_name"] == "abx-1" and rows[0]["partition"] == "a6000"
    assert oct((shared / "tester.jsonl").stat().st_mode & 0o777) == "0o644"   # 수집자가 읽어야 한다


def test_shared_copy_omits_user_supplied_text(tmp_path, monkeypatch):
    """🔴 남이 읽는 파일이다 — 사용자가 친 경로·거부 메시지가 나가면 안 된다."""
    shared = tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(tmp_path / "priv"))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(shared))
    decisions.log_decision("guard", {"user": "tester", "job_name": "j",
                                     "message": "정책 메시지", "hit": "/data/mine/secret"})
    decisions.log_decision("rejected", {"user": "tester", "job_name": "j2",
                                        "rejections": ["파괴 패턴: /home/me/x", "두 번째"]})
    blob = json.dumps(_shared_rows(shared), ensure_ascii=False)
    for leaked in ("/data/mine/secret", "정책 메시지", "/home/me/x"):
        assert leaked not in blob, leaked
    rows = _shared_rows(shared)
    assert rows[0]["guard_hit"] is True          # 걸렸다는 사실은 센다
    assert rows[1]["rejections_n"] == 2          # 몇 건인지도 센다
    assert "hit" not in rows[0] and "message" not in rows[0] and "rejections" not in rows[1]


def test_shared_copy_can_be_opted_out_and_kill_switch_kills_both(tmp_path, monkeypatch):
    priv, shared = tmp_path / "priv", tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(priv))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(shared))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED", "0")     # 공유만 끈다
    decisions.log_decision("placement", {"user": "tester", "job_name": "a"})
    assert (priv / "decisions.jsonl").exists() and not _shared_rows(shared)

    monkeypatch.delenv("SLURM_MCP_DECISIONS_SHARED")
    monkeypatch.setenv("SLURM_MCP_DECISIONS", "0")            # 전체 킬 스위치
    decisions.log_decision("placement", {"user": "tester", "job_name": "b"})
    assert not _shared_rows(shared)
    assert len((priv / "decisions.jsonl").read_text().splitlines()) == 1   # 안 늘었다


def test_shared_failure_never_breaks_private_log_or_submit(tmp_path, monkeypatch):
    """공유 디렉토리가 막혀 있어도 개인 로그는 남고 예외는 새지 않는다."""
    priv = tmp_path / "priv"
    blocked = tmp_path / "blocked"
    blocked.mkdir(mode=0o500)                                  # 쓰기 불가
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(priv))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(blocked / "sub"))
    decisions.log_decision("placement", {"user": "tester", "job_name": "a"})   # 예외 없이 통과
    assert (priv / "decisions.jsonl").exists()


def test_shared_dir_comes_from_site_config_when_env_absent(tmp_path, monkeypatch):
    """사이트 설정 파일 하나로 전 계정에 적용된다 — 계정마다 env 를 심지 않아도 된다."""
    monkeypatch.delenv("SLURM_MCP_DECISIONS_SHARED_DIR", raising=False)
    monkeypatch.delenv("SLURM_MCP_DECISIONS_SHARED", raising=False)
    cfg = tmp_path / "site.json"
    cfg.write_text(json.dumps({"shared_decisions_dir": str(tmp_path / "s")}))
    monkeypatch.setattr(decisions, "SITE_CONFIG_PATH", str(cfg))
    assert decisions.shared_dir() == tmp_path / "s"
    monkeypatch.setattr(decisions, "SITE_CONFIG_PATH", str(tmp_path / "없음.json"))
    assert decisions.shared_dir() is None                      # 설정 없는 사이트가 정상
    cfg.write_text("{깨진 json")
    monkeypatch.setattr(decisions, "SITE_CONFIG_PATH", str(cfg))
    assert decisions.shared_dir() is None                      # 깨져도 조용히 끈다(제출을 막지 않는다)


def test_user_name_in_filename_is_sanitised(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(tmp_path / "priv"))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(shared))
    for who in ("../../etc/passwd", ".hidden", "a b;rm -rf x"):
        decisions.log_decision("placement", {"user": who, "job_name": "a"})
    names = sorted(p.name for p in shared.iterdir())
    # 경로 구분자·공백·메타문자가 지워지고, 앞의 점도 털린다(숨김 파일이면 수집에서 빠진다)
    assert names == ["abrm-rfx.jsonl", "etcpasswd.jsonl", "hidden.jsonl"], names
    assert not any(n.startswith(".") or "/" in n for n in names)


def test_conftest_isolates_shared_copy_too(tmp_path):
    """🔴 회귀 잠금 — 공용 픽스처가 **공유 사본도** 임시 경로로 돌리는지.

    개인 로그만 격리하고 공유본을 놔두면 테스트가 사이트 수집함에 그대로 쓴다.
    2026-09-11 에 실제로 그랬다(pytest 가 공유 수집함에 40줄). 그 40줄 중 셋은
    잡 이름이 제외 규칙에 안 걸려 논문 지표로 집계될 뻔했다.
    """
    shared = os.environ.get("SLURM_MCP_DECISIONS_SHARED_DIR", "")
    assert shared, "conftest 가 SLURM_MCP_DECISIONS_SHARED_DIR 를 세우지 않았다"
    assert "/tmp" in shared or "pytest" in shared, f"공유 경로가 임시 경로가 아니다: {shared}"
    assert "abx-seminar" not in shared, f"공유 경로가 사이트 수집함을 가리킨다: {shared}"
    # 실제로 써 보고 사이트 경로가 아닌 곳에 떨어지는지 확인
    decisions.log_decision("placement", {"user": "tester", "job_name": "isolation-check"})
    assert (Path(shared) / "tester.jsonl").exists()


def test_shared_copy_keeps_the_failure_kind_but_not_the_message(tmp_path, monkeypatch):
    """실패 **원인**은 공유하되 자유 문장은 계속 막는다.

    `error` 에는 sbatch 가 뱉은 경로·스크립트 이름이 그대로 들어온다(남이 읽으면 안 된다).
    반면 `error_kind` 는 열거값, `retry_after_s` 는 정수라 샐 것이 없다 — 그래서 남의
    계정에서도 「차단이었나 sbatch 오류였나」를 셀 수 있다(2026-09-23 스윕 차단 분석).
    """
    shared = tmp_path / "shared"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(tmp_path / "priv"))
    monkeypatch.setenv("SLURM_MCP_DECISIONS_SHARED_DIR", str(shared))
    decisions.log_decision("submit_failed", {
        "user": "tester", "job_name": "j", "error_kind": "sbatch_error", "retry_after_s": None,
        "error": "sbatch: error: /home/me/secret-project/run.sh 없음"})
    decisions.log_decision("submit_failed", {
        "user": "tester", "job_name": "j2", "error_kind": "rate_limited", "retry_after_s": 14,
        "error": "이 세션에서 최근 1분 제출이 12건 한도에 도달했습니다. 14초 뒤 다시 시도하세요."})

    rows = _shared_rows(shared)
    assert [r["error_kind"] for r in rows] == ["sbatch_error", "rate_limited"]
    assert rows[1]["retry_after_s"] == 14
    blob = json.dumps(rows, ensure_ascii=False)
    assert "error" not in rows[0] and "/home/me/secret-project" not in blob
