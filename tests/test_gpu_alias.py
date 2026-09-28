"""gpu= 표기 정규화(0.4.2) — 사람이 칠 만한 이름을 정책 이름·any 로.

왜: 2026-09-28 판정 로그 실측으로 랩원 둘이 두뇌를 거치지 않는 `partition="local"` 을 1,265번 썼고
GRES 이름 `gpu="rtxpro6000"` 이 13번 들어왔다. 글자가 다르다는 이유로 거부하면 사람은 두뇌를 포기한다.
검증하는 불변식: (1) 정책 이름·any 는 그대로(별칭 표시 없음) (2) 대소문자·구분자·NVIDIA/RTX 접두사·GRES
이름·파티션이 같은 타입으로 (3) local·all 은 any 이고 **후보를 넓히지 않는다** (4) 다른 카드 이름은 추측하지
않는다(A6000 Ada·L40S·RTX 6000) (5) 한 표기가 두 타입에 걸리면 고르지 않는다 (6) 로그의 requested_gpu 는
정규화된 이름, 원래 표기는 gpu_alias (7) dry_run 승인 캐시는 표기가 달라도 같은 요청으로 본다.
"""
from __future__ import annotations

import json

import pytest

from slurm_mcp import config, decisions, server
from slurm_mcp.config import Policy
from slurm_mcp.placement import decide, normalize_gpu

from conftest import SAMPLE_SITE


def _node(name, gtype, free, state="idle"):
    return {"node": name, "gpu_type": gtype, "total": 1, "slurm_free": free, "free": free,
            "state": state, "confidence": "both", "ssh_occupied": False}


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
    def set_nodes(nodes):
        avail = {"nodes": nodes, "warnings": [], "gpu_types": {}}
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


# ── 순수 정규화 ────────────────────────────────────────────────────────────────
def test_policy_names_and_any_pass_through_unmarked(policy):
    for name in ("a6000", "pro6000", "l40", "any"):
        assert normalize_gpu(name, policy) == (name, None, [])


@pytest.mark.parametrize("raw,want", [
    ("A6000", "a6000"), ("RTX A6000", "a6000"), ("NVIDIA RTX A6000", "a6000"), ("rtxa6000", "a6000"),
    ("rtx-a6000", "a6000"), (" a6000 ", "a6000"),
    ("PRO6000", "pro6000"), ("Pro6000", "pro6000"), ("pro 6000", "pro6000"), ("rtxpro6000", "pro6000"),
    ("RTX PRO 6000", "pro6000"), ("rtx_pro_6000", "pro6000"), ("rtx-pro-6000", "pro6000"),
    ("NVIDIA RTX PRO 6000", "pro6000"), ("RTXPRO6000", "pro6000"),
    ("L40", "l40"), ("NVIDIA L40", "l40"),
    ("local", "any"), ("LOCAL", "any"), ("all", "any"), ("All", "any"), ("ANY", "any"),
])
def test_variants_resolve_and_keep_original(policy, raw, want):
    assert normalize_gpu(raw, policy) == (want, raw, [])


@pytest.mark.parametrize("raw", ["h100", "A6000 Ada", "RTX 6000", "rtx6000", "6000", "L40S", "remote",
                                 "rtx", "nvidia", ""])
def test_other_cards_and_noise_are_not_guessed(policy, raw):
    assert normalize_gpu(raw, policy) == (raw, None, [])


def test_gres_name_resolves_even_when_it_differs_from_type_name():
    pol = Policy.from_dict({"gpu_types": [{"name": "big", "partition": "p1", "gres_type": "h100"}]})
    assert normalize_gpu("H100", pol) == ("big", "H100", [])
    assert normalize_gpu("p1", pol) == ("big", "p1", [])


def test_shared_partition_is_ambiguous_unless_it_is_the_any_partition():
    two = {"gpu_types": [{"name": "x1", "partition": "gpu", "gres_type": "x1"},
                         {"name": "x2", "partition": "gpu", "gres_type": "x2"}]}
    assert normalize_gpu("gpu", Policy.from_dict(dict(two, any_partition="local"))) == ("gpu", None, ["x1", "x2"])
    assert normalize_gpu("GPU", Policy.from_dict(dict(two, any_partition="gpu"))) == ("any", "GPU", [])


def test_exact_policy_name_beats_any_alias_and_name_collisions_are_ambiguous():
    pol = Policy.from_dict({"gpu_types": [{"name": "all"}, {"name": "a6000"}, {"name": "A6000"}]})
    assert normalize_gpu("all", pol) == ("all", None, [])
    assert normalize_gpu("a6000", pol) == ("a6000", None, [])
    assert normalize_gpu("RTX A6000", pol) == ("RTX A6000", None, ["A6000", "a6000"])


def test_invalid_message_lists_any_aliases(policy):
    r = decide(gpu="h100", gpus=1, allow_failover=True, failover_scope="asan", queue_if_full=False,
               nodes=[], policy=policy)
    assert r["decision"] == "invalid"
    assert "any(=all·local)" in r["reason"] and "GRES 이름" in r["reason"]


def test_empty_policy_message_unchanged():
    r = decide(gpu="a6000", gpus=1, allow_failover=True, failover_scope="all", queue_if_full=False,
               nodes=[], policy=Policy())
    assert "정책이 비어 있음" in r["reason"] and "policy.json" in r["reason"]


# ── 서버 경로 ─────────────────────────────────────────────────────────────────
def test_submit_with_uppercase_gpu_places_and_logs_both_names(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="PRO6000", gpus=1, job_name="abx-alias-1", dry_run=True)
    assert r["placement"]["decision"] == "target" and r["placement"]["gpu_type"] == "pro6000"
    assert r["requested_gpu"] == "pro6000"
    assert r["gpu_alias"] == {"requested": "PRO6000", "resolved": "pro6000"}
    ev = _events(logdir)
    assert ev[0]["event"] == "placement"
    assert ev[0]["requested_gpu"] == "pro6000" and ev[0]["gpu_alias"] == "PRO6000"


def test_gres_name_rtxpro6000_is_accepted(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="rtxpro6000", gpus=1, job_name="abx-alias-2", dry_run=True)
    assert r["placement"]["gpu_type"] == "pro6000" and "#SBATCH --partition=pro6000" in r["script"]


def test_local_means_any(logdir, cluster, fake_sbatch):
    cluster([_node("n-a", "a6000", 0), _node("n-p", "pro6000", 1)])
    r = server.submit_job(command="hostname", gpu="local", gpus=1, job_name="abx-alias-3", dry_run=True,
                          failover_scope="asan")
    assert r["placement"]["decision"] == "target" and r["placement"]["gpu_type"] == "pro6000"
    assert r["placement"]["failed_over"] is False          # any 와 같다 — 「아무거나」라 failover 가 아니다
    assert _events(logdir)[0]["requested_gpu"] == "any"


def test_all_does_not_widen_to_out_of_scope_gpu(logdir, cluster):
    """`all` 은 any 와 같을 뿐 — 스코프 밖(l40)만 비어 있으면 자리 없음이다(원격 노드로 끌려가지 않는다)."""
    cluster([_node("n-a", "a6000", 0), _node("n-p", "pro6000", 0), _node("n-l", "l40", 1)])
    r = server.submit_job(command="hostname", gpu="all", gpus=1, job_name="abx-alias-4", dry_run=True,
                          failover_scope="asan")
    assert r.get("all_full") is True
    assert r["gpu_alias"] == {"requested": "all", "resolved": "any"}
    ev = _events(logdir)
    assert ev[-1]["event"] == "all_full" and ev[-1]["gpu_alias"] == "all"
    assert "l40" not in (ev[-1].get("candidates") or [])


def test_all_full_queue_with_alias_uses_any_partition(logdir, cluster, fake_sbatch):
    cluster([_node("n-a", "a6000", 0), _node("n-p", "pro6000", 0)])
    r = server.submit_job(command="hostname", gpu="LOCAL", gpus=1, job_name="abx-alias-5", dry_run=True,
                          failover_scope="asan", queue_if_full=True)
    assert r["placement"]["decision"] == "queue" and r["placement"]["partition"] == "local"


def test_policy_name_has_no_alias_field(logdir, cluster, fake_sbatch):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-alias-6", dry_run=True)
    assert "gpu_alias" not in r
    assert "gpu_alias" not in _events(logdir)[0]


def test_unknown_card_is_still_invalid_with_hint(logdir, cluster):
    cluster(BOTH_FREE())
    r = server.submit_job(command="hostname", gpu="H100", gpus=1, job_name="abx-alias-7", dry_run=True)
    assert "error" in r and "any(=all·local)" in r["error"] and "gpu_alias" not in r
    assert _events(logdir)[-1]["requested_gpu"] == "H100"


def test_ambiguous_name_reason_names_candidates(logdir, monkeypatch):
    pol = Policy.from_dict({"gpu_types": [{"name": "x1", "partition": "gpu", "gres_type": "x1"},
                                          {"name": "x2", "partition": "gpu", "gres_type": "x2"}],
                            "any_partition": "local"})
    monkeypatch.setattr(config, "_CACHED", pol)
    monkeypatch.setattr(server.availability, "collect",
                        lambda: {"nodes": [_node("n1", "x1", 1)], "warnings": [], "gpu_types": {}})
    r = server.submit_job(command="hostname", gpu="gpu", gpus=1, job_name="abx-alias-8", dry_run=True)
    assert "error" in r and "x1, x2" in r["error"]


def test_dry_run_approval_survives_spelling_change(logdir, cluster, fake_sbatch):
    """「PRO6000」으로 dry_run 승인하고 「pro6000」으로 제출해도 같은 요청 — 재승인 루프에 빠지지 않는다."""
    cluster(BOTH_FREE())
    server.submit_job(command="hostname", gpu="PRO6000", gpus=1, job_name="abx-alias-9", dry_run=True)
    r = server.submit_job(command="hostname", gpu="pro6000", gpus=1, job_name="abx-alias-9")
    assert r.get("submitted") is True and not r.get("placement_changed")


def test_gpu_alias_goes_to_shared_copy():
    assert "gpu_alias" in decisions.SHARED_FIELDS


def test_sample_site_fixture_still_has_gres_alias():
    """이 테스트 파일이 기대는 전제(pro6000 의 GRES 가 rtxpro6000)가 픽스처에서 빠지면 먼저 알린다."""
    assert any(t.get("gres_type") == "rtxpro6000" for t in SAMPLE_SITE["gpu_types"])
