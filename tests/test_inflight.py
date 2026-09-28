"""자기 제출 기억(in-flight ledger) — 연달아 낸 잡이 같은 카드로 몰리지 않게 한다.

실사례(교수님 관찰): 두 카드가 모두 비어 있을 때 잡 1 을 X 로 보내고 곧바로 잡 2 를 내면, 가용
현황에는 잡 1 이 아직 안 보여 두뇌가 잡 2 도 X 로 보낸다(잡 2 는 잡 1 뒤에 줄을 선다). 관측된
17건이 옳아 보였던 것은 대안 카드가 늘 차 있었기 때문이다.

장부 경로는 conftest 의 autouse 픽스처가 tmp 로 격리한다. squeue 는 가짜(`server.run` 또는
`runner=`)라 클러스터·네트워크를 건드리지 않는다. 순수 함수 테스트는 fastmcp 없이 돈다.
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest

from slurm_mcp import inflight
from slurm_mcp.slurmcmd import CmdResult, SlurmUnavailable


def _ledger():
    return inflight.ledger_path()


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _entry(job_id, ts, gpu_type="a6000", gpus=1, node_hint="n-a"):
    return {"ts": ts, "job_id": str(job_id), "gpu_type": gpu_type, "partition": gpu_type,
            "gpus": gpus, "node_hint": node_hint, "call_id": f"c{job_id}"}


def _rows(**states):
    """_rows(**{"101": "PENDING"}) → parse_squeue 산출과 같은 모양."""
    return inflight.parse_squeue("".join(f"{j}|{s}|\n" for j, s in states.items()))


# ── 장부 파일 ────────────────────────────────────────────────────────────────

def test_conftest_isolates_the_ledger():
    """🔴 회귀 잠금 — 테스트가 실제 장부(~/.cache/slurm-mcp/inflight.jsonl)에 쓰면 안 된다."""
    raw = os.environ.get(inflight.PATH_ENV, "")
    assert raw, "conftest 가 SLURM_MCP_INFLIGHT_PATH 를 세우지 않았다"
    assert str(_ledger()) != str(os.path.expanduser(inflight.DEFAULT_PATH))
    assert "/tmp" in raw or "pytest" in raw, raw


def test_record_then_load_roundtrip():
    now = time.time()
    assert inflight.record(job_id="101", gpu_type="a6000", partition="a6000", gpus=1,
                           node_hint="n-a", call_id="c1", now=now)
    got = inflight.load(now + 1)
    assert got == [{"ts": now, "job_id": "101", "gpu_type": "a6000", "partition": "a6000",
                    "gpus": 1, "node_hint": "n-a", "call_id": "c1"}]
    assert oct(_ledger().stat().st_mode & 0o777) == "0o600"          # 본인만 읽는다
    assert set(json.loads(_lines(_ledger())[0])) == set(inflight.FIELDS)


@pytest.mark.parametrize("kw", [
    dict(gpus=0), dict(gpus=-1), dict(gpus="x"), dict(gpu_type=None), dict(gpu_type=""),
    dict(job_id=""),
], ids=["cpu", "neg", "junk", "no-type", "empty-type", "no-job"])
def test_record_skips_what_it_cannot_attribute(kw):
    """CPU 잡이나 타입을 모르는 제출(여러 타입 파티션 등)은 깎을 곳이 없다 — 남기지 않는다."""
    base = dict(job_id="101", gpu_type="a6000", partition="a6000", gpus=1)
    base.update(kw)
    assert inflight.record(**base) is False
    assert not _ledger().exists()


def test_disabled_switch_neither_reads_nor_writes(monkeypatch):
    now = time.time()
    _ledger().parent.mkdir(parents=True, exist_ok=True)
    _ledger().write_text(json.dumps(_entry(7, now)) + "\n", encoding="utf-8")
    monkeypatch.setenv(inflight.SWITCH_ENV, "0")
    assert inflight.load(now) == []                                   # 파일이 있어도 안 읽는다
    assert inflight.record(job_id="8", gpu_type="a6000", partition="a6000", gpus=1) is False
    assert len(_lines(_ledger())) == 1                                # 안 늘었다


def test_ttl_expiry_filters_on_read_and_prunes_on_write(monkeypatch):
    monkeypatch.setenv(inflight.TTL_ENV, "180")
    inflight.record(job_id="1", gpu_type="a6000", partition="a6000", gpus=1, now=1000.0)
    assert [e["job_id"] for e in inflight.load(1100.0)] == ["1"]
    assert inflight.load(1181.0) == []                                # 읽을 때 걸러진다
    inflight.record(job_id="2", gpu_type="a6000", partition="a6000", gpus=1, now=1300.0)
    assert [json.loads(ln)["job_id"] for ln in _lines(_ledger())] == ["2"]   # 쓸 때 걷어 낸다


def test_broken_lines_are_ignored_then_pruned():
    now = time.time()
    _ledger().parent.mkdir(parents=True, exist_ok=True)
    _ledger().write_text('{"깨진 줄\n[1,2]\n' + json.dumps(_entry(5, now)) + "\n",
                         encoding="utf-8")
    assert [e["job_id"] for e in inflight.load(now)] == ["5"]
    inflight.record(job_id="6", gpu_type="pro6000", partition="pro6000", gpus=1, now=now)
    assert [json.loads(ln)["job_id"] for ln in _lines(_ledger())] == ["5", "6"]


@pytest.mark.parametrize("raw,want", [("", 180.0), ("60", 60.0), ("0", 0.0),
                                      ("abc", 180.0), ("-5", 180.0)])
def test_ttl_env(monkeypatch, raw, want):
    monkeypatch.setenv(inflight.TTL_ENV, raw)
    assert inflight.ttl_s() == want


def test_unwritable_ledger_never_raises_and_logs(monkeypatch, tmp_path, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("파일이라 디렉토리를 못 만든다")
    monkeypatch.setenv(inflight.PATH_ENV, str(blocker / "sub" / "inflight.jsonl"))
    with caplog.at_level(logging.WARNING, logger="slurm_mcp.inflight"):
        assert inflight.record(job_id="1", gpu_type="a6000", partition="a6000", gpus=1) is False
        assert inflight.load() == []
    assert any("장부" in r.getMessage() for r in caplog.records)


# ── 두 프로세스·스레드가 동시에 쓴다(한 사용자가 세션을 여러 개 띄운다) ─────────────────

def _seed_garbage():
    """만료된 줄·깨진 줄을 깔아 둔다 — 첫 기록이 제자리 재작성 경로를 타게."""
    _ledger().parent.mkdir(parents=True, exist_ok=True)
    stale = [json.dumps(_entry(900000 + i, 1.0)) for i in range(20)]
    _ledger().write_text("\n".join(stale + ['{"broken', "쓰레기"]) + "\n", encoding="utf-8")


def _assert_clean(expected_ids):
    lines = _lines(_ledger())
    rows = [json.loads(ln) for ln in lines]                           # 깨진 줄이 있으면 여기서 터진다
    assert all(set(r) == set(inflight.FIELDS) for r in rows)
    ids = [r["job_id"] for r in rows]
    assert len(ids) == len(set(ids)), "같은 줄이 두 번 들어갔다"
    assert set(ids) == set(expected_ids), "유실된 기록이 있다"


def test_concurrent_writers_threads():
    _seed_garbage()
    now = time.time()
    ids = [str(1000 + i) for i in range(200)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda j: inflight.record(
            job_id=j, gpu_type="a6000", partition="a6000", gpus=1, call_id="t", now=now), ids))
    assert all(results)
    _assert_clean(ids)


def test_concurrent_writers_processes():
    """별도 프로세스 = 별도 서버 세션. flock 이 없으면 줄이 섞이거나 재작성이 남의 줄을 지운다."""
    _seed_garbage()
    now = time.time()
    ids = [str(2000 + i) for i in range(120)]
    ctx = multiprocessing.get_context("spawn")       # 부모 상태를 물려받지 않는 진짜 별도 프로세스
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(inflight.record, job_id=j, gpu_type="pro6000", partition="pro6000",
                          gpus=1, call_id="p", now=now) for j in ids]
        assert all(f.result(timeout=60) for f in futs)
    _assert_clean(ids)


# ── 수요 판정(순수) ───────────────────────────────────────────────────────────

def test_pending_counts_running_counts_only_if_newer_finished_never():
    snap, now = 150.0, 210.0
    entries = [_entry(1, 100.0), _entry(2, 100.0), _entry(3, 100.0), _entry(4, 200.0),
               _entry(5, 120.0, gpu_type="pro6000", gpus=2)]
    rows = _rows(**{"1": "PENDING", "2": "RUNNING", "4": "RUNNING", "5": "CONFIGURING"})
    # 1: PENDING → 셈 / 2: RUNNING 인데 스냅샷보다 먼저 냈다 → 스냅샷이 이미 반영 / 3: 큐에 없음(끝남)
    # 4: RUNNING 인데 스냅샷보다 나중에 냈다 → 반영 못 함 → 셈 / 5: CONFIGURING → 셈(장수 2)
    assert inflight.pending_demand(entries, rows, snap, now, 180.0) == {"a6000": 2, "pro6000": 2}


def test_snapshot_timestamp_ordering_decides_running_jobs():
    rows = _rows(**{"1": "RUNNING"})
    e = [_entry(1, 150.0)]
    assert inflight.pending_demand(e, rows, 150.0, 160.0, 180.0) == {"a6000": 1}   # 같은 시각 = 못 봤다
    assert inflight.pending_demand(e, rows, 149.9, 160.0, 180.0) == {"a6000": 1}
    assert inflight.pending_demand(e, rows, 150.1, 160.0, 180.0) == {}              # 스냅샷이 뒤
    assert inflight.pending_demand(e, rows, None, 160.0, 180.0) == {"a6000": 1}     # 모르면 센다


def test_squeue_unavailable_counts_everything_within_ttl():
    entries = [_entry(1, 100.0), _entry(2, 100.0, gpu_type="pro6000"), _entry(3, 0.0)]
    # 3 은 TTL 밖 — 모를 때도 수명이 지난 것까지 세지는 않는다
    assert inflight.pending_demand(entries, None, 500.0, 200.0, 180.0) == {"a6000": 1, "pro6000": 1}


def test_array_and_het_rows_map_to_the_submitted_id():
    rows = inflight.parse_squeue("77_[2-9%2]|PENDING|\n77_0|RUNNING|n-a\n88+0|PENDING|\n")
    assert [r["job_id"] for r in rows] == ["77", "77", "88"]
    entries = [_entry(77, 100.0), _entry(88, 100.0, gpu_type="pro6000")]
    # 배열은 태스크 수가 아니라 제출 한 건으로 센다(모듈 docstring 의 알려진 한계)
    assert inflight.pending_demand(entries, rows, 150.0, 160.0, 180.0) == {"a6000": 1, "pro6000": 1}


def test_adjust_nodes_prefers_hint_clamps_and_copies():
    nodes = [{"node": "a1", "gpu_type": "a6000", "free": 1},
             {"node": "a2", "gpu_type": "a6000", "free": 2},
             {"node": "p1", "gpu_type": "pro6000", "free": 1},
             {"node": "a3", "gpu_type": "a6000", "free": 0}]
    snapshot = json.dumps(nodes)
    out, adj = inflight.adjust_nodes(nodes, {"a6000": 2, "l40": 1}, {"a6000": ["a2"]})
    assert json.dumps(nodes) == snapshot                              # 원본은 그대로(실측 보존)
    assert [n["free"] for n in out] == [1, 0, 1, 0]                   # 힌트 노드(a2)부터 깎는다
    assert adj == [{"node": "a2", "gpu_type": "a6000", "before": 2, "after": 0}]
    out, adj = inflight.adjust_nodes(nodes, {"a6000": 5})
    assert [n["free"] for n in out] == [0, 0, 1, 0]                   # 0 아래로 안 내린다
    assert [a["node"] for a in adj] == ["a1", "a2"]                   # 힌트 없으면 원래 순서


def test_node_hints_follow_counted_entries_only():
    entries = [_entry(1, 100.0, node_hint="n-a"), _entry(2, 100.0, node_hint="n-b")]
    rows = _rows(**{"1": "PENDING"})                                  # 2 는 끝났다
    assert inflight.node_hints(entries, rows, 150.0, 160.0, 180.0) == {"a6000": ["n-a"]}


def test_query_squeue_args_and_failure_modes():
    seen = []

    def ok(binary, args, **kw):
        seen.append((binary, args))
        return CmdResult(0, "12|PENDING|\n", "")
    assert inflight.query_squeue("alice", ["12", "3", "12"], runner=ok)[0]["state"] == "PENDING"
    assert seen == [("squeue", ["-h", "-u", "alice", "-j", "3,12", "-o", "%i|%T|%N"])]

    # 하나만 물었는데 purge 됐다 = 끝났다(못 물은 게 아니다)
    gone = lambda b, a, **k: CmdResult(1, "", "slurm_load_jobs error: Invalid job id specified")  # noqa: E731
    assert inflight.query_squeue("alice", ["12"], runner=gone) == []
    boom = lambda b, a, **k: CmdResult(1, "", "slurm_load_jobs error: Socket timed out")  # noqa: E731
    assert inflight.query_squeue("alice", ["12"], runner=boom) is None

    def unavailable(b, a, **k):
        raise SlurmUnavailable("squeue 없음")
    assert inflight.query_squeue("alice", ["12"], runner=unavailable) is None
    assert inflight.query_squeue("alice", ["x;rm"], runner=unavailable) == []   # 숫자 id 만 묻는다


# ── 서버 경로(두뇌·이스케이프) ────────────────────────────────────────────────

BOTH_FREE = [
    {"node": "n-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1, "free": 1,
     "state": "idle", "confidence": "both", "ssh_occupied": False},
    {"node": "n-p", "gpu_type": "pro6000", "total": 1, "slurm_free": 1, "free": 1,
     "state": "idle", "confidence": "both", "ssh_occupied": False},
]


@pytest.fixture
def srv(monkeypatch, policy, tmp_path):
    pytest.importorskip("fastmcp")
    from slurm_mcp import config, server
    monkeypatch.setattr(config, "_CACHED", policy)            # 순서 a6000 → pro6000 → l40
    monkeypatch.setattr(server, "HOME", str(tmp_path / "home"))
    return server


@pytest.fixture
def cluster(srv, monkeypatch):
    """가용 현황 가짜 — 호출마다 **새로 찍은** 스냅샷처럼 collected_at 을 그 시각으로 싣는다.
    노드 free 는 고정이다(실제로 Slurm 이 첫 잡을 아직 할당하지 않은 상태를 흉내 낸다)."""
    state = {"stale_at": None}

    def collect():
        at = state["stale_at"] if state["stale_at"] is not None else time.time()
        return {"nodes": [dict(n) for n in BOTH_FREE], "warnings": [], "collected_at": at,
                "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1},
                              "pro6000": {"partition": "pro6000", "free": 1, "total": 1}}}
    monkeypatch.setattr(srv.availability, "collect", collect)
    return state


@pytest.fixture
def sbatch(srv, monkeypatch):
    """성공하는 가짜 sbatch — 4001, 4002, … 를 차례로 돌려준다."""
    issued = []

    def ok(payload, rr):
        jid = str(4001 + len(issued))
        issued.append((jid, rr.script))
        payload.update(job_id=jid, submitted=True)
        return payload
    monkeypatch.setattr(srv, "_run_sbatch", ok)
    return issued


@pytest.fixture
def squeue(srv, monkeypatch):
    """내 잡의 squeue 상태 가짜. states[job_id] = 'PENDING' 등, fail=True 면 조회 실패."""
    st = {"states": {}, "fail": False, "calls": []}

    def fake_run(binary, args, **kw):
        assert binary == "squeue", binary                      # 이 테스트들에서 다른 명령은 안 나간다
        st["calls"].append(args)
        if st["fail"]:
            raise SlurmUnavailable("squeue 타임아웃")
        return CmdResult(0, "".join(f"{j}|{s}|\n" for j, s in st["states"].items()), "")
    monkeypatch.setattr(srv, "run", fake_run)
    return st


def _events():
    from slurm_mcp import decisions
    p = decisions.log_path()
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


@pytest.mark.parametrize("gpu,decision", [("any", "target"), ("a6000", "failover")])
def test_burst_second_job_goes_to_the_other_free_card(srv, cluster, sbatch, squeue, gpu, decision):
    """🔴 핵심 시나리오. 두 카드 다 빔, 정책 순서상 a6000 이 먼저 → 잡 1 은 a6000.
    곧바로 낸 잡 2 는 (가용 현황엔 여전히 a6000 이 비어 보여도) pro6000 으로 가야 한다."""
    r1 = srv.submit_job(command="python a.py", gpu=gpu, gpus=1, job_name="burst-1")
    assert r1["submitted"] and r1["placement"]["node_hint"] == "n-a"
    squeue["states"] = {"4001": "PENDING"}                     # Slurm 이 아직 할당하지 않았다

    r2 = srv.submit_job(command="python b.py", gpu=gpu, gpus=1, job_name="burst-2")
    assert r2["submitted"] and r2["job_id"] == "4002"
    assert r2["placement"]["partition"] == "pro6000" and r2["placement"]["node_hint"] == "n-p"
    assert r2["placement"]["decision"] == decision
    assert r2["occupancy"]["a6000"]["free"] == 1               # 응답의 실측 현황은 그대로
    assert any("보정" in w and "n-a(a6000) 1→0" in w for w in r2["availability_warnings"])
    assert squeue["calls"] == [["-h", "-u", srv.USER, "-j", "4001", "-o", "%i|%T|%N"]]

    ev = _events()
    adj = [e for e in ev if e["event"] == "inflight_adjust"]
    assert len(adj) == 1                                       # 첫 제출엔 장부가 비어 있어 없다
    a = adj[0]
    assert a["n_entries"] == 1 and a["demand"] == {"a6000": 1} and a["squeue_ok"] is True
    assert a["adjustments"] == [{"node": "n-a", "gpu_type": "a6000", "before": 1, "after": 0}]
    assert a["path"] == "brain" and a["job_name"] == "burst-2" and a["dry_run"] is False
    placements = [e for e in ev if e["event"] == "placement"]
    assert placements[0]["inflight_demand"] is None
    assert placements[1]["inflight_demand"] == {"a6000": 1}
    assert placements[1]["call_id"] == a["call_id"]            # 같은 호출로 묶인다
    assert placements[1]["seen_free"]["by_node"] == {"n-a": 1, "n-p": 1}   # seen_free 는 보정 전 실측
    assert [e["job_id"] for e in inflight.load()] == ["4001", "4002"]


def test_without_the_ledger_the_second_job_piles_onto_the_same_card(srv, cluster, sbatch,
                                                                     squeue, monkeypatch):
    """대조군 — 장부를 끄면 예전 동작(잡 2 도 a6000)이 재현되고, squeue 도 안 부른다."""
    monkeypatch.setenv(inflight.SWITCH_ENV, "0")
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["placement"]["node_hint"] == "n-a"
    assert squeue["calls"] == [] and not _ledger().exists()
    assert not [e for e in _events() if e["event"] == "inflight_adjust"]


def test_running_job_seen_by_a_fresh_snapshot_is_not_counted_twice(srv, cluster, sbatch, squeue):
    """잡 1 이 이미 RUNNING 이고 스냅샷이 그 뒤에 찍혔다면 스냅샷이 반영했다고 믿는다((b) 규칙).
    (이 가짜 스냅샷은 free 를 고정으로 주므로 두뇌는 다시 a6000 을 본다 — 규칙의 방향만 확인한다.)"""
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["states"] = {"4001": "RUNNING"}
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["placement"]["node_hint"] == "n-a"
    assert not [e for e in _events() if e["event"] == "inflight_adjust"]


def test_running_job_newer_than_a_stale_snapshot_is_counted(srv, cluster, sbatch, squeue):
    """스냅샷이 제출보다 먼저 찍혔으면(캐시·다른 세션) RUNNING 이어도 반영됐을 수 없다."""
    cluster["stale_at"] = time.time() - 60                     # 1분 전에 찍힌 스냅샷
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["states"] = {"4001": "RUNNING"}
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["placement"]["node_hint"] == "n-p"


def test_finished_job_is_forgotten(srv, cluster, sbatch, squeue):
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["states"] = {}                                      # 큐에 없다 = 끝났다
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["placement"]["node_hint"] == "n-a"


def test_squeue_failure_is_conservative_and_says_so(srv, cluster, sbatch, squeue):
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["fail"] = True
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["submitted"] and r2["placement"]["node_hint"] == "n-p"    # 모르면 센다
    assert any("squeue 조회 실패" in w for w in r2["availability_warnings"])
    adj = [e for e in _events() if e["event"] == "inflight_adjust"][-1]
    assert adj["squeue_ok"] is False and adj["demand"] == {"a6000": 1}


def test_ttl_expiry_forgets_old_submissions(srv, cluster, sbatch, squeue, monkeypatch):
    monkeypatch.setenv(inflight.TTL_ENV, "0.2")
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["states"] = {"4001": "PENDING"}
    time.sleep(0.3)
    r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r2["placement"]["node_hint"] == "n-a" and squeue["calls"] == []


def test_all_full_caused_by_inflight_is_explained(srv, cluster, sbatch, squeue):
    srv.submit_job(command="python a.py", gpu="any", gpus=1)
    squeue["states"] = {"4001": "PENDING"}
    assert srv.submit_job(command="python b.py", gpu="any", gpus=1)["placement"]["node_hint"] == "n-p"
    squeue["states"] = {"4001": "PENDING", "4002": "PENDING"}
    r3 = srv.submit_job(command="python c.py", gpu="any", gpus=1, failover_scope="asan")
    assert r3.get("all_full") and not r3.get("submitted")
    assert any("보정" in w for w in r3["availability_warnings"])
    full = [e for e in _events() if e["event"] == "all_full"][-1]
    assert full["inflight_demand"] == {"a6000": 1, "pro6000": 1}


def test_dry_run_rejected_and_failed_sbatch_never_record(srv, cluster, squeue, monkeypatch):
    srv.submit_job(command="python a.py", gpu="any", gpus=1, dry_run=True)
    srv.submit_job(command="python a.py", partition="a6000", gpus=1, dry_run=True)
    srv.submit_job(command="rm -rf /data/*", gpu="any", gpus=1)             # blast-radius 거부

    def bad(payload, rr):
        payload["error"], payload["error_kind"] = "sbatch: error: boom", "sbatch_error"
        return payload
    monkeypatch.setattr(srv, "_run_sbatch", bad)
    assert not srv.submit_job(command="python a.py", gpu="any", gpus=1).get("submitted")
    assert not srv.submit_job(command="python a.py", partition="a6000", gpus=1).get("submitted")
    assert not _ledger().exists()
    assert squeue["calls"] == []


def test_escape_path_records_by_policy_partition(srv, sbatch):
    """이스케이프 경로는 가용 현황이 없다 — 정책으로 파티션 → 타입을 되짚는다."""
    srv.submit_job(command="python a.py", partition="pro6000", gpus=1)    # 한 타입 → 남긴다
    srv.submit_job(command="python a.py", partition="local", gpus=1)      # 여러 타입 파티션 → 안 남긴다
    srv.submit_job(command="python a.py", partition="pro6000", gpus=0)    # CPU 잡 → 안 남긴다
    got = inflight.load()
    assert [(e["job_id"], e["gpu_type"], e["partition"], e["node_hint"]) for e in got] == \
        [("4001", "pro6000", "pro6000", None)]


def test_script_directives_win_over_the_decision(srv, cluster, sbatch, squeue):
    """스크립트의 --partition·--gres 가 이긴다(render) — 실제로 나간 값으로 남긴다."""
    script = "#!/bin/bash\n#SBATCH --partition=pro6000\n#SBATCH --gres=gpu:2\npython x.py\n"
    r = srv.submit_job(script=script, gpu="a6000", gpus=1)
    assert r["submitted"] and r["placement"]["partition"] == "a6000"      # 두뇌 결정은 a6000
    (e,) = inflight.load()
    assert (e["gpu_type"], e["partition"], e["gpus"], e["node_hint"]) == ("pro6000", "pro6000", 2, None)


def test_ledger_failure_never_breaks_submission(srv, cluster, sbatch, squeue, monkeypatch,
                                                tmp_path, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setenv(inflight.PATH_ENV, str(blocker / "sub" / "inflight.jsonl"))
    with caplog.at_level(logging.WARNING, logger="slurm_mcp.inflight"):
        r1 = srv.submit_job(command="python a.py", gpu="any", gpus=1)
        r2 = srv.submit_job(command="python b.py", gpu="any", gpus=1)
    assert r1["submitted"] and r2["submitted"]                 # 보정만 없을 뿐 제출은 된다
    assert any("장부" in r.getMessage() for r in caplog.records)
