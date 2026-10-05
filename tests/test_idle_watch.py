"""유휴 반납 감시자(`idle_watch.py`) 단위 테스트 — 클러스터·GPU 없이 전부 돈다.

감시자는 노드에서 **패키지 없이 파일 하나로** 돌기 때문에 stdlib 만 쓰고 화이트리스트
사본을 들고 다닌다. 여기서 그 사본이 본체와 같은지, 그리고 「불확실하면 살려둔다」는
방향이 실제로 지켜지는지를 못박는다.

외부 의존(명령 실행·시계·경로)은 전부 `main(...)` 의 키워드로 주입한다.
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

from slurm_mcp import decisions, idle_watch as iw

A6000_CGROUP = "0::/system.slice/slurmstepd.scope/job_1409/step_batch/user/task_0\n"
PRO6000_CGROUP = "0::/system.slice/gpu-local-02_slurmstepd.scope/job_1386/step_batch/user/task_0\n"

UUID_A = "GPU-a3bc0c01-7f8d-ba63-2568-00183005f8e4"
UUID_B = "GPU-bbbbbbbb-7f8d-ba63-2568-00183005f8e4"


def _cfg(**kw) -> iw.WatchConfig:
    base = dict(job="1409", call_id="c1", user="tester", job_name="j",
                minutes=2, util_thr=5.0, cpu_thr_s=2.0, every=60, grace=120,
                action="warn", log="/dev/null", shared=None, dry_run=False)
    base.update(kw)
    return iw.WatchConfig(**base)


# ── cgroup 경로 파싱 ─────────────────────────────────────────────────────────

def test_finds_job_cgroup_on_both_scope_names():
    """스코프 이름은 노드마다 다르다 — 경로를 박지 않고 구성요소로 찾는다(실측 2종)."""
    d, jid = iw.find_job_cgroup(A6000_CGROUP, "/sys/fs/cgroup")
    assert jid == "1409"
    assert str(d) == "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_1409"

    d2, jid2 = iw.find_job_cgroup(PRO6000_CGROUP, "/sys/fs/cgroup")
    assert jid2 == "1386"
    assert str(d2) == "/sys/fs/cgroup/system.slice/gpu-local-02_slurmstepd.scope/job_1386"


def test_no_job_cgroup_returns_none():
    assert iw.find_job_cgroup("0::/user.slice/user-1000.slice/session-3.scope") is None
    assert iw.find_job_cgroup("") is None
    assert iw.find_job_cgroup("쓰레기") is None


def test_cgroup_v1_multiline_is_handled():
    text = "12:cpuset:/system.slice/slurmstepd.scope/job_77/step_batch\n1:name=systemd:/init.scope\n"
    d, jid = iw.find_job_cgroup(text)
    assert jid == "77" and str(d).endswith("/slurmstepd.scope/job_77")


# ── nvidia-smi 파싱 ──────────────────────────────────────────────────────────

def test_parse_compute_apps_nounits_format():
    text = f"3543167, {UUID_A}, 7164\n12, {UUID_B}, 88000\n"
    assert iw.parse_compute_apps(text) == [(3543167, UUID_A, 7164.0), (12, UUID_B, 88000.0)]


def test_parse_compute_apps_keeps_process_with_unknown_memory():
    """메모리가 [N/A] 라고 프로세스를 버리면 「GPU 프로세스 없음」= 유휴로 뒤집힌다."""
    rows = iw.parse_compute_apps(f"7, {UUID_A}, [N/A]\n\nnot a row\n")
    assert rows == [(7, UUID_A, 0.0)]


def test_parse_gpu_util_drops_unknown_values():
    out = iw.parse_gpu_util(f"{UUID_A}, 91\n{UUID_B}, [Not Supported]\n")
    assert out == {UUID_A: 91.0}          # 모르는 카드는 넣지 않는다(호출측이 '모름'으로 본다)


# ── PID → 잡 소속 ────────────────────────────────────────────────────────────

def _fake_proc(tmp_path, pid, cgroup_line):
    d = tmp_path / str(pid)
    d.mkdir()
    (d / "cgroup").write_text(cgroup_line, encoding="utf-8")
    return str(tmp_path)


def test_pid_in_job(tmp_path):
    root = _fake_proc(tmp_path, 100, A6000_CGROUP)
    _fake_proc(tmp_path, 200, "0::/system.slice/vllm.service\n")
    _fake_proc(tmp_path, 300, "0::/system.slice/slurmstepd.scope/job_14099/step_batch\n")
    assert iw.pid_in_job(100, "1409", root) is True
    assert iw.pid_in_job(200, "1409", root) is False      # 교수님 vLLM 같은 상주 프로세스
    assert iw.pid_in_job(300, "1409", root) is False      # job_14099 를 접두사로 오인하지 않는다
    assert iw.pid_in_job(999, "1409", root) is False      # 이미 죽은 PID


def test_pid_in_job_matches_leaf_cgroup(tmp_path):
    root = _fake_proc(tmp_path, 11, "0::/system.slice/slurmstepd.scope/job_5\n")
    assert iw.pid_in_job(11, "5", root) is True


# ── cpu.stat / 자기 소비 차감 ────────────────────────────────────────────────

def test_read_cpu_usage_s(tmp_path):
    (tmp_path / "cpu.stat").write_text("usage_usec 4020025955\nuser_usec 1\n", encoding="utf-8")
    assert iw.read_cpu_usage_s(tmp_path) == pytest.approx(4020.025955)
    assert iw.read_cpu_usage_s(tmp_path / "없음") is None


def test_cpu_delta_subtracts_watchdog_own_cpu():
    """감시자 자신(nvidia-smi 2회)의 CPU 를 빼지 않으면 영영 유휴 판정이 안 난다."""
    # cgroup 은 3.0초 늘었는데 그중 2.4초가 감시자 자신 → 잡이 쓴 건 0.6초
    assert iw.cpu_delta_s(103.0, 100.0, 12.4, 10.0) == pytest.approx(0.6)
    assert iw.cpu_delta_s(100.0, 100.0, 11.0, 10.0) == 0.0    # 음수는 0으로
    assert iw.cpu_delta_s(None, 100.0, 1.0, 1.0) is None      # 못 읽으면 판정 불가


# ── 표본 판정(조건 ①②) ──────────────────────────────────────────────────────

def _sample(tmp_path, *, apps, util, cpu_delta, cfg=None, missing=None):
    cfg = cfg or _cfg()
    root = tmp_path / "proc"
    root.mkdir(exist_ok=True)
    for (pid, _uuid, _mib) in apps:
        _fake_proc(root, pid, A6000_CGROUP)
    return iw.build_sample(ts=0.0, apps=apps, util=util, job_id="1409",
                           cpu_delta=cpu_delta, cfg=cfg, proc_root=str(root),
                           missing=missing)


def test_no_gpu_process_counts_as_gpu_idle(tmp_path):
    """카드를 잡아만 두고 아무것도 안 돌리는 잡 — 이게 반납 대상의 전형이다."""
    s = _sample(tmp_path, apps=[], util={UUID_A: 0.0}, cpu_delta=0.1)
    assert s.gpu_uuids == [] and s.gpu_idle and s.cpu_idle and s.is_idle
    assert iw.judge(s, _cfg()) is True


def test_util_above_threshold_is_not_idle(tmp_path):
    s = _sample(tmp_path, apps=[(100, UUID_A, 500.0)], util={UUID_A: 6.0}, cpu_delta=0.0)
    assert s.gpu_uuids == [UUID_A] and s.gpu_idle is False and iw.judge(s, _cfg()) is False


def test_util_at_threshold_is_idle(tmp_path):
    s = _sample(tmp_path, apps=[(100, UUID_A, 500.0)], util={UUID_A: 5.0}, cpu_delta=0.0)
    assert s.gpu_idle and s.is_idle and s.fb_mib == 500.0


def test_unknown_util_is_not_idle(tmp_path):
    """모르는 값은 유휴가 아니다 — 불확실은 항상 「살려둔다」 쪽으로 기운다."""
    s = _sample(tmp_path, apps=[(100, UUID_A, 500.0)], util={}, cpu_delta=0.0)
    assert s.gpu_idle is False and iw.judge(s, _cfg()) is False


def test_cpu_above_threshold_is_not_idle(tmp_path):
    s = _sample(tmp_path, apps=[], util={}, cpu_delta=2.1)
    assert s.cpu_idle is False and iw.judge(s, _cfg()) is False
    s2 = _sample(tmp_path, apps=[], util={}, cpu_delta=2.0)
    assert s2.cpu_idle is True and iw.judge(s2, _cfg()) is True


def test_unreadable_cpu_stat_marks_sample_missing(tmp_path):
    s = _sample(tmp_path, apps=[], util={}, cpu_delta=None)
    assert s.missing == "cpu_stat_unreadable" and s.is_idle is False
    assert iw.judge(s, _cfg()) is False


def test_other_users_gpu_process_is_ignored(tmp_path):
    """pro6000 의 nvidia-smi 는 교수님 vLLM 까지 보여준다 — 내 잡 것만 세야 한다."""
    root = tmp_path / "proc"
    root.mkdir()
    _fake_proc(root, 555, "0::/system.slice/vllm.service\n")
    s = iw.build_sample(ts=0.0, apps=[(555, UUID_B, 88000.0)], util={UUID_B: 97.0},
                        job_id="1409", cpu_delta=0.0, cfg=_cfg(), proc_root=str(root))
    assert s.gpu_uuids == [] and s.fb_mib == 0.0 and s.is_idle is True


# ── 연속 판정(조건 ③)·Tracker ───────────────────────────────────────────────

def _idle(tmp_path):
    return _sample(tmp_path, apps=[], util={}, cpu_delta=0.0)


def _busy(tmp_path):
    return _sample(tmp_path, apps=[], util={}, cpu_delta=99.0)


def _missing(tmp_path):
    return _sample(tmp_path, apps=[], util={}, cpu_delta=0.0, missing="nvidia_smi_failed")


def test_streak_resets_on_activity(tmp_path):
    cfg = _cfg()
    t = iw.Tracker(needed=3)
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_NONE
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_NONE
    assert t.update(_busy(tmp_path), cfg) == iw.ACT_NONE
    assert t.streak == 0
    for _ in range(2):
        assert t.update(_idle(tmp_path), cfg) == iw.ACT_NONE
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_IDLE
    assert t.samples == 6


def test_missing_sample_neither_counts_nor_resets(tmp_path):
    cfg = _cfg()
    t = iw.Tracker(needed=2)
    t.update(_idle(tmp_path), cfg)
    assert t.update(_missing(tmp_path), cfg) == iw.ACT_NONE
    assert t.streak == 1                       # 지우지도, 세지도 않았다
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_IDLE


def test_five_consecutive_missing_disables(tmp_path):
    cfg = _cfg()
    t = iw.Tracker(needed=99)
    for _ in range(iw.MISSING_LIMIT - 1):
        assert t.update(_missing(tmp_path), cfg) == iw.ACT_NONE
    assert t.update(_missing(tmp_path), cfg) == iw.ACT_DISABLE


def test_warn_fires_once_only(tmp_path):
    cfg = _cfg(action="warn")
    t = iw.Tracker(needed=1)
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_IDLE
    assert t.update(_idle(tmp_path), cfg) == iw.ACT_NONE   # 재경고 없음(소음 방지)


def test_samples_needed_rounds_up():
    assert iw.samples_needed(60, 60) == 60
    assert iw.samples_needed(1, 60) == 1
    assert iw.samples_needed(5, 30) == 10
    assert iw.samples_needed(1, 90) == 1       # 올림 — 모자란 시간으로 죽이지 않는다


# ── 이벤트 줄·공유 사본 ──────────────────────────────────────────────────────

def test_event_line_schema_matches_decisions():
    line = iw.event_line("idle_warn", job_id="7", action="warn")
    rec = json.loads(line)
    assert line.endswith("\n")
    assert set(rec) == {"ts", "event", "job_id", "action"}
    assert rec["ts"].endswith("+00:00")        # decisions 와 같은 형식(3.10 fromisoformat 가능)


def test_shared_whitelist_is_a_copy_of_decisions():
    """🔴 감시자는 import 를 못 해 사본을 들고 다닌다 — 어긋나면 여기서 잡는다."""
    assert iw.SHARED_FIELDS == decisions.SHARED_FIELDS
    for f in decisions.IDLE_SHARED_FIELDS:
        assert f in iw.SHARED_FIELDS


def test_shared_line_filters_non_whitelisted_fields():
    rec = iw.event_record("idle_cancel", user="tester", job_id="7", idle_minutes=60,
                          policy={"minutes": 60}, hit="/data/mine/secret", reason="문장")
    out = json.loads(iw.shared_line(rec))
    assert out["idle_minutes"] == 60 and out["job_id"] == "7"
    assert "policy" not in out and "hit" not in out and "reason" not in out


def test_write_line_appends_and_reports_failure(tmp_path, capsys):
    path = tmp_path / "d" / "decisions.jsonl"
    assert iw.write_line(path, "a\n") and iw.write_line(path, "b\n")
    assert path.read_text(encoding="utf-8") == "a\nb\n"
    assert oct(path.stat().st_mode & 0o777) == "0o600"

    blocker = tmp_path / "blocked"
    blocker.write_text("not a dir")
    assert iw.write_line(blocker / "x.jsonl", "c\n") is False   # 예외를 올리지 않는다
    assert "실패" in capsys.readouterr().err                     # 조용히 넘어가지도 않는다


# ── main() 통합(주입한 run/sleep 으로) ───────────────────────────────────────

class _Proc:
    def __init__(self, out="", rc=0):
        self.stdout, self.returncode, self.stderr = out, rc, ""


def _runner(calls, *, apps="", util="", fail=False):
    def run(argv, **kw):
        calls.append(argv[0] if argv[0] != iw.NVIDIA_SMI else argv[1])
        if argv[0] == iw.NVIDIA_SMI:
            if fail:
                return _Proc(rc=9)
            return _Proc(apps if "compute-apps" in argv[1] else util)
        return _Proc()
    return run


def _argv(tmp_path, job="1409", **over):
    args = {"--job": job, "--call-id": "c1", "--user": "tester", "--job-name": "train",
            "--minutes": "2", "--util-thr": "5", "--cpu-thr": "2", "--every": "60",
            "--grace": "120", "--action": "warn", "--log": str(tmp_path / "decisions.jsonl")}
    args.update(over)
    out = []
    for k, v in args.items():
        out += [k, str(v)]
    return out


def _cgroup_tree(tmp_path, job="1409", usage_usec=1_000_000, scope="slurmstepd.scope",
                 user_pids=(), slurm_pids=(9001,)):
    """가짜 `/sys/fs/cgroup` + 잡 cgroup(실측 구조). `cpu.stat` 은 고정(= CPU 정지)."""
    d = tmp_path / "cg" / "system.slice" / scope / f"job_{job}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cpu.stat").write_text(f"usage_usec {usage_usec}\n", encoding="utf-8")
    user = d / "step_batch" / "user" / "task_0"
    user.mkdir(parents=True, exist_ok=True)
    (user / "cgroup.procs").write_text("".join(f"{p}\n" for p in user_pids), encoding="utf-8")
    slurm = d / "step_batch" / "slurm"
    slurm.mkdir(parents=True, exist_ok=True)
    (slurm / "cgroup.procs").write_text("".join(f"{p}\n" for p in slurm_pids), encoding="utf-8")
    return tmp_path / "cg"


def _events(path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_main_without_job_cgroup_disables_and_returns_zero(tmp_path, capsys):
    """어느 cgroup 을 보는지 모르면 **추측하지 않고** 끈다(남의 잡을 죽일 수 있다)."""
    proc = tmp_path / "self_cgroup"
    proc.write_text("0::/user.slice/user-1000.slice\n", encoding="utf-8")
    log = tmp_path / "decisions.jsonl"
    rc = iw.main(_argv(tmp_path), run=_runner([]), sleep=lambda s: None,
                 proc_cgroup_path=str(proc), cgroup_root=str(tmp_path / "cg"))
    assert rc == 0
    ev = _events(log)
    assert [e["event"] for e in ev] == ["idle_watch_disabled"]
    assert ev[0]["idle_reason"] == "no_cgroup" and ev[0]["path"] == "watchdog"
    assert ev[0]["job_id"] == "1409" and ev[0]["call_id"] == "c1"


def test_main_records_start_once_with_job_and_policy(tmp_path):
    """부착 기록(0.4.4): 잡 cgroup 을 찾으면 표본보다 먼저 한 줄 — 경고가 없어도 「붙었다」가 남는다."""
    shared = tmp_path / "shared" / "tester.jsonl"
    rc, calls = _run_main(tmp_path, action="warn", samples=1, shared=shared)
    assert rc == 0
    ev = _events(tmp_path / "decisions.jsonl")
    assert [e["event"] for e in ev] == ["idle_watch_started"]
    e = ev[0]
    assert e["job_id"] == "1409" and e["call_id"] == "c1" and e["path"] == "watchdog"
    assert e["samples"] == 0 and e["idle_minutes"] == 2 and e["action"] == "warn"
    assert e["policy"] == {"minutes": 2, "util_thr": 5.0, "cpu_thr_s": 2.0, "every": 60, "grace": 120}
    rows = _events(shared)                                    # 공유 사본에도 — 남의 계정 커버리지를 세는 근거
    assert [r["event"] for r in rows] == ["idle_watch_started"] and rows[0]["job_id"] == "1409"
    assert "policy" not in rows[0]


def test_main_without_cgroup_does_not_record_start(tmp_path):
    proc = tmp_path / "self_cgroup"
    proc.write_text("0::/user.slice/user-1000.slice\n", encoding="utf-8")
    iw.main(_argv(tmp_path), run=_runner([]), sleep=lambda s: None,
            proc_cgroup_path=str(proc), cgroup_root=str(tmp_path / "cg"))
    assert [e["event"] for e in _events(tmp_path / "decisions.jsonl")] == ["idle_watch_disabled"]


def test_main_job_id_mismatch_disables(tmp_path):
    proc = tmp_path / "self_cgroup"
    proc.write_text("0::/system.slice/slurmstepd.scope/job_999/step_batch\n", encoding="utf-8")
    iw.main(_argv(tmp_path), run=_runner([]), sleep=lambda s: None,
            proc_cgroup_path=str(proc), cgroup_root=str(_cgroup_tree(tmp_path)))
    ev = _events(tmp_path / "decisions.jsonl")
    assert ev[0]["event"] == "idle_watch_disabled" and ev[0]["idle_reason"] == "no_cgroup"


def _run_main(tmp_path, *, action="warn", samples=3, calls=None, shared=None,
              apps="", util="", fail=False, out=None, user_pids=(), signals=None):
    proc = tmp_path / "self_cgroup"
    proc.write_text("0::/system.slice/slurmstepd.scope/job_1409/step_batch/user/task_0\n",
                    encoding="utf-8")
    root = _cgroup_tree(tmp_path, user_pids=user_pids)
    calls = [] if calls is None else calls
    argv = _argv(tmp_path, **{"--action": action})
    if shared:
        argv += ["--shared", str(shared)]
    signals = [] if signals is None else signals
    rc = iw.main(argv, run=_runner(calls, apps=apps, util=util, fail=fail),
                 sleep=lambda s: calls.append(f"sleep:{s}"), now=lambda: 0.0,
                 cpu_self=lambda: 0.0,
                 kill=lambda pid, sig: calls.append(f"kill:{pid}:{int(sig)}"),
                 setsignal=lambda sig, handler: (signals.append((int(sig), handler)),
                                                calls.append(f"sigign:{int(sig)}")),
                 proc_cgroup_path=str(proc), cgroup_root=str(root),
                 proc_root=str(tmp_path / "proc"), out=out, max_samples=samples)
    return rc, calls


def test_main_warns_after_streak_and_keeps_watching(tmp_path, capsys):
    """minutes=2·every=60 → 표본 2개 연속이면 경고. 그 뒤로는 재경고하지 않는다."""
    rc, calls = _run_main(tmp_path, action="warn", samples=4)
    assert rc == 0
    ev = _events(tmp_path / "decisions.jsonl")
    assert [e["event"] for e in ev] == ["idle_watch_started", "idle_warn"]   # 4표본이어도 경고는 한 번만
    e = ev[1]
    assert e["idle_minutes"] == 2 and e["samples"] == 2 and e["action"] == "warn"
    assert e["gpu_uuids"] == [] and e["util_last"] is None and e["fb_mib"] == 0
    assert e["cpu_delta_s_last"] == 0.0 and e["path"] == "watchdog"
    assert e["policy"] == {"minutes": 2, "util_thr": 5.0, "cpu_thr_s": 2.0,
                           "every": 60, "grace": 120}
    warn = capsys.readouterr().out
    assert "2분 동안 GPU·CPU 모두 유휴" in warn and "idle_reclaim=False" in warn
    assert "scancel" not in warn                              # warn 정책은 예고하지 않는다
    assert "scancel" not in calls                             # 실제로도 부르지 않는다


def test_main_cancel_order_event_then_term_then_grace_then_scancel(tmp_path, capsys):
    """이벤트 → 사용자 PID 에 TERM → grace → `scancel <job>`(기본 SIGKILL).

    🔴 `scancel --signal=TERM <job>` 은 쓰지 않는다 — 기본값으로는 배치 스텝(셸과 그
    자식 = 실제 학습 프로세스)에 신호가 가지 않는다(`man scancel` 실측).
    """
    import signal as _sig

    rc, calls = _run_main(tmp_path, action="cancel", samples=5, user_pids=(4002, 4001))
    assert rc == 0
    ev = _events(tmp_path / "decisions.jsonl")
    # 죽이기 **전에** 기록한다 — scancel 뒤에는 남길 기회가 없다.
    assert [e["event"] for e in ev] == ["idle_watch_started", "idle_warn", "idle_cancel"]
    assert ev[2]["action"] == "cancel" and ev[2]["n_targets"] == 2
    tail = [c for c in calls
            if c.startswith(("kill:", "sigign:")) or c in ("scancel", "sleep:120")]
    # 신호 무시는 **kill 직전**에 건다(그 전에는 걸지 않는다 — 정상 종료 잡에 지연이 붙는다)
    assert tail[:3] == [f"sigign:{int(_sig.SIGTERM)}", f"sigign:{int(_sig.SIGINT)}",
                        f"sigign:{int(_sig.SIGHUP)}"]
    assert tail[3:] == [f"kill:4001:{int(_sig.SIGTERM)}", f"kill:4002:{int(_sig.SIGTERM)}",
                        "sleep:120", "scancel"]
    assert not any(c.startswith("--signal") for c in calls)
    assert "120초 뒤 scancel" in capsys.readouterr().out
    assert calls.count("sleep:60") == 2                       # 판정까지 표본 2개


def test_main_dry_run_records_but_does_not_scancel(tmp_path):
    # 겸사겸사 pro6000 쪽 스코프 이름(`<노드>_slurmstepd.scope`)으로도 main 이 도는지 본다.
    scope = "gpu-local-02_slurmstepd.scope"
    proc = tmp_path / "self_cgroup"
    proc.write_text(PRO6000_CGROUP.replace("1386", "1409"), encoding="utf-8")
    calls = []
    iw.main(_argv(tmp_path, **{"--action": "cancel"}) + ["--dry-run"],
            run=_runner(calls), sleep=lambda s: calls.append(f"sleep:{s}"),
            cpu_self=lambda: 0.0, proc_cgroup_path=str(proc),
            cgroup_root=str(_cgroup_tree(tmp_path, scope=scope)),
            proc_root=str(tmp_path / "proc"), max_samples=2)
    ev = _events(tmp_path / "decisions.jsonl")
    assert [e["event"] for e in ev] == ["idle_watch_started", "idle_warn", "idle_cancel"]
    assert all(e["dry_run"] is True for e in ev)
    assert "scancel" not in calls


def test_main_busy_gpu_never_warns(tmp_path):
    apps = f"100, {UUID_A}, 40000"
    procdir = tmp_path / "proc" / "100"
    procdir.mkdir(parents=True)
    (procdir / "cgroup").write_text(A6000_CGROUP, encoding="utf-8")
    _run_main(tmp_path, action="cancel", samples=6, apps=apps, util=f"{UUID_A}, 91")
    assert [e["event"] for e in _events(tmp_path / "decisions.jsonl")] == ["idle_watch_started"]


def test_main_disables_after_five_nvidia_smi_failures(tmp_path, capsys):
    rc, calls = _run_main(tmp_path, samples=9, fail=True)
    assert rc == 0
    ev = _events(tmp_path / "decisions.jsonl")
    assert [e["event"] for e in ev] == ["idle_watch_started", "idle_watch_disabled"]
    assert ev[1]["idle_reason"] == "nvidia_smi_failed" and ev[1]["samples"] == 5
    assert "감시를 끕니다" in capsys.readouterr().err


def test_main_writes_shared_copy_with_whitelist_only(tmp_path):
    shared = tmp_path / "shared" / "tester.jsonl"
    _run_main(tmp_path, action="warn", samples=2, shared=shared)
    rows = _events(shared)
    assert [r["event"] for r in rows] == ["idle_watch_started", "idle_warn"]
    assert all("policy" not in r for r in rows)               # 화이트리스트 밖은 나가지 않는다
    assert rows[1]["user"] == "tester" and rows[1]["idle_minutes"] == 2
    assert oct(shared.stat().st_mode & 0o777) == "0o644"      # 수집자가 읽어야 한다


def test_main_stops_quietly_when_job_cgroup_disappears(tmp_path):
    """잡이 끝나면 cgroup 이 사라진다 — 조용히 물러난다(별도 종료 조건을 두지 않는다)."""
    proc = tmp_path / "self_cgroup"
    proc.write_text(A6000_CGROUP, encoding="utf-8")
    root = _cgroup_tree(tmp_path)
    job_dir = root / "system.slice" / "slurmstepd.scope" / "job_1409"

    def sleep(_s):
        shutil.rmtree(job_dir)

    rc = iw.main(_argv(tmp_path), run=_runner([]), sleep=sleep, cpu_self=lambda: 0.0,
                 proc_cgroup_path=str(proc), cgroup_root=str(root), max_samples=5)
    assert rc == 0
    assert [e["event"] for e in _events(tmp_path / "decisions.jsonl")] == ["idle_watch_started"]


def test_shared_copy_stays_readable_under_a_strict_umask(tmp_path):
    """🔴 umask 077 계정이 공유 사본을 **처음** 만들면 0600 이 된다 — 그러면 수집자가 못 읽는다.

    `os.open` 의 mode 는 생성 시점에 umask 를 통과하므로, 만든 뒤 한 번 맞춰 줘야 한다.
    """
    shared = tmp_path / "shared" / "tester.jsonl"
    old = os.umask(0o077)
    try:
        _run_main(tmp_path, action="warn", samples=2, shared=shared)
    finally:
        os.umask(old)
    assert oct(shared.stat().st_mode & 0o777) == "0o644"


def test_shared_dir_mode_is_left_to_the_site(tmp_path):
    """공유 디렉토리는 사이트가 만든다 — 감시자가 모드를 바꾸지 않는다."""
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir(mode=0o755)
    before = oct(shared_dir.stat().st_mode & 0o777)
    _run_main(tmp_path, action="warn", samples=2, shared=shared_dir / "tester.jsonl")
    assert oct(shared_dir.stat().st_mode & 0o777) == before


# ── 취소 대상 PID 고르기 (cgroup user 하위) ──────────────────────────────────

def _procs(path, pids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{p}\n" for p in pids), encoding="utf-8")


def _comm(proc_root, pid, name):
    d = proc_root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "comm").write_text(name + "\n", encoding="utf-8")


def test_job_user_pids_only_takes_the_user_subtree(tmp_path):
    """실측 구조: `step_batch/user/task_0` = 사용자 PID, `step_batch/slurm` = stepd 헬퍼."""
    job = tmp_path / "job_1410"
    _procs(job / "step_batch" / "user" / "task_0" / "cgroup.procs", [4001, 4002])
    _procs(job / "step_batch" / "slurm" / "cgroup.procs", [9001])       # 건드리지 않는다
    proc = tmp_path / "proc"
    for pid in (4001, 4002, 9001):
        _comm(proc, pid, "python3")
    assert iw.job_user_pids(job, str(proc), self_pid=1) == [4001, 4002]


def test_job_user_pids_skips_batch_shell_and_self(tmp_path):
    """배치 셸(`slurm_script`)을 죽이면 잡이 즉시 끝나 유예가 사라진다 — 남긴다."""
    job = tmp_path / "job_1410"
    _procs(job / "step_batch" / "user" / "task_0" / "cgroup.procs", [4000, 4001, 4002])
    proc = tmp_path / "proc"
    _comm(proc, 4000, "slurm_script")       # 배치 셸
    _comm(proc, 4001, "python3")            # 사용자 학습 프로세스
    _comm(proc, 4002, "python3")            # 감시자 자신
    assert iw.job_user_pids(job, str(proc), self_pid=4002) == [4001]


def test_job_user_pids_handles_multiple_tasks_and_missing_tree(tmp_path):
    job = tmp_path / "job_1410"
    _procs(job / "step_batch" / "user" / "task_0" / "cgroup.procs", [11, 12])
    _procs(job / "step_batch" / "user" / "task_1" / "cgroup.procs", [12, 13])   # 중복 제거
    assert iw.job_user_pids(job, str(tmp_path / "없음"), self_pid=1) == [11, 12, 13]
    assert iw.job_user_pids(tmp_path / "없는잡", str(tmp_path), self_pid=1) == []


def test_normal_loop_does_not_touch_signal_handlers(tmp_path):
    """🔴 시작 시점에 걸면 **정상 종료하는 잡**까지 KillWait(기본 30초) 동안 COMPLETING 에 묶인다.

    감시만 하는 동안에는 잡의 TERM 을 그대로 받아 죽는 게 맞다.
    """
    signals = []
    _run_main(tmp_path, action="warn", samples=4, signals=signals)     # 경고까지 갔다
    assert signals == []
    _run_main(tmp_path, action="cancel", samples=1, signals=signals)   # 판정 전 표본만
    assert signals == []


def test_cancel_path_ignores_job_termination_signals(tmp_path):
    """반납에 들어가는 순간부터는 자기 잡의 TERM 을 살아남아야 유예 뒤 scancel 을 부른다."""
    import signal as _sig

    signals = []
    _run_main(tmp_path, action="cancel", samples=3, user_pids=(4001,), signals=signals)
    assert dict(signals) == {int(_sig.SIGTERM): _sig.SIG_IGN,
                             int(_sig.SIGINT): _sig.SIG_IGN,
                             int(_sig.SIGHUP): _sig.SIG_IGN}


def test_cancel_tolerates_dead_and_foreign_pids(tmp_path, capsys):
    """이미 끝났거나(ProcessLookupError) 남의 것(PermissionError)이어도 계속 진행한다."""
    calls = []

    def kill(pid, _sig):
        if pid == 1:
            raise ProcessLookupError()
        if pid == 2:
            raise PermissionError()
        calls.append(f"kill:{pid}")

    def run(argv, **kw):
        calls.append(argv[0])
        return _Proc()

    iw._cancel(_cfg(action="cancel", job="1409"), [1, 2, 3], run=run,
               sleep=lambda s: calls.append(f"sleep:{s}"), kill=kill,
               setsignal=lambda sig, handler: calls.append("sigign"), err=None)
    assert calls == ["sigign", "sigign", "sigign", "kill:3", "sleep:120", "scancel"]
    err = capsys.readouterr().err
    assert "TERM 전송 1건" in err and "이미 종료 1" in err and "권한 거부 1" in err


def test_dry_run_cancel_sends_nothing(tmp_path, capsys):
    calls = []
    iw._cancel(_cfg(action="cancel", dry_run=True), [10, 11],
               run=lambda *a, **kw: calls.append("scancel"),
               sleep=lambda s: calls.append("sleep"),
               kill=lambda p, s: calls.append("kill"),
               setsignal=lambda sig, handler: calls.append("sigign"), err=None)
    assert calls == [] and "dry-run" in capsys.readouterr().err


# ── 배열 잡: 자기 태스크만 취소 ──────────────────────────────────────────────

def test_cancel_target_is_task_scoped_for_arrays(tmp_path):
    """🔴 배열 태스크 하나는 SLURM_JOB_ID 가 배열 잡 id 와 같다 — `scancel <그 id>` 는 배열 전체다."""
    plain = iw.parse_args(_argv(tmp_path))
    assert plain.cancel_target() == "1409"
    blank = iw.parse_args(_argv(tmp_path) + ["--array-job", "", "--array-task", ""])
    assert blank.cancel_target() == "1409"                     # 배열 아님 = 빈 문자열
    task = iw.parse_args(_argv(tmp_path) + ["--array-job", "1409", "--array-task", "3"])
    assert task.cancel_target() == "1409_3"


def test_main_cancel_array_task_scancels_only_that_task(tmp_path):
    proc = tmp_path / "self_cgroup"
    proc.write_text(A6000_CGROUP, encoding="utf-8")
    scancels = []

    def run(argv, **kw):
        if argv[0] == iw.NVIDIA_SMI:
            return _Proc("")
        scancels.append(list(argv))
        return _Proc()

    iw.main(_argv(tmp_path, **{"--action": "cancel"}) + ["--array-job", "1409", "--array-task", "3"],
            run=run, sleep=lambda s: None, now=lambda: 0.0, cpu_self=lambda: 0.0,
            kill=lambda pid, sig: None, setsignal=lambda sig, h: None,
            proc_cgroup_path=str(proc), cgroup_root=str(_cgroup_tree(tmp_path)),
            proc_root=str(tmp_path / "proc"), max_samples=3)
    assert scancels == [["scancel", "1409_3"]]
