"""유휴 반납 감시자 **주입**(submit.render) 회귀 테스트.

가장 중요한 불변식 하나: 감시자 기동 줄은 주석이 아니라 **명령**이라, 사용자의 `#SBATCH`
보다 앞에 들어가면 sbatch 가 그 뒤 디렉티브를 통째로 무시한다(--time·--gres 가 조용히
사라진다). 그래서 「주입 줄 앞에는 비주석 줄이 하나도 없다」를 못박는다.
"""
from __future__ import annotations

import logging

from slurm_mcp import submit
from slurm_mcp.config import IdleReclaim

HOME = "/home/tester"
IR = IdleReclaim(enabled=True, action="cancel", minutes=45, util_thr=5.0,
                 cpu_thr_s=2.0, check_every_s=60, grace_s=120)


def _spec(**kw):
    base = dict(idle_reclaim=IR, call_id="call123", user="tester",
                log_path="/home/tester/.slurm-mcp/decisions.jsonl")
    base.update(kw)
    return submit.SubmitSpec(**base)


def _watch_line(script: str) -> str:
    hits = [ln for ln in script.splitlines() if "idle_watch.py" in ln and ln.startswith("setsid")]
    assert len(hits) == 1, script
    return hits[0]


def _lines(script: str) -> list:
    return script.splitlines()


# ── header_end_index ─────────────────────────────────────────────────────────

def test_header_end_index_boundaries():
    assert submit.header_end_index([]) == 0
    assert submit.header_end_index(["#!/bin/bash"]) == 1
    assert submit.header_end_index(["#!/bin/bash", "#SBATCH -t 1", "", "# 주석", "echo hi"]) == 4
    assert submit.header_end_index(["echo hi"]) == 0            # shebang 이 없는 본문
    assert submit.header_end_index(["#!/bin/bash", "#SBATCH -t 1"]) == 2   # 주석만 있는 스크립트
    # 들여쓴 명령도 명령이다(sbatch 는 거기서 디렉티브 읽기를 멈춘다)
    assert submit.header_end_index(["#!/bin/bash", "  srun x", "#SBATCH -t 1"]) == 1


# ── 주입 위치 ────────────────────────────────────────────────────────────────

def test_command_mode_injects_between_header_and_command():
    rr = submit.render(_spec(command="python train.py", partition="a6000", gpus=1,
                             time="1:00:00", job_name="run1"), HOME)
    assert not rr.rejected
    lines = _lines(rr.script)
    w = lines.index(_watch_line(rr.script))
    assert lines[w + 1] == "python train.py"
    assert all(not ln.startswith("#SBATCH") for ln in lines[w:])


def test_script_mode_keeps_every_user_sbatch_above_the_watchdog():
    """🔴 shebang 바로 뒤에 넣으면 아래 `#SBATCH` 가 전부 무시된다 — 그래서 헤더 끝에 넣는다."""
    user = ("#!/bin/bash\n"
            "#SBATCH --time=08:00:00\n"
            "#SBATCH --mem=32G\n"
            "\n"
            "# 사용자 주석\n"
            "srun python big_train.py\n")
    rr = submit.render(_spec(script=user, partition="a6000", gpus=1), HOME)
    assert not rr.rejected
    lines = _lines(rr.script)
    w = lines.index(_watch_line(rr.script))
    sbatch_idx = [i for i, ln in enumerate(lines) if ln.startswith("#SBATCH")]
    assert sbatch_idx and max(sbatch_idx) < w      # 디렉티브가 전부 위에 남았다
    assert lines[w + 1] == "srun python big_train.py"
    # 주입 줄 앞에는 비주석·비공백 줄이 하나도 없다(= sbatch 가 여기서야 읽기를 멈춘다)
    assert all(ln.strip() == "" or ln.strip().startswith("#") for ln in lines[:w])
    assert "#SBATCH --time=08:00:00" in rr.script and "#SBATCH --mem=32G" in rr.script


def test_no_injection_when_policy_absent():
    plain = submit.render(submit.SubmitSpec(command="python t.py", time="1:00:00"), HOME)
    assert "idle_watch.py" not in plain.script
    assert "idle_reclaim" not in plain.directives
    assert submit.resource_summary(plain)["idle_reclaim"] == "off"


def test_injection_is_the_only_difference():
    kw = dict(command="python t.py", time="1:00:00", partition="a6000", gpus=1, job_name="n")
    before = submit.render(submit.SubmitSpec(**kw), HOME).script
    after = submit.render(_spec(**kw), HOME).script
    added = [ln for ln in _lines(after) if ln not in _lines(before)]
    assert len(added) == 2 and added[0].startswith("# slurm-mcp idle-reclaim")


# ── 인자 조립 ────────────────────────────────────────────────────────────────

def test_arguments_are_shell_quoted():
    rr = submit.render(_spec(command="python t.py", time="1:00:00",
                             job_name="my run; echo x"), HOME)
    line = _watch_line(rr.script)
    assert "--job-name 'my run; echo x'" in line
    assert '--job "$SLURM_JOB_ID"' in line          # 이건 확장돼야 하므로 따옴표만
    assert '"$HOME/.slurm-mcp/bin/idle_watch.py"' in line
    # 🔴 인터프리터는 절대경로로 고정한다 — 잡은 제출자 환경을 상속하므로(`--export=ALL`)
    #    맨 `python3` 는 conda/venv 파이썬으로 잡힐 수 있다.
    assert line.startswith(f"setsid nohup {submit.WATCHDOG_PYTHON} ")
    assert submit.WATCHDOG_PYTHON == "/usr/bin/python3"
    assert line.endswith("2>/dev/null &")           # stdout 은 잡 로그로 남긴다


def test_policy_values_land_on_the_command_line():
    rr = submit.render(_spec(command="python t.py", time="1:00:00"), HOME)
    line = _watch_line(rr.script)
    for frag in ("--minutes 45", "--util-thr 5", "--cpu-thr 2", "--every 60",
                 "--grace 120", "--action cancel", "--call-id call123", "--user tester",
                 "--log /home/tester/.slurm-mcp/decisions.jsonl"):
        assert frag in line, frag
    assert "--shared" not in line                   # shared_path 가 없으면 넣지 않는다


def test_shared_path_is_optional():
    rr = submit.render(_spec(command="python t.py", time="1:00:00",
                             shared_path="/home/abx-seminar/decisions/tester.jsonl"), HOME)
    assert "--shared /home/abx-seminar/decisions/tester.jsonl" in _watch_line(rr.script)


def test_directives_and_summary_expose_the_policy():
    rr = submit.render(_spec(command="python t.py", time="1:00:00"), HOME)
    assert rr.directives["idle_reclaim"] == "cancel:45m"
    assert submit.resource_summary(rr)["idle_reclaim"] == "cancel:45m"


def test_script_mode_takes_job_name_from_directive():
    """script 가 직접 적은 이름이 회계에 남는 이름이다 — 감시자도 그걸 들고 가야 한다."""
    user = "#!/bin/bash\n#SBATCH --job-name=script-name\nsrun python t.py\n"
    rr = submit.render(_spec(script=user), HOME)
    assert "--job-name script-name" in _watch_line(rr.script)


# ── 안전 검사와의 상호작용 ───────────────────────────────────────────────────

def test_injected_block_trips_neither_destructive_nor_cvd_guard():
    """주입 블록은 렌더된 스크립트 전체 스캔을 지난다 — 우리가 넣은 줄이 거부되면 안 된다."""
    for kw in (dict(command="python t.py", time="1:00:00"),
               dict(script="#!/bin/bash\nsrun python t.py\n")):
        rr = submit.render(_spec(**kw), HOME)
        assert not rr.rejected, [v.message for v in rr.violations]
    assert not submit._CVD_SET.search(
        submit.render(_spec(command="echo hi", time="1:00:00"), HOME).script)


def test_user_destructive_command_is_still_rejected_with_injection():
    rr = submit.render(_spec(command="rm -rf /data/*", time="1:00:00"), HOME)
    assert rr.rejected      # 감시자를 넣는다고 데니리스트가 느슨해지지 않는다


# ── ensure_watchdog ──────────────────────────────────────────────────────────

def _sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ensure_watchdog_installs_identical_copy(tmp_path):
    dst = submit.ensure_watchdog(str(tmp_path))
    assert dst is not None and dst == tmp_path / submit.WATCHDOG_REL
    src = __import__("pathlib").Path(submit.__file__).parent / "idle_watch.py"
    assert _sha(dst) == _sha(src)
    assert oct(dst.stat().st_mode & 0o777) == "0o644"
    assert oct(dst.parent.stat().st_mode & 0o777) == "0o700"


def test_ensure_watchdog_does_not_rewrite_identical_file(tmp_path):
    """매 제출마다 홈(NFS)에 쓰지 않는다 — 내용 해시가 같으면 손대지 않는다."""
    first = submit.ensure_watchdog(str(tmp_path))
    ino = first.stat().st_ino
    second = submit.ensure_watchdog(str(tmp_path))
    assert second == first and second.stat().st_ino == ino   # os.replace 가 안 돌았다


def test_ensure_watchdog_replaces_stale_copy(tmp_path):
    dst = tmp_path / submit.WATCHDOG_REL
    dst.parent.mkdir(parents=True)
    dst.write_text("옛날 버전\n", encoding="utf-8")
    assert submit.ensure_watchdog(str(tmp_path)) == dst
    assert "idle_watch" in dst.read_text(encoding="utf-8")


def test_ensure_watchdog_failure_returns_none_and_warns(tmp_path, caplog):
    blocker = tmp_path / "blocked"
    blocker.write_text("파일이라 디렉토리를 못 만든다")
    with caplog.at_level(logging.WARNING):
        assert submit.ensure_watchdog(str(blocker)) is None      # 예외를 올리지 않는다
    assert any("감시자" in r.message or "감시자" in r.getMessage() for r in caplog.records)
