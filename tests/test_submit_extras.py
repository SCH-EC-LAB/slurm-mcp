"""sbatch 확장 파라미터(dependency·array·script_path·script_args) 회귀 테스트.

원시 `sbatch` 로 새던 기능을 `submit_job` 이 직접 표현하게 한 변경이다. 클러스터는 건드리지
않는다 — 렌더러는 순수 함수이고, 서버 경로는 기존 서버 테스트처럼 `availability.collect`·
`_run_sbatch` 를 가짜로 바꾼다. 판정 로그는 conftest 의 autouse 픽스처가 tmp 로 격리한다.
"""
from __future__ import annotations

import json
import os

import pytest

from slurm_mcp import decisions, server, submit

HOME = "/home/tester"


def _lines(script: str) -> list[str]:
    return script.splitlines()


def _render(**kw) -> submit.RenderResult:
    kw.setdefault("time", "1:00:00")
    return submit.render(submit.SubmitSpec(**kw), HOME)


# ── 검증기 ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("v", [
    "afterok:123", "after:1+5", "afterany:1:2:3", "afternotok:12_3", "aftercorr:7",
    "afterburstbuffer:9", "singleton", "afterok:1,afterany:2", "afterok:1?afternotok:2",
    "afterok:1,singleton", "after:12_4+30",
])
def test_dependency_accepts(v):
    assert submit.validate_dependency(v) is None


@pytest.mark.parametrize("v", [
    "", "afterok", "afterok:", "singleton:1", "afterok:abc", "before:1", "afterok:1 ",
    "afterok:1,afterany:2?afterok:3",           # , 와 ? 혼용
    "afterok:1\n#SBATCH --gres=gpu:8",           # 줄바꿈으로 디렉티브 끼우기
    "afterok:1;rm", "afterok:1,", "afterok:-1", "AFTEROK:1",
])
def test_dependency_rejects(v):
    assert submit.validate_dependency(v)


@pytest.mark.parametrize("v,n", [
    ("0-9", 10), ("1,3,5", 3), ("0-99:2", 50), ("0-31%4", 32), ("7", 1),
    ("0-999", 1000), ("1-3,10-12:2", 5),
])
def test_array_accepts_and_counts(v, n):
    assert submit.validate_array(v) is None
    assert submit.array_task_count(v) == n


@pytest.mark.parametrize("v", [
    "", "0-", "-1", "a-b", "0-9%", "0-9%0", "9-0", "0-9:0", "0-1000",
    "0-600,0-600", "0-9\n#SBATCH --x", "0-9 ",
])
def test_array_rejects(v):
    assert submit.validate_array(v)


def test_array_limit_is_module_constant():
    assert submit.MAX_ARRAY_TASKS == 1000
    assert submit.validate_array(f"1-{submit.MAX_ARRAY_TASKS}") is None
    assert "상한" in submit.validate_array(f"0-{submit.MAX_ARRAY_TASKS}")


def test_script_args_validation():
    assert submit.validate_script_args(["a", "b c", "--lr=1e-3"]) is None
    assert submit.validate_script_args(["x"] * submit.MAX_SCRIPT_ARGS) is None
    assert submit.validate_script_args(["x"] * (submit.MAX_SCRIPT_ARGS + 1))
    assert submit.validate_script_args(["y" * (submit.MAX_SCRIPT_ARG_LEN + 1)])
    assert submit.validate_script_args(["a\nb"])
    assert submit.validate_script_args(["a\x00b"])
    assert submit.validate_script_args([1])
    assert submit.validate_script_args("abc")


# ── 렌더: 디렉티브 ───────────────────────────────────────────────────────────

def test_command_mode_injects_dependency_and_array():
    rr = _render(command="python t.py", dependency="afterok:12", array="0-3%2")
    lines = _lines(rr.script)
    assert "#SBATCH --dependency=afterok:12" in lines
    assert "#SBATCH --array=0-3%2" in lines
    assert rr.directives["dependency"] == "afterok:12" and rr.directives["array"] == "0-3%2"
    assert submit.resource_summary(rr)["array"] == "0-3%2"
    assert not rr.rejected


def test_unused_extras_leave_script_untouched():
    kw = dict(command="python t.py", partition="a6000", gpus=1, job_name="n")
    assert _render(**kw).script == _render(**kw, dependency=None, array=None).script
    summ = submit.resource_summary(_render(**kw))
    assert summ["dependency"] == "none" and summ["array"] == "none"


def test_script_mode_injects_when_absent():
    rr = _render(script="#!/bin/bash\n#SBATCH --time=1:00:00\npython t.py\n",
                 dependency="singleton", array="1,2")
    head = _lines(rr.script)[:submit.header_end_index(_lines(rr.script))]
    assert "#SBATCH --dependency=singleton" in head and "#SBATCH --array=1,2" in head


@pytest.mark.parametrize("line", [
    "#SBATCH --dependency=afterok:5", "#SBATCH --dependency afterok:5",
    "#SBATCH -d afterok:5", "#SBATCH -dafterok:5",
])
def test_script_dependency_same_value_kept_once(line):
    rr = _render(script=f"#!/bin/bash\n{line}\npython t.py\n", dependency="afterok:5")
    assert not rr.rejected
    assert sum("afterok:5" in ln for ln in _lines(rr.script)) == 1
    assert rr.directives["dependency"] == "afterok:5"


@pytest.mark.parametrize("line", ["#SBATCH --array=0-3", "#SBATCH -a 0-3", "#SBATCH -a0-3"])
def test_script_array_conflict_rejected(line):
    rr = _render(script=f"#!/bin/bash\n{line}\npython t.py\n", array="0-7")
    assert rr.rejected
    assert any("--array=0-3" in v.message for v in rr.violations)
    same = _render(script=f"#!/bin/bash\n{line}\npython t.py\n", array="0-3")
    assert not same.rejected
    assert sum("0-3" in ln for ln in _lines(same.script)) == 1


def test_script_directive_without_param_is_reported_not_rejected():
    rr = _render(script="#!/bin/bash\n#SBATCH --array=0-3\npython t.py\n")
    assert not rr.rejected and rr.directives["array"] == "0-3"


# ── 렌더: script_args 위치 ───────────────────────────────────────────────────

def _assert_args_after_all_sbatch(script: str, args_line: str) -> int:
    lines = _lines(script)
    at = lines.index(args_line)
    last = max(i for i, ln in enumerate(lines[:submit.header_end_index(lines)])
               if ln.startswith("#SBATCH"))
    assert at > last
    return at


def test_args_line_after_injected_and_user_sbatch_lines():
    # 사용자 #SBATCH 가 주입된 디렉티브(셔뱅 바로 뒤) **뒤에** 온다 — 그보다도 뒤여야 한다.
    script = "#!/bin/bash\n#SBATCH --gres=gpu:1\n# 주석\n\n#SBATCH --mem=8G\necho \"$1\"\n"
    rr = _render(script=script, script_args=["a b", "it's"], dependency="afterok:9")
    want = "set -- 'a b' 'it'\"'\"'s'"
    at = _assert_args_after_all_sbatch(rr.script, want)
    lines = _lines(rr.script)
    assert lines[at + 1] == 'echo "$1"'
    assert "#SBATCH --mem=8G" in lines[:at]
    assert rr.directives["script_args"] == "2"


def test_args_line_with_idle_watchdog_keeps_header_intact():
    from slurm_mcp.config import IdleReclaim
    spec = submit.SubmitSpec(script="#!/bin/bash\n#SBATCH --mem=8G\npython t.py \"$@\"\n",
                             script_args=["--epochs", "3"],
                             idle_reclaim=IdleReclaim(enabled=True, action="warn", minutes=30),
                             call_id="c", user="tester", log_path="/home/tester/l.jsonl")
    rr = submit.render(spec, HOME)
    lines = _lines(rr.script)
    at = _assert_args_after_all_sbatch(rr.script, "set -- --epochs 3")
    watch = next(i for i, ln in enumerate(lines) if ln.startswith("setsid nohup"))
    assert watch < at < lines.index('python t.py "$@"')
    # 배열 태스크면 감시자가 자기 태스크만 취소하도록 배열 id 를 넘긴다.
    assert '--array-job "${SLURM_ARRAY_JOB_ID:-}"' in lines[watch]
    assert '--array-task "${SLURM_ARRAY_TASK_ID:-}"' in lines[watch]


def test_dead_sbatch_after_body_warns():
    rr = _render(script="#!/bin/bash\necho hi\n#SBATCH --mem=8G\n", script_args=["x"])
    assert any("읽지 않습니다" in w for w in rr.warnings)


def test_args_line_only_with_args():
    rr = _render(script="#!/bin/bash\npython t.py\n", script_args=None)
    assert "set --" not in rr.script
    assert "set --" not in _render(script="#!/bin/bash\npython t.py\n", script_args=[]).script


# ── 위험 가드가 인자를 본다 ──────────────────────────────────────────────────

@pytest.mark.parametrize("arg", [
    "rm -rf /", "rm -rf /data/x", "CUDA_VISIBLE_DEVICES=1", "hello", "--out=/data/x",
    "rm -rf ~/", "shred /home/x",
])
def test_guard_sees_args_iff_it_sees_same_text_in_script(arg):
    """새 규칙을 만들지 않는다 — `set -- <인자>` 줄을 스크립트에 직접 적었을 때와 판정이 같아야 한다."""
    via_args = _render(script="#!/bin/bash\necho run\n", script_args=[arg])
    same_text = _render(script="#!/bin/bash\n" + submit.args_line([arg]) + "\necho run\n")
    assert via_args.rejected == same_text.rejected


def test_guard_catches_destructive_arg():
    assert _render(script="#!/bin/bash\necho\n", script_args=["rm -rf /data/x"]).rejected
    assert _render(script="#!/bin/bash\necho\n", script_args=["CUDA_VISIBLE_DEVICES=1"]).rejected
    assert not _render(script="#!/bin/bash\necho\n", script_args=["--lr", "1e-3"]).rejected


# ── script_path 읽기 ─────────────────────────────────────────────────────────

def test_read_script_file_ok(tmp_path, monkeypatch):
    f = tmp_path / "run.sh"
    f.write_text("#!/bin/bash\necho 한글\n", encoding="utf-8")
    link = tmp_path / "link.sh"
    link.symlink_to(f)
    real, text = submit.read_script_file(str(link))
    assert real == os.path.realpath(f) and "한글" in text
    monkeypatch.setenv("HOME", str(tmp_path))
    assert submit.read_script_file("~/run.sh")[0] == os.path.realpath(f)


def test_read_script_file_errors(tmp_path):
    with pytest.raises(ValueError, match="없습니다"):
        submit.read_script_file(str(tmp_path / "nope.sh"))
    with pytest.raises(ValueError, match="일반 파일"):
        submit.read_script_file(str(tmp_path))
    big = tmp_path / "big.sh"
    big.write_bytes(b"#" * (submit.MAX_SCRIPT_BYTES + 1))
    with pytest.raises(ValueError, match="상한"):
        submit.read_script_file(str(big))
    bad = tmp_path / "bad.sh"
    bad.write_bytes(b"#!/bin/bash\necho \xff\xfe\n")
    with pytest.raises(ValueError, match="UTF-8"):
        submit.read_script_file(str(bad))
    empty = tmp_path / "empty.sh"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="비어"):
        submit.read_script_file(str(empty))


# ── 서버 두 경로 ─────────────────────────────────────────────────────────────

def _events(logdir):
    p = logdir / "decisions.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def logdir(tmp_path, monkeypatch):
    d = tmp_path / "dec"
    monkeypatch.setenv("SLURM_MCP_DECISIONS_DIR", str(d))
    return d


@pytest.fixture
def cluster(monkeypatch, tmp_path):
    nodes = [{"node": "node-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1,
              "free": 1, "state": "idle", "confidence": "both", "ssh_occupied": False}]
    avail = {"nodes": nodes, "warnings": [],
             "gpu_types": {"a6000": {"partition": "a6000", "free": 1, "total": 1}}}
    monkeypatch.setattr(server.availability, "collect", lambda: dict(avail))
    monkeypatch.setattr(server, "HOME", str(tmp_path / "home"))


@pytest.fixture
def fake_sbatch(monkeypatch):
    seen = []

    def ok(payload, rr):
        seen.append(rr.script)
        payload.update(job_id="4242", submitted=True)
        return payload
    monkeypatch.setattr(server, "_run_sbatch", ok)
    return seen


@pytest.fixture
def script_file(tmp_path):
    f = tmp_path / "train.sh"
    f.write_text("#!/bin/bash\n#SBATCH --mem=4G\npython train.py \"$@\"\n", encoding="utf-8")
    return f


def _ok(r):
    assert "error" not in r, r
    return r


@pytest.mark.parametrize("path_kw", [{}, {"partition": "a6000"}], ids=["brain", "escape"])
def test_both_paths_render_directives_dry_run(cluster, script_file, path_kw):
    r = _ok(server.submit_job(script_path=str(script_file), script_args=["--lr", "1e-3"],
                              dependency="afterok:77", array="0-3%2", gpu="a6000", gpus=1,
                              dry_run=True, **path_kw))
    lines = _lines(r["script"])
    assert "#SBATCH --dependency=afterok:77" in lines and "#SBATCH --array=0-3%2" in lines
    assert "#SBATCH --mem=4G" in lines and 'python train.py "$@"' in lines
    _assert_args_after_all_sbatch(r["script"], "set -- --lr 1e-3")
    assert r["resources"]["dependency"] == "afterok:77"
    assert any("script_path" in w for w in r["warnings"])       # 상대경로 기준 경고


@pytest.mark.parametrize("path_kw", [{}, {"partition": "a6000"}], ids=["brain", "escape"])
def test_events_carry_extra_fields(cluster, fake_sbatch, logdir, script_file, path_kw):
    _ok(server.submit_job(script_path=str(script_file), script_args=["a"], dependency="singleton",
                          array="1-2", gpu="a6000", gpus=1, job_name="abx-x", **path_kw))
    ev = {e["event"]: e for e in _events(logdir)}
    for name in ("placement", "submitted"):
        e = ev[name]
        assert e["dependency"] == "singleton" and e["array"] == "1-2"
        assert e["script_path"] == os.path.realpath(script_file) and e["n_script_args"] == 1
    # 공유 사본에는 경로를 내보내지 않는다(화이트리스트 밖).
    assert "script_path" not in decisions.SHARED_FIELDS
    assert fake_sbatch and "set -- a" in fake_sbatch[0]


def test_events_extra_fields_none_when_unused(cluster, fake_sbatch, logdir):
    _ok(server.submit_job(command="hostname", gpu="a6000", gpus=1, job_name="abx-y"))
    for e in _events(logdir):
        if e["event"] in ("placement", "submitted"):
            assert (e["dependency"], e["array"], e["script_path"], e["n_script_args"]) == \
                (None, None, None, None)


@pytest.mark.parametrize("kw,frag", [
    (dict(command="hostname", script_args=["a"]), "script_args"),
    (dict(command="hostname", script_path="/x"), "함께 쓸 수 없습니다"),
    (dict(script="#!/bin/bash\n", script_path="/x"), "함께 쓸 수 없습니다"),
    (dict(command="hostname", dependency="afterok"), "dependency"),
    (dict(command="hostname", array="0-5000"), "상한"),
    (dict(script_path="/definitely/not/here.sh"), "없습니다"),
    (dict(script="#!/bin/bash\n", script_args=["a\nb"]), "줄바꿈"),
])
@pytest.mark.parametrize("path_kw", [{}, {"partition": "a6000"}], ids=["brain", "escape"])
def test_invalid_extras_error_and_never_submit(cluster, fake_sbatch, logdir, kw, frag, path_kw):
    r = server.submit_job(gpu="a6000", gpus=1, **kw, **path_kw)
    assert frag in r["error"]
    assert not fake_sbatch and not r.get("submitted")


def test_conflict_with_script_directive_is_rejected_on_server(cluster, fake_sbatch):
    r = server.submit_job(script="#!/bin/bash\n#SBATCH --dependency=afterok:1\necho\n",
                          dependency="afterok:2", gpu="a6000", gpus=1)
    assert r["rejected"] and "error" in r and not fake_sbatch


def test_script_path_content_goes_through_guard(cluster, fake_sbatch, tmp_path):
    f = tmp_path / "bad.sh"
    f.write_text("#!/bin/bash\nrm -rf /data/shared\n", encoding="utf-8")
    r = server.submit_job(script_path=str(f), gpu="a6000", gpus=1)
    assert r["rejected"] and not fake_sbatch


def test_script_path_is_placement_key_input(cluster, fake_sbatch, script_file):
    """dry_run 승인 뒤 파일 내용이 바뀌어도 키가 달라진다(내용 해시에 들어간다)."""
    _ok(server.submit_job(script_path=str(script_file), gpu="a6000", gpus=1, dry_run=True))
    k1 = next(reversed(server._PLACEMENT_CACHE))
    script_file.write_text("#!/bin/bash\necho changed\n", encoding="utf-8")
    _ok(server.submit_job(script_path=str(script_file), gpu="a6000", gpus=1, dry_run=True))
    assert next(reversed(server._PLACEMENT_CACHE)) != k1
