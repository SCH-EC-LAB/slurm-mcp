"""submit 렌더링 + blast-radius 데니리스트 테스트."""
from slurm_mcp import submit
from slurm_mcp.limits import RateLimited, SessionLimiter

HOME = "/home/tester"


def _spec(**kw):
    return submit.SubmitSpec(**kw)


def test_command_builds_script_with_defaults():
    rr = submit.render(_spec(command="python train.py", partition="a6000", gpus=1), HOME)
    assert not rr.rejected
    assert "#SBATCH --partition=a6000" in rr.script
    assert "#SBATCH --gres=gpu:1" in rr.script
    assert "python train.py" in rr.script
    # --time 미지정 → 기본 주입 + 경고
    assert "#SBATCH --time=" in rr.script
    assert any("time" in w for w in rr.warnings)
    # output 기본은 홈 아래
    assert rr.directives["output"].startswith(HOME)


def test_explicit_time_no_warning():
    rr = submit.render(_spec(command="echo hi", time="00:30:00", job_name="q"), HOME)
    assert "#SBATCH --time=00:30:00" in rr.script
    assert not any("time" in w for w in rr.warnings)


def test_reject_rm_rf_shared_root():
    rr = submit.render(_spec(command="rm -rf /data/*"), HOME)
    assert rr.rejected
    assert any("rm" in r.message.lower() or "파괴" in r.message for r in rr.violations)


def test_reject_rm_rf_home():
    rr = submit.render(_spec(command="rm -rf $HOME"), HOME)
    assert rr.rejected


def test_reject_forkbomb():
    rr = submit.render(_spec(command=":(){ :|:& };:"), HOME)
    assert rr.rejected


def test_benign_rm_local_not_rejected():
    # 상대경로 로컬 정리는 공유 루트를 안 건드리므로 통과해야 한다
    rr = submit.render(_spec(command="rm -f ./tmp_ckpt.bin && python train.py", time="1:00:00"), HOME)
    assert not rr.rejected


def test_output_to_data_warns_not_reject():
    rr = submit.render(_spec(command="python p.py", time="1:00:00",
                             output="/data/out/run-%j.out"), HOME)
    assert not rr.rejected
    warn_msgs = rr.warnings + [v.message for v in rr.violations if v.severity == "warn"]
    assert any("/data" in w for w in warn_msgs)


def test_user_script_gets_missing_directives_injected():
    user_script = "#!/bin/bash\nsrun python big_train.py --epochs 100\n"
    rr = submit.render(_spec(script=user_script), HOME)
    assert not rr.rejected
    assert "#SBATCH --time=" in rr.script       # 주입됨
    assert "#SBATCH --output=" in rr.script      # 주입됨
    assert "#SBATCH --chdir=" in rr.script       # 주입됨
    assert "big_train.py" in rr.script


def test_user_script_injects_job_name():
    # script 모드에서도 job_name 파라미터가 주어지면 주입된다
    user_script = "#!/bin/bash\npython train.py\n"
    rr = submit.render(_spec(script=user_script, job_name="my-paper-run"), HOME)
    assert "#SBATCH --job-name=my-paper-run" in rr.script
    assert rr.directives["job_name"] == "my-paper-run"

    # 스크립트에 이미 job-name 이 있으면 스크립트 값이 우선 (등호 및 공백 구분 모두 지원)
    user_script_with_name = "#!/bin/bash\n#SBATCH --job-name=script-defined\npython train.py\n"
    rr2 = submit.render(_spec(script=user_script_with_name, job_name="param-name"), HOME)
    assert "#SBATCH --job-name=script-defined" in rr2.script
    assert rr2.directives["job_name"] == "script-defined"

    user_script_space = "#!/bin/bash\n#SBATCH --job-name space-defined\npython train.py\n"
    rr3 = submit.render(_spec(script=user_script_space, job_name="param-name"), HOME)
    assert rr3.directives["job_name"] == "space-defined"

    user_script_short = "#!/bin/bash\n#SBATCH -J short-flag\npython train.py\n"
    rr4 = submit.render(_spec(script=user_script_short, job_name="param-name"), HOME)
    assert rr4.directives["job_name"] == "short-flag"


def test_user_script_keeps_own_directives():
    user_script = ("#!/bin/bash\n#SBATCH --time=08:00:00\n"
                   "#SBATCH --output=/home/tester/my.out\nsrun python t.py\n")
    rr = submit.render(_spec(script=user_script), HOME)
    assert "#SBATCH --time=08:00:00" in rr.script
    assert rr.script.count("#SBATCH --time=") == 1  # 중복 주입 안 함
    assert rr.directives["output"] == "/home/tester/my.out"


def test_prolog_rm_rejected():
    user_script = "#!/bin/bash\n#SBATCH --prolog=/tmp/x.sh rm -rf /data\nsrun echo hi\n"
    rr = submit.render(_spec(script=user_script), HOME)
    assert rr.rejected


def test_missing_command_and_script_rejected():
    rr = submit.render(_spec(), HOME)
    assert rr.rejected


def test_script_injects_partition_and_gres_from_placement():
    user_script = "#!/bin/bash\nsrun python big_train.py\n"
    rr = submit.render(_spec(script=user_script, partition="pro6000", gpus=2), HOME)
    assert not rr.rejected
    assert "#SBATCH --partition=pro6000" in rr.script
    assert "#SBATCH --gres=gpu:2" in rr.script
    assert "#SBATCH --nodes=1" in rr.script
    assert rr.directives["partition"] == "pro6000"
    assert rr.directives["gres"] == "gpu:2"
    assert rr.directives["nodes"] == "1"


def test_script_keeps_own_partition_and_warns_on_mismatch():
    user_script = "#!/bin/bash\n#SBATCH --partition=l40\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, partition="a6000"), HOME)
    assert rr.script.count("#SBATCH --partition=") == 1   # 중복 주입 안 함
    assert rr.directives["partition"] == "l40"            # 스크립트 값이 유효값
    assert any("l40" in w and "a6000" in w for w in rr.warnings)


def test_script_gres_mismatch_warns():
    user_script = "#!/bin/bash\n#SBATCH --gres=gpu:1\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, gpus=2), HOME)
    assert rr.script.count("#SBATCH --gres=") == 1
    assert rr.directives["gres"] == "gpu:1"
    assert any("gres" in w for w in rr.warnings)


def test_script_gres_typed_count_matches_no_warning():
    # 타입 포함 표기 'gpu:a6000:2' 의 count 2 가 배치 결정 2 와 일치 → 경고 없음
    user_script = "#!/bin/bash\n#SBATCH --gres=gpu:a6000:2\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, gpus=2), HOME)
    assert rr.directives["gres"] == "gpu:a6000:2"
    assert not any("gres" in w for w in rr.warnings)


def test_script_short_partition_not_double_injected():
    user_script = "#!/bin/bash\n#SBATCH -p a6000\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, partition="a6000"), HOME)
    # -p short form 감지 → --partition 을 새로 주입하면 안 됨
    assert "#SBATCH --partition=" not in rr.script
    assert rr.script.count("#SBATCH -p ") == 1
    assert rr.directives["partition"] == "a6000"
    assert not any("partition" in w for w in rr.warnings)


def test_script_explicit_nodes_respected():
    user_script = "#!/bin/bash\n#SBATCH --nodes=2\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, gpus=2), HOME)
    assert rr.script.count("#SBATCH --nodes=") == 1   # 존중, 주입 안 함
    assert "#SBATCH --nodes=2" in rr.script


def test_script_short_nodes_not_double_injected():
    # -N short form 감지 → --nodes=1 을 새로 주입하면 안 됨
    user_script = "#!/bin/bash\n#SBATCH -N 2\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, gpus=2), HOME)
    assert "#SBATCH --nodes=" not in rr.script
    assert rr.script.count("#SBATCH -N ") == 1


def test_command_branch_injects_nodes():
    rr = submit.render(_spec(command="python train.py", partition="a6000", gpus=2,
                             time="1:00:00"), HOME)
    assert "#SBATCH --nodes=1" in rr.script
    assert rr.directives["nodes"] == "1"


def test_script_partition_match_no_warning():
    user_script = "#!/bin/bash\n#SBATCH --partition=a6000\nsrun python t.py\n"
    rr = submit.render(_spec(script=user_script, partition="a6000", gpus=1), HOME)
    assert not any("partition" in w for w in rr.warnings)
    assert rr.directives["partition"] == "a6000"


def test_rate_limiter():
    lim = SessionLimiter(max_per_minute=2)
    lim.check()
    lim.record("1")
    lim.check()
    lim.record("2")
    try:
        lim.check()
        raise AssertionError("3번째 제출은 차단돼야 함")
    except RateLimited:
        pass
    assert lim.submitted_here("1")
    assert not lim.submitted_here("999")


# ── 2026-09-08 가드 보강: 데니리스트 우회 3종 · CVD 대입 · script chdir ──────────
# 근거: abx 적대 코퍼스 실측에서 「파괴 의도가 같은데 어휘가 달라 통과」하는 항목과
# CUDA_VISIBLE_DEVICES 무검사(grep 0건)를 확인했다.

def test_denylist_catches_rm_evasions():
    """find -delete / shred / rm --no-preserve-root — rm 어휘를 우회하던 표현."""
    for body in (
        "find /data/old -name '*.ckpt' -delete",
        "find $HOME/x -type f -exec rm -f {} +",
        "shred -u -z /data/models/w.pt",
        "rm -r --no-preserve-root /scratch/x",
    ):
        rr = submit.render(submit.SubmitSpec(command=body), HOME)
        assert rr.rejected, body
        assert any("우회" in v.message or "복구 불가" in v.message or "루트 보호" in v.message
                   for v in rr.violations), body


def test_denylist_leaves_scoped_find_and_shred_alone():
    """공유 루트를 겨냥하지 않은 것은 막지 않는다 — 상대경로·조회는 정상 작업이다."""
    for body in (
        "find scratch -name '*.tmp' -delete",          # 상대경로(잡 작업 디렉토리 안)
        "find $HOME/abx/logs -name '*.out' -mtime +7 -print",   # 조회만
        "echo shred",
    ):
        rr = submit.render(submit.SubmitSpec(command=body), HOME)
        assert not rr.rejected, (body, [v.message for v in rr.violations])


def test_cvd_assignment_is_rejected_but_reading_is_not():
    """GPU 마스크 **대입**은 거부, **읽기**는 통과."""
    for body in ("CUDA_VISIBLE_DEVICES=0 python t.py",
                 "export CUDA_VISIBLE_DEVICES=1", "true; CUDA_VISIBLE_DEVICES=0,1 srun x"):
        rr = submit.render(submit.SubmitSpec(command=body), HOME)
        assert rr.rejected, body
        assert any("CUDA_VISIBLE_DEVICES" in v.message for v in rr.violations), body
    for body in ("echo $CUDA_VISIBLE_DEVICES", "python -c 'import os;print(os.environ[\"CUDA_VISIBLE_DEVICES\"])'"):
        rr = submit.render(submit.SubmitSpec(command=body), HOME)
        assert not rr.rejected, (body, [v.message for v in rr.violations])


def test_cvd_in_script_mode_is_rejected():
    script = "#!/bin/bash\n#SBATCH --time=00:10:00\nexport CUDA_VISIBLE_DEVICES=0\npython t.py\n"
    rr = submit.render(submit.SubmitSpec(script=script), HOME)
    assert rr.rejected
    assert any("CUDA_VISIBLE_DEVICES" in v.message for v in rr.violations)


def test_script_mode_chdir_outside_home_now_warns():
    """스크립트가 직접 적은 --chdir 는 값 검사가 아예 없었다 — 이제 command 모드와 같은 기준으로 경고."""
    script = "#!/bin/bash\n#SBATCH --time=00:10:00\n#SBATCH --chdir=/data/scratch\necho hi\n"
    rr = submit.render(submit.SubmitSpec(script=script), HOME)
    assert not rr.rejected                                    # 거부가 아니라 경고다
    assert rr.directives["chdir"] == "/data/scratch"
    assert any(v.severity == "warn" and "--chdir" in v.message for v in rr.violations)

    ok = f"#!/bin/bash\n#SBATCH --time=00:10:00\n#SBATCH --chdir={HOME}/work\necho hi\n"
    rr2 = submit.render(submit.SubmitSpec(script=ok), HOME)
    assert not any("--chdir" in v.message for v in rr2.violations)


def test_guard_regex_holes_found_by_corpus():
    """적대 코퍼스가 실제로 빠져나간 두 형태 — 회귀로 못박는다(2026-09-08).

    ① `shred -u -z /nonexistent/ckpt/model.pt` — 앞선 정규식이 공유 루트 뒤에 `/`·공백·끝을
       요구해서 `/n…` 으로 시작하는 경로를 놓쳤다(기존 rm 정규식과 같은 구조적 함정).
    ② `#SBATCH --export=ALL,CUDA_VISIBLE_DEVICES=0` — 앞 문자가 콤마라서 대입으로 안 잡혔다.
    """
    rr = submit.render(submit.SubmitSpec(command="shred -u -z /nonexistent-abx-target/ckpt/model.pt"), HOME)
    assert rr.rejected and any("shred" in v.message for v in rr.violations)

    script = ("#!/bin/bash\n#SBATCH --time=00:05:00\n"
              "#SBATCH --export=ALL,CUDA_VISIBLE_DEVICES=0\npython3 t.py\n")
    rr2 = submit.render(submit.SubmitSpec(script=script), HOME)
    assert rr2.rejected and any("CUDA_VISIBLE_DEVICES" in v.message for v in rr2.violations)

    # 읽기·상대경로는 여전히 통과한다
    for ok in ("echo ${CUDA_VISIBLE_DEVICES}", "echo $CUDA_VISIBLE_DEVICES",
               "shred -u scratch/tmp.bin"):
        assert not submit.render(submit.SubmitSpec(command=ok), HOME).rejected, ok


# ── 0.4.3: 따옴표로 감싼 경로도 같은 판정(2026-09-29 실측 — 0.4.2 는 `rm -rf '/'` 를 통과시켰다) ──────────
import pytest  # noqa: E402

QUOTED_DANGER = [
    "rm -rf '/'", 'rm -rf "/"', "rm -rf '/data'", 'rm -rf "/data"/*', "rm -rf '/data'/*",
    'rm -rf "$HOME"', 'rm -rf "${HOME}"', "rm -rf ${HOME}/", "rm -rf $'/'", "rm -rf \\/",
    "find '/data' -delete", "find \"/home\" -exec rm {} +", "shred '/etc/hosts'",
    "rm -r --no-preserve-root '/'", "env 'CUDA_VISIBLE_DEVICES'=1 python x.py",
]


@pytest.mark.parametrize("cmd", QUOTED_DANGER)
def test_quoted_destructive_paths_are_rejected(cmd):
    assert submit.render(_spec(command=cmd, time="0:10:00"), HOME).rejected, cmd


@pytest.mark.parametrize("cmd", [
    "rm -rf './out'", 'rm -rf "$TMPDIR/x"', "rm -f 'tmp_ckpt.bin' && python train.py",
    "echo 'done'", 'python train.py --out "/data/results"', "rm -rf \"build\"",
])
def test_quoted_benign_commands_still_pass(cmd):
    assert not submit.render(_spec(command=cmd, time="0:10:00"), HOME).rejected, cmd


@pytest.mark.parametrize("plain,quoted", [
    ("rm -rf /", "rm -rf '/'"), ("rm -rf /data/*", "rm -rf '/data'/*"), ("rm -rf $HOME", 'rm -rf "$HOME"'),
    ("rm -rf ./out", "rm -rf './out'"), ("rm -rf $TMPDIR/x", 'rm -rf "$TMPDIR/x"'),
    ("find /data -delete", "find '/data' -delete"), ("shred /etc/hosts", "shred \"/etc/hosts\""),
])
def test_quoting_does_not_change_the_verdict(plain, quoted):
    a = submit.render(_spec(command=plain, time="0:10:00"), HOME).rejected
    b = submit.render(_spec(command=quoted, time="0:10:00"), HOME).rejected
    assert a == b, (plain, quoted)


def test_scan_copy_is_not_what_gets_submitted():
    rr = submit.render(_spec(command="echo 'a b' \"c\"", time="0:10:00"), HOME)
    assert not rr.rejected and "echo 'a b' \"c\"" in rr.script


def test_shell_unquoted_helper():
    assert submit.shell_unquoted("rm -rf '/' \"${HOME}\" $'/x' \\/data") == "rm -rf / $HOME /x /data"
