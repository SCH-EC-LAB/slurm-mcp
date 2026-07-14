"""파서 단위 테스트 — 클러스터 없이 로컬에서 실행 가능(고정 텍스트 픽스처)."""
from slurm_mcp import parse

D = parse.DELIM


def test_parse_squeue_running_and_pending():
    text = (
        D.join(["101", "a6000", "train.py", "alice", "RUNNING", "12:30", "2:00:00", "1", "node-a", "gpu:1"]) + "\n"
        + D.join(["102", "l40", "eval", "bob", "PENDING", "0:00", "1:00:00", "1", "(Resources)", "gpu:2"])
    )
    rows = parse.parse_squeue(text)
    assert len(rows) == 2
    assert rows[0]["job_id"] == "101"
    assert rows[0]["state"] == "RUNNING"
    assert rows[0]["gres"] == "gpu:1"
    assert rows[1]["reason_or_nodelist"] == "(Resources)"
    assert rows[1]["user"] == "bob"


def test_parse_squeue_empty():
    assert parse.parse_squeue("") == []
    assert parse.parse_squeue("\n  \n") == []


def test_parse_squeue_short_line_is_tolerant():
    # 필드가 모자란 줄도 예외 없이 빈 문자열로 채운다
    rows = parse.parse_squeue(D.join(["999", "a6000", "x"]))
    assert rows[0]["job_id"] == "999"
    assert rows[0]["gres"] == ""


def test_parse_sinfo():
    text = D.join(["a6000", "up", "1", "idle", "node-a", "gpu:a6000:1"])
    rows = parse.parse_sinfo(text)
    assert rows[0]["partition"] == "a6000"
    assert rows[0]["state"] == "idle"
    assert rows[0]["gres"] == "gpu:a6000:1"


def test_parse_sacct_filters_steps():
    text = (
        "101|train|COMPLETED|0:0|00:12:30|1024K|gres/gpu=1\n"
        "101.batch|batch|COMPLETED|0:0|00:12:30|1024K|\n"
        "101.extern|extern|COMPLETED|0:0|00:12:30|0|\n"
        "102|oom-run|OUT_OF_MEMORY|0:125|00:00:45|48000K|gres/gpu=2\n"
    )
    rows = parse.parse_sacct(text)
    assert len(rows) == 2  # .batch/.extern 제외
    assert rows[0]["job_id"] == "101"
    assert rows[0]["state"] == "COMPLETED"
    assert rows[1]["state"] == "OUT_OF_MEMORY"
    assert rows[1]["exit_code"] == "0:125"


def test_parse_scontrol_job_keyvalue():
    text = (
        "JobId=101 JobName=train.py UserId=alice(1001) GroupId=researchers(2000)\n"
        "JobState=RUNNING Reason=None Dependency=(null)\n"
        "RunTime=00:12:30 TimeLimit=02:00:00 ExitCode=0:0\n"
        "StdOut=/home/alice/slurm-train-101.out\n"
        "StdErr=/home/alice/slurm-train-101.out\n"
    )
    d = parse.parse_scontrol_job(text)
    s = parse.summarize_status(d)
    assert s["state"] == "RUNNING"
    assert s["user"] == "alice(1001)"
    assert s["std_out"] == "/home/alice/slurm-train-101.out"
    assert s["exit_code"] == "0:0"


def test_parse_scontrol_invalid():
    assert parse.parse_scontrol_job("slurm_load_jobs error: Invalid job id specified") == {}
