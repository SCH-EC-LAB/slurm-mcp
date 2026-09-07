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


def test_parse_gpu_gres_typed_and_idx_suffix():
    assert parse.parse_gpu_gres("gpu:a6000:1") == {"a6000": 1}
    # (IDX:...) suffix는 개수 파싱에 영향 없어야 함
    assert parse.parse_gpu_gres("gpu:a6000:0(IDX:N/A)") == {"a6000": 0}
    assert parse.parse_gpu_gres("gpu:l40:2(IDX:0-1)") == {"l40": 2}
    assert parse.parse_gpu_gres("gpu:rtxpro6000:2") == {"rtxpro6000": 2}


def test_parse_gpu_gres_no_type():
    # 'gpu:2'는 타입 없이 개수만 — 정규식이 'a6000:1' 케이스와 헷갈리면 안 됨
    assert parse.parse_gpu_gres("gpu:2") == {"": 2}


def test_parse_gpu_gres_empty_or_null():
    assert parse.parse_gpu_gres("(null)") == {}
    assert parse.parse_gpu_gres("") == {}
    assert parse.parse_gpu_gres("N/A") == {}


def test_parse_gpu_gres_multi_gres_only_gpu_collected():
    # 콤마로 여러 gres가 와도 gpu:* 항목만 수집(shard 등 비-gpu는 무시)
    assert parse.parse_gpu_gres("gpu:a6000:1,shard:4") == {"a6000": 1}


def _sinfo_gres_row(node: str, state: str, partition: str, gres: str, gres_used: str) -> str:
    """SINFO_GRES_FMT(NodeHost:30,StateLong:20,Partition:25,Gres:80,GresUsed:80) 고정폭 한 줄 생성."""
    return f"{node:<30}{state:<20}{partition:<25}{gres:<80}{gres_used:<80}"


def test_parse_sinfo_gres_realistic_capture():
    # 2026-07-15 실측 캡처(sinfo -N -h -O SINFO_GRES_FMT): 노드 3대 x 소속 파티션 3행 = 9행.
    # node-a: a6000/local*(기본파티션)/all, node-b: pro6000/local*/all,
    # node-remote: l40/remote/all — 전부 idle, GRES는 아직 미사용(GresUsed count 0).
    rows_def = [
        ("node-a", "idle", "a6000", "gpu:a6000:1", "gpu:a6000:0(IDX:N/A)"),
        ("node-a", "idle", "local*", "gpu:a6000:1", "gpu:a6000:0(IDX:N/A)"),
        ("node-a", "idle", "all", "gpu:a6000:1", "gpu:a6000:0(IDX:N/A)"),
        ("node-b", "idle", "pro6000", "gpu:rtxpro6000:2", "gpu:rtxpro6000:0(IDX:N/A)"),
        ("node-b", "idle", "local*", "gpu:rtxpro6000:2", "gpu:rtxpro6000:0(IDX:N/A)"),
        ("node-b", "idle", "all", "gpu:rtxpro6000:2", "gpu:rtxpro6000:0(IDX:N/A)"),
        ("node-remote", "idle", "l40", "gpu:l40:3", "gpu:l40:0(IDX:N/A)"),
        ("node-remote", "idle", "remote", "gpu:l40:3", "gpu:l40:0(IDX:N/A)"),
        ("node-remote", "idle", "all", "gpu:l40:3", "gpu:l40:0(IDX:N/A)"),
    ]
    text = "\n".join(_sinfo_gres_row(*r) for r in rows_def)

    rows = parse.parse_sinfo_gres(text)
    assert len(rows) == 9

    assert rows[0]["node"] == "node-a"
    assert rows[0]["partition"] == "a6000"
    assert rows[0]["gres"] == {"a6000": 1}
    assert rows[0]["gres_used"] == {"a6000": 0}
    # 기본 파티션 마커 '*' strip
    assert rows[1]["partition"] == "local"
    assert rows[2]["partition"] == "all"

    assert rows[3]["node"] == "node-b"
    assert rows[3]["partition"] == "pro6000"
    assert rows[3]["gres"] == {"rtxpro6000": 2}
    assert rows[3]["gres_used"] == {"rtxpro6000": 0}
    assert rows[4]["partition"] == "local"

    assert rows[6]["node"] == "node-remote"
    assert rows[6]["partition"] == "l40"
    assert rows[6]["gres"] == {"l40": 3}
    assert rows[7]["partition"] == "remote"
    assert rows[8]["partition"] == "all"


def test_parse_sinfo_gres_down_node_state_flag_stripped():
    line = _sinfo_gres_row("node-a", "down*", "a6000", "gpu:a6000:1", "gpu:a6000:0(IDX:N/A)")
    rows = parse.parse_sinfo_gres(line)
    assert rows[0]["state"] == "down"
    assert rows[0]["node"] == "node-a"


def test_parse_sinfo_gres_empty_gres_field():
    # Gres/GresUsed 컬럼이 전부 공백인 행(GPU 없는 노드 등) → 빈 dict
    line = _sinfo_gres_row("cpu-only-01", "idle", "cpu", "", "")
    rows = parse.parse_sinfo_gres(line)
    assert rows[0]["gres"] == {}
    assert rows[0]["gres_used"] == {}


def test_parse_sinfo_gres_empty_input():
    assert parse.parse_sinfo_gres("") == []
    assert parse.parse_sinfo_gres("\n  \n") == []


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


def test_parse_sacct_rolls_up_batch_max_rss():
    # 최상위 잡 라인의 max_rss 가 비어있고 .batch 에 있을 때 롤업된다
    text = (
        "680|abx-e2e-1|COMPLETED|0:0|00:00:00||billing=2,cpu=2,gres/gpu=1,mem=60000M,node=1\n"
        "680.batch|batch|COMPLETED|0:0|00:00:00|3520K|cpu=2,gres/gpu=1,mem=60000M,node=1\n"
        "680.extern|extern|COMPLETED|0:0|00:00:00|0|billing=2,cpu=2,gres/gpu=1,mem=60000M,node=1\n"
    )
    rows = parse.parse_sacct(text)
    assert len(rows) == 1
    assert rows[0]["job_id"] == "680"
    assert rows[0]["max_rss"] == "3520K"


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
