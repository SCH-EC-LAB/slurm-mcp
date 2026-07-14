"""Slurm CLI 텍스트 출력 파서.

`--json`(Slurm 23.11 data_parser는 job_state를 배열로, 숫자를 {set,infinite,number}
중첩객체로 냄 — 버전마다 스키마가 흔들리고 기존 봇 파서는 '빈 큐'로만 검증됨) 대신
명시적 `-o`/`-P` 텍스트 포맷을 쓴다. 필드 구분자는 필드 값에 나타날 일이 없는
US(0x1f) 제어문자라 파싱이 모호하지 않다.
"""
from __future__ import annotations

DELIM = "\x1f"

# squeue -h -o "<SQUEUE_FMT>" 와 짝을 이룬다(server가 이 상수로 호출).
SQUEUE_FIELDS = ["job_id", "partition", "name", "user", "state",
                 "time_used", "time_limit", "nodes", "reason_or_nodelist", "gres"]
SQUEUE_FMT = DELIM.join(["%i", "%P", "%j", "%u", "%T", "%M", "%l", "%D", "%R", "%b"])

# sinfo -h -o "<SINFO_FMT>"
SINFO_FIELDS = ["partition", "avail", "nodes", "state", "nodelist", "gres"]
SINFO_FMT = DELIM.join(["%P", "%a", "%D", "%t", "%N", "%G"])


def _split_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def parse_delimited(text: str, fields: list[str]) -> list[dict]:
    """DELIM으로 구분된 각 줄을 fields 이름의 dict로. 필드 수 불일치 줄은 관대하게 처리."""
    rows: list[dict] = []
    for ln in _split_lines(text):
        parts = ln.split(DELIM)
        row = {}
        for i, key in enumerate(fields):
            row[key] = parts[i].strip() if i < len(parts) else ""
        rows.append(row)
    return rows


def parse_squeue(text: str) -> list[dict]:
    rows = parse_delimited(text, SQUEUE_FIELDS)
    # squeue는 partition만 다른 동일 잡을 여러 줄로 낼 수 있으나, %P가 잡의 요청
    # 파티션이라 보통 1줄. 그대로 반환.
    return rows


def parse_sinfo(text: str) -> list[dict]:
    return parse_delimited(text, SINFO_FIELDS)


def parse_sacct(text: str) -> list[dict]:
    """sacct -P -n -o JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES 출력.

    -P 는 '|' 구분자. .batch/.extern 스텝은 제외하고 최상위 잡 라인만 남긴다.
    """
    fields = ["job_id", "name", "state", "exit_code", "elapsed", "max_rss", "alloc_tres"]
    rows: list[dict] = []
    for ln in _split_lines(text):
        parts = ln.split("|")
        row = {fields[i]: (parts[i].strip() if i < len(parts) else "")
               for i in range(len(fields))}
        # 최상위 잡 라인만(예: "12345" 유지, "12345.batch"/"12345.extern" 제외)
        if "." in row["job_id"]:
            continue
        rows.append(row)
    return rows


def parse_scontrol_job(text: str) -> dict:
    """`scontrol show job <id>` 의 공백/개행 구분 key=value 를 dict로.

    값에 '=' 가 다시 들어가는 필드(Command, StdOut 경로 등)는 다음 토큰 시작 전까지를
    한 값으로 본다. scontrol은 대부분 'Key=Value Key=Value' 형태라 공백 split이면
    경로에 공백 없을 때 안전. 경로에 공백이 있으면 마지막 '=' 앞을 키로 재조합.
    """
    out: dict[str, str] = {}
    if "Invalid job id" in text or "not found" in text.lower():
        return out
    tokens = text.split()
    buf_key = None
    buf_val: list[str] = []
    for tok in tokens:
        if "=" in tok:
            # 앞 버퍼 flush
            if buf_key is not None:
                out[buf_key] = " ".join(buf_val)
            key, _, val = tok.partition("=")
            buf_key = key
            buf_val = [val]
        else:
            # 공백 포함 값의 연속(드묾)
            if buf_key is not None:
                buf_val.append(tok)
    if buf_key is not None:
        out[buf_key] = " ".join(buf_val)
    return out


def summarize_status(scontrol: dict) -> dict:
    """scontrol dict에서 상태 요약 추출."""
    return {
        "job_id": scontrol.get("JobId", ""),
        "name": scontrol.get("JobName", ""),
        "state": scontrol.get("JobState", ""),
        "exit_code": scontrol.get("ExitCode", ""),
        "run_time": scontrol.get("RunTime", ""),
        "user": scontrol.get("UserId", ""),
        "std_out": scontrol.get("StdOut", ""),
        "std_err": scontrol.get("StdErr", ""),
        "reason": scontrol.get("Reason", ""),
    }
