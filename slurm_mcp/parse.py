"""Slurm CLI 텍스트 출력 파서.

`--json`(Slurm 23.11 data_parser는 job_state를 배열로, 숫자를 {set,infinite,number}
중첩객체로 냄 — 버전마다 스키마가 흔들리고 기존 봇 파서는 '빈 큐'로만 검증됨) 대신
명시적 `-o`/`-P` 텍스트 포맷을 쓴다. 필드 구분자는 필드 값에 나타날 일이 없는
US(0x1f) 제어문자라 파싱이 모호하지 않다.
"""
from __future__ import annotations

import re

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


# sinfo -N -h -O "<SINFO_GRES_FMT>" 용 고정폭 포맷. GresUsed는 -o(%코드)로는
# 노출되지 않고 -O(긴 이름) 로만 뽑을 수 있어 SINFO_FMT(-o, US 구분자)와 별도로 둔다.
# 폭(문자수) = 콜론 뒤 숫자와 정확히 일치해야 슬라이스 오프셋이 맞는다.
SINFO_GRES_FMT = "NodeHost:30,StateLong:20,Partition:25,Gres:80,GresUsed:80"

# 각 컬럼의 [start:end) 오프셋. SINFO_GRES_FMT 폭을 그대로 누적한 값(30/20/25/80/80).
_SINFO_GRES_SLICES = {
    "node": slice(0, 30),
    "state": slice(30, 50),
    "partition": slice(50, 75),
    "gres": slice(75, 155),
    "gres_used": slice(155, 235),
}

# sinfo 상태 뒤에 붙는 노드플래그 기호(예: 'idle~', 'down*'). man sinfo 참고.
_SINFO_STATE_FLAGS = "*~#!%$@^-"

# gpu gres 항목 하나: 'gpu:1'(무타입), 'gpu:a6000:1', 'gpu:a6000:0(IDX:N/A)' 전부 매칭.
# 타입 그룹이 콜론까지 포함해 통째로 optional이라 'gpu:2'에서 타입 없음으로
# 정확히 빠지고(뒤에 (\d+)만 남김), 'gpu:a6000:1'에서는 콜론이 두 개라 optional
# 그룹이 먼저 소비되지 않으면(타입 없음으로 건너뛰면) 남는 'a6000:1'의 선두가
# 숫자가 아니라 \d+ 매칭이 실패해 자동으로 타입 있음 경로로 되돌아간다.
_GPU_GRES_RE = re.compile(r"gpu(?::([A-Za-z0-9_.-]+))?:(\d+)")


def parse_gpu_gres(gres: str) -> dict[str, int]:
    """GRES 문자열에서 gpu 타입별 개수를 뽑는다.

    'gpu:a6000:1' → {'a6000': 1}, 'gpu:a6000:0(IDX:N/A)' → {'a6000': 0}(IDX suffix
    무시), 'gpu:rtxpro6000:2' → {'rtxpro6000': 2}, 'gpu:2'(타입 없음) → {'': 2},
    '(null)'/''/'N/A' → {}. 콤마로 여러 gres(gpu 외 타입 포함)가 와도 'gpu:' 항목만
    전부 수집한다(naive ':' split이 아니라 정규식 — IDX suffix 때문에 split이 위험).
    """
    gres = (gres or "").strip()
    if not gres or gres in ("(null)", "N/A"):
        return {}
    out: dict[str, int] = {}
    for m in _GPU_GRES_RE.finditer(gres):
        gpu_type = m.group(1) or ""
        out[gpu_type] = int(m.group(2))
    return out


def parse_sinfo_gres(text: str) -> list[dict]:
    """`sinfo -N -h -O "<SINFO_GRES_FMT>"` 고정폭 출력을 파싱.

    한 노드가 소속 파티션마다 1행씩 반복돼 나오는데, dedup은 이 함수의 몫이 아니라
    (availability 판정 쪽에서 처리) 행을 그대로 반환한다. 빈 줄은 무시하고, 짧은
    줄도 파이썬 슬라이스가 범위 초과에 안전해 예외 없이 관대하게 처리한다.
    """
    rows: list[dict] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        state = ln[_SINFO_GRES_SLICES["state"]].strip().rstrip(_SINFO_STATE_FLAGS)
        partition = ln[_SINFO_GRES_SLICES["partition"]].strip().rstrip("*")
        gres_raw = ln[_SINFO_GRES_SLICES["gres"]].strip()
        gres_used_raw = ln[_SINFO_GRES_SLICES["gres_used"]].strip()
        rows.append({
            "node": ln[_SINFO_GRES_SLICES["node"]].strip(),
            "state": state,
            "partition": partition,
            "gres": parse_gpu_gres(gres_raw),
            "gres_used": parse_gpu_gres(gres_used_raw),
        })
    return rows


def parse_sacct(text: str) -> list[dict]:
    """sacct -P -n -o JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES 출력.

    -P 는 '|' 구분자. 최상위 잡 라인을 남기되, .batch 스텝 등의 MaxRSS를 최상위 레코드로 롤업한다.
    """
    fields = ["job_id", "name", "state", "exit_code", "elapsed", "max_rss", "alloc_tres"]
    rows_by_id: dict[str, dict] = {}
    step_rss: dict[str, str] = {}
    for ln in _split_lines(text):
        parts = ln.split("|")
        row = {fields[i]: (parts[i].strip() if i < len(parts) else "")
               for i in range(len(fields))}
        jid = row["job_id"]
        if "." in jid:
            parent_id, _, step = jid.partition(".")
            rss = row.get("max_rss", "")
            if rss and (step == "batch" or parent_id not in step_rss):
                step_rss[parent_id] = rss
            continue
        rows_by_id[jid] = row

    for parent_id, rss in step_rss.items():
        if parent_id in rows_by_id and not rows_by_id[parent_id].get("max_rss"):
            rows_by_id[parent_id]["max_rss"] = rss

    return list(rows_by_id.values())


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
