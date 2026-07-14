"""Slurm MCP 서버 (per-user stdio).

Claude(CLI)가 `claude mcp add`로 등록해 쓴다. 프로세스는 호출 사용자의 Unix
신원으로 실행되므로 sbatch/scancel이 그 사용자 소유로 기록된다(특권 0).

읽기 도구: get_queue, get_nodes, get_job_status, get_job_log(본인 로그 한정)
파괴적 도구: submit_job(dry_run 지원), cancel_job — 매 호출 사람 승인 유도.

⚠️ MCP 어노테이션/승인은 UX 힌트일 뿐 강제가 아니다(스펙). 실제 자원 강제는
Slurm QOS/job_submit/lua의 몫이며 이 서버는 인체공학+감사+footgun 방지를 제공한다.
"""
from __future__ import annotations

import getpass
import os

from fastmcp import FastMCP

from . import parse, submit
from .limits import RateLimited, SessionLimiter
from .slurmcmd import SlurmUnavailable, run

USER = getpass.getuser()
HOME = os.path.expanduser("~")
LIMITER = SessionLimiter()

mcp = FastMCP(
    "slurm-gpu",
    instructions=(
        "연구실 GPU 클러스터의 Slurm 스케줄러 도구. GPU 작업은 노드에 직접 SSH로 "
        "들어가 실행하지 말고 반드시 이 도구로 Slurm에 제출하라(sbatch). 잡은 호출 "
        f"사용자({USER}) 소유로 제출된다. 큐 확인=get_queue, 노드 가용=get_nodes, "
        "상태=get_job_status(job_id), 로그=get_job_log(job_id), 제출=submit_job, "
        "취소=cancel_job. 제출 전 submit_job(dry_run=True)로 스크립트를 먼저 검토하라. "
        "무백업 /data와 공유 홈에 파괴적(rm -rf 등) 작업을 넣지 말 것."
    ),
)

READ = {"readOnlyHint": True}
WRITE = {"readOnlyHint": False, "destructiveHint": True}
CONFIRM = {"anthropic/requiresUserInteraction": True}


def _err(exc: Exception) -> dict:
    return {"error": str(exc), "hint": "이 노드가 submit host(slurmctld 접근)인지 확인하세요."}


@mcp.tool(annotations=READ, description="현재 대기·실행 중인 Slurm 잡 큐를 조회한다. user/partition으로 필터 가능.")
def get_queue(user: str | None = None, partition: str | None = None, mine: bool = False) -> dict:
    args = ["-h", "-o", parse.SQUEUE_FMT]
    if mine:
        user = USER
    if user:
        args += ["-u", user]
    if partition:
        args += ["-p", partition]
    try:
        r = run("squeue", args)
    except SlurmUnavailable as e:
        return _err(e)
    if not r.ok:
        return {"error": r.stderr.strip() or f"squeue rc={r.rc}"}
    jobs = parse.parse_squeue(r.stdout)
    return {"count": len(jobs), "jobs": jobs}


@mcp.tool(annotations=READ, description="파티션/노드의 가용 상태와 GPU(gres)를 조회한다.")
def get_nodes(partition: str | None = None) -> dict:
    args = ["-h", "-o", parse.SINFO_FMT]
    if partition:
        args += ["-p", partition]
    try:
        r = run("sinfo", args)
    except SlurmUnavailable as e:
        return _err(e)
    if not r.ok:
        return {"error": r.stderr.strip() or f"sinfo rc={r.rc}"}
    return {"partitions": parse.parse_sinfo(r.stdout)}


@mcp.tool(annotations=READ, description="job_id로 잡 상태를 조회한다. 실행/대기 중이면 squeue, 완료면 sacct 또는 scontrol로 폴백.")
def get_job_status(job_id: str) -> dict:
    jid = str(job_id).strip()
    # 1) squeue (running/pending)
    try:
        r = run("squeue", ["-h", "-j", jid, "-o", parse.SQUEUE_FMT])
        if r.ok and r.stdout.strip():
            rows = parse.parse_squeue(r.stdout)
            if rows:
                return {"source": "squeue", **rows[0]}
    except SlurmUnavailable as e:
        return _err(e)
    # 2) sacct (완료 잡 — accounting/slurmdbd 필요)
    try:
        r = run("sacct", ["-j", jid, "-P", "-n", "-o",
                          "JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES"])
        if r.ok and r.stdout.strip():
            rows = parse.parse_sacct(r.stdout)
            if rows:
                return {"source": "sacct", **rows[0]}
    except SlurmUnavailable:
        pass
    # 3) scontrol (slurmctld 메모리 — MinJobAge 후 purge)
    try:
        r = run("scontrol", ["show", "job", jid])
        if r.ok and r.stdout.strip():
            return {"source": "scontrol", **parse.summarize_status(parse.parse_scontrol_job(r.stdout))}
    except SlurmUnavailable:
        pass
    return {"error": f"job {jid} 상태를 찾을 수 없음(완료 후 accounting 미구성이면 purge됐을 수 있음)."}


@mcp.tool(annotations=READ, description="본인 잡의 stdout/stderr 로그 마지막 N줄을 조회한다(실패 원인 진단용). 본인 로그만 접근.")
def get_job_log(job_id: str, stream: str = "out", tail_lines: int = 200) -> dict:
    jid = str(job_id).strip()
    try:
        r = run("scontrol", ["show", "job", jid])
    except SlurmUnavailable as e:
        return _err(e)
    if not r.ok or not r.stdout.strip():
        return {"error": f"job {jid} 정보 없음(완료 후 purge됐거나 잘못된 id)."}
    info = parse.summarize_status(parse.parse_scontrol_job(r.stdout))
    path = info["std_err"] if stream == "err" else info["std_out"]
    if not path:
        return {"error": f"{stream} 로그 경로를 찾을 수 없음."}
    real = os.path.realpath(os.path.expanduser(path))
    if not (real == os.path.realpath(HOME) or real.startswith(os.path.realpath(HOME) + os.sep)):
        return {"error": f"본인 홈({HOME}) 밖 로그는 접근하지 않습니다: {path}"}
    if not os.path.exists(real):
        state = info.get("state", "")
        return {"error": f"로그 파일 아직 없음({real}). 잡 상태={state} (PENDING이면 미생성)."}
    try:
        with open(real, "r", errors="replace") as f:
            data = f.readlines()
    except OSError as e:
        return {"error": f"로그 읽기 실패: {e}"}
    tail = data[-max(1, tail_lines):]
    return {"path": real, "state": info.get("state", ""), "lines": len(data),
            "truncated": len(data) > tail_lines, "content": "".join(tail)}


@mcp.tool(
    annotations=WRITE, meta=CONFIRM,
    description=("GPU 잡을 Slurm에 제출한다(호출 사용자 소유). command로 간단히 감싸거나 "
                 "script로 완전한 sbatch 스크립트를 넘길 수 있다. dry_run=True면 제출 없이 "
                 "생성될 스크립트+검증 결과만 반환하니 파괴적 제출 전에 먼저 확인하라."),
)
def submit_job(
    command: str | None = None,
    script: str | None = None,
    partition: str | None = None,
    gpus: int = 0,
    time: str | None = None,
    mem: str | None = None,
    cpus: int | None = None,
    job_name: str | None = None,
    chdir: str | None = None,
    output: str | None = None,
    dry_run: bool = False,
) -> dict:
    spec = submit.SubmitSpec(
        command=command, script=script, partition=partition, gpus=gpus, time=time,
        mem=mem, cpus=cpus, job_name=job_name, chdir=chdir, output=output,
    )
    rr = submit.render(spec, HOME)
    payload = {
        "dry_run": dry_run,
        "resources": submit.resource_summary(rr),
        "warnings": rr.warnings + [v.message for v in rr.violations if v.severity == "warn"],
        "rejected": rr.rejected,
        "rejections": [v.message for v in rr.violations if v.severity == "reject"],
        "script": rr.script,
    }
    if rr.rejected:
        payload["error"] = "안전 검증(blast-radius)에서 거부됨. 위 rejections 참고."
        return payload
    if dry_run:
        payload["note"] = "dry_run: 제출하지 않음. 확인 후 dry_run=False로 다시 호출하세요."
        return payload
    try:
        LIMITER.check()
    except RateLimited as e:
        payload["error"] = str(e)
        return payload
    try:
        r = run("sbatch", ["--parsable"], stdin=rr.script)
    except SlurmUnavailable as e:
        payload.update(_err(e))
        return payload
    if not r.ok:
        payload["error"] = r.stderr.strip() or f"sbatch rc={r.rc}"
        return payload
    job_id = r.stdout.strip().split(";")[0].strip()
    LIMITER.record(job_id)
    payload.update(job_id=job_id, submitted=True,
                   note=f"제출됨. get_job_status('{job_id}')로 상태, get_job_log('{job_id}')로 로그 확인.")
    return payload


@mcp.tool(
    annotations=WRITE, meta=CONFIRM,
    description="본인 소유 잡을 취소한다(scancel). 다른 사용자 잡은 거부된다.",
)
def cancel_job(job_id: str) -> dict:
    jid = str(job_id).strip()
    # 소유권 확인(혼동된 대리인 방지): scontrol UserId 가 호출자여야 함.
    try:
        r = run("scontrol", ["show", "job", jid])
    except SlurmUnavailable as e:
        return _err(e)
    if not r.ok or not r.stdout.strip():
        return {"error": f"job {jid} 정보 없음(이미 종료됐거나 잘못된 id)."}
    info = parse.summarize_status(parse.parse_scontrol_job(r.stdout))
    owner = info.get("user", "")  # 예: "alice(1001)"
    owner_name = owner.split("(")[0] if owner else ""
    if owner_name and owner_name != USER:
        return {"error": f"본인({USER}) 소유 잡이 아닙니다(소유자={owner_name}). 취소 거부."}
    warn = None
    if not LIMITER.submitted_here(jid):
        warn = "이 잡은 현재 세션에서 제출한 것이 아닙니다. 정말 취소할지 확인하세요."
    try:
        r = run("scancel", [jid])
    except SlurmUnavailable as e:
        return _err(e)
    if not r.ok:
        return {"error": r.stderr.strip() or f"scancel rc={r.rc}"}
    return {"cancelled": jid, "owner": owner_name, "warning": warn}


def main() -> None:
    """stdio 트랜스포트로 서버 실행(`claude mcp add ... -- python -m slurm_mcp`)."""
    mcp.run()  # 기본 transport=stdio


if __name__ == "__main__":
    main()
