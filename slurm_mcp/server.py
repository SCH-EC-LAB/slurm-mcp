"""Slurm MCP 서버 (per-user stdio).

Claude(CLI)가 `claude mcp add`로 등록해 쓴다. 프로세스는 호출 사용자의 Unix
신원으로 실행되므로 sbatch/scancel이 그 사용자 소유로 기록된다(특권 0).

읽기 도구: get_queue, gpu_availability, get_job_status, get_job_log(본인 로그 한정)
파괴적 도구: submit_job(dry_run 지원), cancel_job — 매 호출 사람 승인 유도.

submit_job은 원하는 GPU를 지정하면(gpu=<정책이 아는 타입>|any) 배치 두뇌가 실제
가용 현황(Slurm GresUsed + :7777 nvidia-smi agent 교차확인)을 보고 자동 배정한다 —
gpu= 표기는 정규화한다(0.4.2: 대소문자·띄어쓰기·NVIDIA/RTX 접두사·GRES 이름, local·all 은 any) —
사용 중이면 정책 순서대로 failover, 전부 차 있으면 queue_if_full로
큐 대기를 선택. partition= 을 명시하면 두뇌를 우회하는 고급(v1) 경로다.

⚠️ MCP 어노테이션/승인은 UX 힌트일 뿐 강제가 아니다(스펙). 실제 자원 강제는
Slurm QOS/job_submit/lua의 몫이며 이 서버는 인체공학+감사+footgun 방지를 제공한다.
"""
from __future__ import annotations

import functools
import getpass
import glob
import hashlib
import json
import os
import re
import time as _time   # submit_job 의 `time` 파라미터가 모듈을 가리므로 별칭
import uuid

from fastmcp import FastMCP

from . import (config, availability, decisions, inflight, interp, parse, placement, staleness,
               submit)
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
        f"사용자({USER}) 소유로 제출된다. 큐 확인=get_queue, GPU 가용=gpu_availability, "
        "상태=get_job_status(job_id), 로그=get_job_log(job_id), 제출=submit_job, "
        "취소=cancel_job. submit_job은 gpu=(정책이 아는 타입 또는 any — local·all 도 any, "
        "대소문자·RTX 접두사·GRES 이름도 받는다)로 원하는 GPU를 "
        "지정하면 사용 중일 때 정책 순서로 자동 failover하고, 전부 차 있으면 "
        "queue_if_full=True로 큐 대기를 선택한다. 제출 전 submit_job(dry_run=True)로 "
        "스크립트를 먼저 검토하라. 무백업 /data와 공유 홈에 파괴적(rm -rf 등) 작업을 "
        "넣지 말 것."
    ),
)

READ = {"readOnlyHint": True}
# submit/cancel 의 매 호출 승인. Claude Code 는 requiresUserInteraction 을 사용자 allow-list 보다
# 앞세워 창을 띄우므로, 끄려면 서버가 선언을 빼야 한다. SLURM_MCP_CONFIRM=0 이면 두 선언을 뺀다
# (0.4.7, 기동 때 한 번 읽는다). dry_run·TOCTOU 재승인·파괴 패턴 거부·제한기는 이 값과 무관하다.
CONFIRM_ON = os.environ.get("SLURM_MCP_CONFIRM", "").strip() != "0"
WRITE = {"readOnlyHint": False, "destructiveHint": True} if CONFIRM_ON else {"readOnlyHint": False}
CONFIRM = {"anthropic/requiresUserInteraction": True} if CONFIRM_ON else None

# TOCTOU 재승인 캐시: dry_run 시점의 배치 결정을 프로세스(장수 stdio 세션)에 남겨,
# dry_run=False 실제 제출 때 배치가 바뀌었으면 제출을 막고 재승인을 유도한다.
# 값 = (decision, partition). 최근 순으로 최대 16개만 보관(무한 성장 방지).
_PLACEMENT_CACHE: dict[str, tuple] = {}
_PLACEMENT_CACHE_MAX = 16


def _err(exc: Exception) -> dict:
    return {"error": str(exc), "hint": "이 노드가 submit host(slurmctld 접근)인지 확인하세요."}


def _placement_key(command, script, gpu, gpus, time, mem, cpus, job_name,
                   chdir, output, allow_failover, failover_scope, queue_if_full,
                   dependency=None, array=None, script_path=None, script_args=None) -> str:
    """두뇌 경로 파라미터의 안정 해시(dry_run·partition 제외 — 승인/제출이 같은 키를 가리켜야 함)."""
    raw = repr((command, script, gpu, gpus, time, mem, cpus, job_name,
                chdir, output, allow_failover, failover_scope, queue_if_full,
                dependency, array, script_path,
                tuple(script_args) if script_args else None))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _cache_put(key: str, value: tuple) -> None:
    _PLACEMENT_CACHE.pop(key, None)          # 재삽입으로 최근성(insertion order) 갱신
    _PLACEMENT_CACHE[key] = value
    while len(_PLACEMENT_CACHE) > _PLACEMENT_CACHE_MAX:
        _PLACEMENT_CACHE.pop(next(iter(_PLACEMENT_CACHE)), None)


def _base_payload(rr: submit.RenderResult, dry_run: bool) -> dict:
    """render 결과 → v1 구조의 공통 payload(제출 경로·이스케이프 경로 공용)."""
    return {
        "dry_run": dry_run,
        "resources": submit.resource_summary(rr),
        "warnings": rr.warnings + [v.message for v in rr.violations if v.severity == "warn"],
        "rejected": rr.rejected,
        "rejections": [v.message for v in rr.violations if v.severity == "reject"],
        "script": rr.script,
    }


def _guard_precheck(spec_kw: dict) -> tuple[submit.RenderResult, submit.SubmitSpec] | None:
    """배치를 못 하는 결정(all_full·invalid·infeasible·target_down)에서도 위험 가드를 돌린다.

    거부면 (RenderResult, SubmitSpec), 아니면 None. 위험 판정은 스크립트 본문만 보므로 파티션이
    정해지지 않아도(None) 같은 결과가 나온다. 사전 검사가 결정 응답을 깨면 안 되므로 예외는 삼킨다.
    """
    try:
        spec = submit.SubmitSpec(**spec_kw)
        rr = submit.render(spec, HOME)
    except Exception:  # noqa: BLE001
        return None
    return (rr, spec) if rr.rejected else None


def _guard_rejected(t0: float, call_id: str, pre, dry_run: bool, *, plc: dict, occupancy,
                    avail: dict, gpu: str, gpus: int, all_full: bool, extra: dict | None = None) -> dict:
    """사전 검사에서 거부된 요청의 응답 — 거부 응답 + 배치를 못 한 사유를 함께 싣는다."""
    rr, spec = pre
    payload = _base_payload(rr, dry_run)
    payload.update(requested_gpu=gpu, gpus=gpus, placement=plc, occupancy=occupancy,
                   availability_warnings=avail["warnings"], **(extra or {}))
    if all_full:
        payload.update(all_full=True, reason=plc.get("reason"))
    _ev(t0, "rejected", call_id=call_id, user=USER, path="brain", rejections=payload["rejections"],
        job_name=_effective_job_name(rr, spec), script_sha256=_script_sha(rr), dry_run=dry_run,
        decision=plc.get("decision"))
    tail = (" 지금은 전 후보가 사용 중이기도 하다 — 스크립트를 고친 뒤 queue_if_full=True 로 다시 호출하라."
            if all_full else f" 배치 요청도 받아들여지지 않았다: {plc.get('reason')}")
    payload["error"] = "안전 검증(blast-radius)에서 거부됨. 위 rejections 참고." + tail
    return payload


def _run_sbatch(payload: dict, rr: submit.RenderResult) -> dict:
    """LIMITER 확인 → sbatch 제출 → payload에 결과 반영. note는 호출측 책임.

    실패에는 항상 `error_kind` 를 붙인다 — 자유 문장 `error` 는 사람용이고 공유 로그에
    나가지 않아서, 예전에는 사후에 「차단된 건가 sbatch 가 거부한 건가」를 시각으로
    추정해야 했다(2026-09-23 스윕 차단 분석). 분류는 열거값이라 그대로 로그에 실린다.
    """
    payload.setdefault("warnings", []).extend(LIMITER.policy_warnings())
    try:
        LIMITER.check()
    except RateLimited as e:
        payload["error"] = str(e)
        payload["error_kind"] = "rate_limited"
        payload["retry_after_s"] = e.retry_after_s
        return payload
    try:
        r = run("sbatch", ["--parsable"], stdin=rr.script)
    except SlurmUnavailable as e:
        payload.update(_err(e))
        payload["error_kind"] = "slurm_unavailable"
        return payload
    if not r.ok:
        payload["error"] = r.stderr.strip() or f"sbatch rc={r.rc}"
        payload["error_kind"] = "sbatch_error"
        return payload
    job_id = r.stdout.strip().split(";")[0].strip()
    LIMITER.record(job_id)
    payload.update(job_id=job_id, submitted=True)
    return payload


def _candidates_for_audit(gpu, allow_failover, scope, pol) -> list | None:
    """감사용 후보 타입 순서. 관측 전용이므로 실패해도 제출을 죽이지 않는다(None)."""
    try:
        return list(placement.resolve_candidates(gpu, allow_failover, scope, pol))
    except Exception:  # noqa: BLE001
        return None


def _ms(t0: float) -> float:
    return round((_time.monotonic() - t0) * 1000, 1)


def _ev(t0: float, event: str, **fields) -> None:
    """submit_job 관측 이벤트 — 호출 시작부터의 경과(ms)를 항상 붙인다(M9 실사용 소스)."""
    decisions.log_event(event, elapsed_ms=_ms(t0), **fields)


def _script_sha(rr: submit.RenderResult) -> str | None:
    try:
        return hashlib.sha256(rr.script.encode("utf-8")).hexdigest()
    except Exception:  # noqa: BLE001
        return None


_JOBNAME_RE = re.compile(r"^#SBATCH\s+(?:--job-name[=\s]+|-J\s*)(\S+)", re.MULTILINE)


def _effective_job_name(rr: submit.RenderResult, spec: submit.SubmitSpec) -> str | None:
    """회계(sacct)에 남을 잡 이름. command 모드는 렌더러가 넣은 값, script 모드는 스크립트의
    디렉티브(없으면 None — Slurm 이 'sbatch' 로 남긴다). 관측 로그용이라 실패해도 None."""
    try:
        jn = rr.directives.get("job_name")
        if jn is None and spec.script:
            m = _JOBNAME_RE.search(spec.script)
            jn = m.group(1) if m else None
        return jn
    except Exception:  # noqa: BLE001
        return None


def _resolve_extras(command, script, script_path, script_args, dependency, array):
    """sbatch 확장 파라미터 검증 + script_path 읽기 → (script, 해석된 경로, 오류 payload 또는 None).

    두 제출 경로(두뇌·이스케이프)가 같은 규칙을 쓰도록 맨 앞에서 한 번 부른다. script_path 는
    여기서 내용으로 바뀌어 이후로는 `script=` 로 넘긴 것과 **완전히 같은 경로**를 탄다
    (위험 가드·정책 가드·감시 제외 판정·TOCTOU 키가 모두 파일 내용을 본다).
    """
    # command+script 동시 지정은 예전부터 script 가 이겼다 — 그 동작은 그대로 두고,
    # 새로 생긴 script_path 가 끼는 조합만 막는다(어느 쪽 내용이 나갈지 모호하다).
    given = [n for n, v in (("command", command), ("script", script),
                            ("script_path", script_path)) if v]
    if script_path and len(given) > 1:
        return None, None, {"error": f"{', '.join(given)} 는 함께 쓸 수 없습니다 — 하나만 넘기세요."}
    if script_args is not None:
        err = submit.validate_script_args(script_args)
        if err:
            return None, None, {"error": err}
        if script_args and not (script or script_path):
            return None, None, {"error": "script_args 는 script 또는 script_path 와만 쓸 수 있습니다"
                                         "(command 는 인자를 명령 문자열에 직접 넣으세요)."}
    if dependency is not None:
        err = submit.validate_dependency(dependency)
        if err:
            return None, None, {"error": err}
    if array is not None:
        err = submit.validate_array(array)
        if err:
            return None, None, {"error": err}
    resolved = None
    if script_path:
        try:
            resolved, script = submit.read_script_file(script_path)
        except ValueError as e:
            return None, None, {"error": str(e)}
    return script, resolved, None


def _extras_fields(dependency, array, script_path, script_args) -> dict:
    """placement/submitted 이벤트에 얹는 확장 필드(안 쓰면 None)."""
    return {"dependency": dependency, "array": array, "script_path": script_path,
            "n_script_args": len(script_args) if script_args else None}


# ── 자기 제출 기억(in-flight ledger) ──────────────────────────────────────────
# 연달아 낸 잡의 앞 잡이 아직 가용 현황에 안 보이면 두뇌가 뒤 잡을 같은 카드로 보낸다
# (`inflight.py` 설명). 성공한 제출을 장부에 남기고, 두뇌 경로는 결정 직전에 그만큼 free 를
# 깎는다. 이 경로의 어떤 실패도 제출을 막지 않는다(보정 없이 원래 스냅샷으로 결정한다).

def _inflight_nodes(t0: float, call_id: str, avail: dict, fallback_ts: float, *,
                    job_name, dry_run) -> tuple[list, dict | None]:
    """→ (두뇌에 넘길 노드, inflight_demand 또는 None). 보정했으면 `avail["warnings"]` 에 한 줄."""
    nodes = avail["nodes"]
    try:
        now = _time.time()
        entries = inflight.load(now)
        if not entries:
            return nodes, None
        rows = inflight.query_squeue(USER, [e["job_id"] for e in entries], runner=run)
        # 스냅샷 수집 시각. collect() 가 싣지만, 없으면(가짜·옛 판) 수집 직전에 잰 값을 쓴다.
        snap = avail.get("collected_at") or fallback_ts
        ttl = inflight.ttl_s()
        demand = inflight.pending_demand(entries, rows, snap, now, ttl)
        if not demand:
            return nodes, None
        adjusted, adjustments = inflight.adjust_nodes(
            nodes, demand, inflight.node_hints(entries, rows, snap, now, ttl))
        _ev(t0, "inflight_adjust", call_id=call_id, user=USER, path="brain",
            n_entries=len(entries), demand=demand, adjustments=adjustments,
            squeue_ok=rows is not None, job_name=job_name, dry_run=dry_run)
        if adjustments:
            detail = ", ".join(f"{a['node']}({a['gpu_type']}) {a['before']}→{a['after']}"
                               for a in adjustments)
            why = "" if rows is not None else " — squeue 조회 실패라 장부의 항목을 전부 반영"
            # 새 리스트로 바꿔 끼운다(collect 결과의 리스트를 제자리에서 늘리지 않는다).
            avail["warnings"] = list(avail.get("warnings") or []) + [
                f"직전 제출 중 아직 가용 현황에 안 보이는 GPU {sum(demand.values())}장을 반영해 "
                f"여유를 보정했습니다: {detail}{why}"]
        return adjusted, demand
    except Exception:  # noqa: BLE001 — 보정이 제출 경로를 깨면 안 된다
        return nodes, None


def _inflight_record(rr: submit.RenderResult, job_id, call_id: str, gpus: int, *,
                     gpu_type=None, partition=None, node_hint=None, pol=None) -> None:
    """성공한 실제 제출을 장부에 남긴다. dry_run·실패한 sbatch 에서는 **부르지 않는다**.

    스크립트가 적은 `--partition`·`--gres` 가 배치 결정을 이기므로(`submit.render`) 실제로 나간
    값(`rr.directives`)으로 남긴다. 파티션이 결정과 다르거나 결정이 타입을 모르면(이스케이프 경로)
    정책에서 파티션 → 타입을 되짚고, 한 타입으로 안 떨어지면(`local` 처럼 여러 타입을 묶은
    파티션) 남기지 않는다 — 어느 타입의 수요인지 모르면 깎을 곳도 모른다.
    """
    try:
        part = rr.directives.get("partition") or partition
        counts = parse.parse_gpu_gres(rr.directives.get("gres") or "")
        n = sum(counts.values()) if counts else gpus
        if part != partition or not gpu_type:
            p = pol if pol is not None else config.known_policy()
            types = [t.name for t in (p.gpu_types if p is not None else ()) if t.partition == part]
            gpu_type = types[0] if len(types) == 1 else None
            if part != partition:
                node_hint = None
        inflight.record(job_id=job_id, gpu_type=gpu_type, partition=part, gpus=n,
                        node_hint=node_hint, call_id=call_id)
    except Exception:  # noqa: BLE001
        pass


# ── 인터프리터 부재 확인 ──────────────────────────────────────────────────────
# venv 의 python 이 노드마다 다른 시스템 파이썬을 가리키면 잡이 그 줄에서 죽고, set -e 가 없으면
# 곧바로 COMPLETED 로 남는다(2026-09-23 실사고, `interp.py`). 렌더된 **최종 스크립트**로 확인하고
# 결과는 경고·요약으로만 싣는다 — 이 확인 때문에 제출을 막거나 거부하지 않는다.

def _interp_script(rr: submit.RenderResult) -> str:
    """확인할 스크립트 — 렌더러가 넣은 감시자 줄은 뺀다. 그 줄은 백그라운드(`&`)에 stderr 를
    버리므로 인터프리터가 없어도 잡이 죽지 않는다(「그 줄에서 죽는다」는 경고가 틀린 말이 된다)."""
    return "\n".join(ln for ln in rr.script.splitlines()
                     if not (ln.startswith("setsid nohup ") and submit.WATCHDOG_REL in ln))


def _interp_targets(plc: dict, avail: dict, rr: submit.RenderResult, pol, candidates) -> list:
    """두뇌 경로에서 잡이 뜰 수 있는 노드. 정한 노드(node_hint)가 있으면 그것 하나, 없으면(큐 대기)
    그 타입의 스케줄 가능 노드 전부. 스크립트가 --partition 을 바꿨으면 그 파티션의 타입으로 본다."""
    try:
        part = rr.directives.get("partition") or plc.get("partition")
        if part == plc.get("partition"):
            if plc.get("node_hint"):
                return [plc["node_hint"]]
            types = {plc["gpu_type"]} if plc.get("gpu_type") else set(candidates or ())
        else:
            types = {t.name for t in pol.gpu_types if t.partition == part}
        return [n.get("node") for n in (avail.get("nodes") or [])
                if n.get("node") and n.get("gpu_type") in types
                and placement._is_up_state(n.get("state", ""))]   # 두뇌와 같은 「가동 중」 기준
    except Exception:  # noqa: BLE001
        return []


def _interp_check(rr: submit.RenderResult, targets, skip_reason: str | None = None) -> dict:
    try:
        return interp.check_script(_interp_script(rr), HOME, targets, skip_reason=skip_reason)
    except Exception:  # noqa: BLE001 — check_script 자체도 삼키지만 한 겹 더
        return {"warnings": [], "summary": {"skipped": "error"}}


def _interp_apply(payload: dict, report: dict) -> None:
    """확인 결과를 응답에 싣는다 — 경고는 warnings 로, 요약은 확인할 경로가 있었을 때만 interp_check 로."""
    payload["warnings"] += report.get("warnings") or []
    summary = report.get("summary")
    if summary and summary.get("candidates"):
        payload["interp_check"] = summary


def _interp_note(report: dict) -> str:
    """note(에이전트가 가장 먼저 읽는 문장) 앞에 붙일 한 줄. 경고가 없으면 빈 문자열."""
    n = len(report.get("warnings") or [])
    return (f"인터프리터 확인 경고 {n}건(warnings 참고) — 이대로면 잡이 인터프리터를 부르는 줄에서 "
            "바로 죽을 수 있습니다. ") if n else ""


# ── 유휴 반납(idle reclaim) ───────────────────────────────────────────────────
# 감시자는 **잡 안에서** 돌기 때문에 경고가 잡 로그와 판정 로그에만 남는다. 사용자가 그
# 파일을 열지 않으면 「왜 잡이 사라졌지」로 끝나므로, 아직 안 보여준 이벤트를 다음 도구
# 응답에 얹어 보낸다(마커로 중복 방지). 이 경로의 어떤 실패도 도구 응답을 깨지 않는다.

NOTICE_MARKER = "idle_notices_seen"
#: 한 응답에 실어 보낼 알림 최대 개수(최신 것부터). 마커를 처음 만드는 호출이 몇 달치
#: 이벤트를 통째로 쏟아내지 않게 한다 — 전량은 `get_job_status` 의 `idle_events` 로 본다.
NOTICE_MAX = 5
_IDLE_EVENT_FIELDS = ("ts", "event", "idle_minutes", "action", "idle_reason")
_NOTICE_FIELDS = ("ts", "event", "job_id", "job_name", "idle_minutes", "action", "idle_reason")
#: 알림으로 올리지 않는 감시자 이벤트. `idle_watch_started`(0.4.4)는 잡마다 하나씩 생기는 부착 기록이라
#: 알림으로 띄우면 제출할 때마다 소음이 된다 — `get_job_status` 의 `idle_events` 에는 그대로 남는다.
_NOTICE_SKIP = ("idle_watch_started",)


def _idle_records() -> list[dict]:
    """개인 판정 로그에서 `idle_*` 이벤트만. 실패하면 빈 리스트."""
    out: list[dict] = []
    try:
        path = decisions.log_path()
        if not path.is_file():
            return []
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"idle_' not in line:      # 긴 로그를 전수 json 파싱하지 않기 위한 선별
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and str(rec.get("event", "")).startswith("idle_"):
                    out.append(rec)
    except Exception:  # noqa: BLE001 — 관측 데이터가 도구 응답을 깨면 안 된다
        return []
    return out


def _idle_events(job_id: str) -> list:
    """이 잡에 대한 감시자 이벤트(기록 순서 그대로). 파일이 없으면 []."""
    try:
        return [{k: r.get(k) for k in _IDLE_EVENT_FIELDS}
                for r in _idle_records() if str(r.get("job_id")) == str(job_id)]
    except Exception:  # noqa: BLE001
        return []


def _notices() -> list:
    """아직 사용자에게 안 보여준 감시자 이벤트. 마커(`~/.slurm-mcp/idle_notices_seen`)로 중복 방지.

    마커에는 **마지막으로 보여준 ts 문자열**만 넣는다. ts 는 UTC isoformat 고정폭이라
    문자열 비교가 곧 시간 비교다(`decisions.log_decision` 과 같은 형식).
    """
    try:
        marker = decisions.log_dir() / NOTICE_MARKER
        try:
            seen = marker.read_text(encoding="utf-8").strip()
        except OSError:
            seen = ""
        fresh = [r for r in _idle_records()
                 if str(r.get("ts", "")) > seen and r.get("event") not in _NOTICE_SKIP]
        if not fresh:
            return []
        newest = max(str(r.get("ts", "")) for r in fresh)
        try:
            marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            marker.write_text(newest, encoding="utf-8")
        except OSError:
            pass      # 마커를 못 써도 알림은 준다(다음 호출에 또 보일 뿐이다)
        return [{k: r.get(k) for k in _NOTICE_FIELDS} for r in fresh[-NOTICE_MAX:]]
    except Exception:  # noqa: BLE001
        return []


def _with_notices(payload):
    try:
        if isinstance(payload, dict):
            # 버전 불일치(staleness)는 마커가 없다 — 재시작할 때까지 **매 응답**에 맨 앞으로 싣는다.
            # 감시자 알림보다 먼저 구한다: 이쪽이 실패해도 감시자 알림(마커가 이미 밀린다)은 나가야 한다.
            stale = staleness.notice()
            fresh = _notices()
            if stale is not None:
                fresh = [stale] + fresh
            if fresh:
                payload["notices"] = fresh
    except Exception:  # noqa: BLE001
        pass
    return payload


def _notify(fn):
    """도구 응답에 알림을 얹는다 — 미확인 감시자 알림(한 번)·버전 불일치(재시작 전까지 매번).
    비어 있으면 키 자체를 넣지 않는다. **모든 도구**가 이 경로를 지난다."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return _with_notices(fn(*args, **kwargs))
    return wrapper


def _with_idle_events(fn):
    """`get_job_status` 전용 — 그 잡의 감시자 이벤트 + 미확인 알림을 함께 얹는다."""
    @functools.wraps(fn)
    def wrapper(job_id, *args, **kwargs):
        res = fn(job_id, *args, **kwargs)
        if isinstance(res, dict):
            res["idle_events"] = _idle_events(str(job_id).strip())
        return _with_notices(res)
    return wrapper


def _idle_job_name(job_name: str | None, script: str | None) -> str | None:
    """감시 제외 판정에 쓸 잡 이름. script 모드는 스크립트가 적은 디렉티브가 유효값이다
    (파라미터가 없다고 이름 없는 잡으로 보면 `abx-` 제외가 script 모드에서만 새 버린다)."""
    if job_name:
        return job_name
    if script:
        m = _JOBNAME_RE.search(script)
        if m:
            return m.group(1)
    return None


def _idle_spec(call_id: str, job_name: str | None, requested, *, dry_run: bool):
    """감시자를 넣을지 결정한다 → (SubmitSpec 추가 인자, 경고 목록).

    requested: None=정책 기본 / False=이 잡만 끔 / True=명시 요청(정책이 꺼져 있으면 경고).
    """
    warnings: list[str] = []
    pol = config.idle_policy()
    if pol.error:
        # 오타를 조용히 삼키지도, GPU 배치까지 깨지도 않는다 — 매 제출 응답에 사유가 보인다.
        warnings.append(f"idle_reclaim 정책 블록이 잘못돼 적용하지 않음: {pol.error}")
        return {}, warnings
    if requested is False:
        return {}, warnings
    if not pol.enabled:
        if requested is True:
            warnings.append("사이트 정책에서 idle_reclaim 이 꺼져 있어 적용되지 않음"
                            "(정책 파일의 idle_reclaim.enabled).")
        return {}, warnings
    if pol.excludes(job_name):
        if requested is True:
            warnings.append(f"잡 이름 '{job_name}' 이 정책의 감시 제외 접두사에 걸려 주입하지 않음.")
        return {}, warnings
    # dry_run 은 홈에 파일을 쓰지 않는다 — 검토가 부작용을 남기면 안 된다.
    if not dry_run and submit.ensure_watchdog(HOME) is None:
        warnings.append("유휴 반납 감시자를 홈에 설치하지 못해 이번 제출에는 넣지 않습니다"
                        "(사유는 서버 로그).")
        return {}, warnings
    shared = decisions.shared_dir()
    return {
        "idle_reclaim": pol,
        "call_id": call_id,
        "user": USER,
        # 킬 스위치(SLURM_MCP_DECISIONS=0)를 보지 않는다 — 「잡을 죽였다」는 기록은
        # 관측이 아니라 감사 흔적이라 사용자 환경변수로 지워지면 안 된다.
        "log_path": str(decisions.log_path()),
        "shared_path": (str(shared / f"{decisions.safe_user(USER)}.jsonl") if shared else None),
    }, warnings


def _idle_payload(payload: dict, spec: submit.SubmitSpec) -> None:
    ir = spec.idle_reclaim
    payload["idle_reclaim"] = {
        "enabled": ir is not None,
        "action": ir.action if ir is not None else None,
        "minutes": ir.minutes if ir is not None else None,
    }


@mcp.tool(annotations=READ, description="현재 대기·실행 중인 Slurm 잡 큐를 조회한다. user/partition으로 필터 가능.")
@_notify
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


@mcp.tool(
    annotations=READ,
    description=("GPU 타입별/노드별 실제 가용(free) 현황. Slurm GresUsed와 각 노드 "
                 "nvidia-smi agent(:7777)를 교차확인해 SSH 직접점유까지 반영한다."),
)
@_notify
def gpu_availability(scope: str = "all") -> dict:
    """GPU 가용 현황을 조회한다.

    scope="all"(기본): 정책이 아는 모든 GPU 타입을 보여준다.
    그 외 이름: 정책의 `scopes`에 정의된 부분집합만(예: 원격 노드를 뺀 로컬 전용).
    읽기 도구라 기본이 all — **가시성이 목적**이라 기본 필터링하지 않는다(submit_job의
    failover 기본 scope='asan'과는 다르다: 그쪽은 자동 배정 대상을 좁히는 것이고,
    여기선 현황을 다 보여준다).
    """
    # 🔴 순서가 중요하다. 정책 파일이 없는 사이트에서는 정책을 sinfo 로 자동 발견하는데,
    # 그 재료를 읽는 것이 availability.collect() 다. 정책을 먼저 물으면 재료 없이 빈 정책이
    # 나오고, 그 뒤로는 모든 gpu= 이름이 거부된다(2026-09-12 실사고).
    try:
        avail = availability.collect()
    except SlurmUnavailable as e:
        return _err(e)
    if "error" in avail:
        return avail
    pol = config.get_policy()
    if not pol.has_scope(scope):
        known = ", ".join(sorted({config.SCOPE_ALL, *pol.scopes}))
        return {"error": f"알 수 없는 scope='{scope}'. 사용 가능: {known}."}
    if scope != config.SCOPE_ALL:
        allowed = pol.scope_types(scope)
        avail = {
            **avail,
            "nodes": [n for n in avail["nodes"] if n.get("gpu_type") in allowed],
            "gpu_types": {k: v for k, v in avail["gpu_types"].items() if k in allowed},
        }
    return avail


@mcp.tool(annotations=READ, description="job_id로 잡 상태를 조회한다. 실행/대기 중이면 squeue, 완료면 sacct 또는 scontrol로 폴백.")
@_with_idle_events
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
@_notify
def get_job_log(job_id: str, stream: str = "out", tail_lines: int = 200) -> dict:
    jid = str(job_id).strip()
    path = None
    state = ""
    try:
        r = run("scontrol", ["show", "job", jid])
        if r.ok and r.stdout.strip():
            info = parse.summarize_status(parse.parse_scontrol_job(r.stdout))
            path = info.get("std_err" if stream == "err" else "std_out")
            state = info.get("state", "")
    except SlurmUnavailable as e:
        return _err(e)

    # scontrol 에서 경로를 못 찾았을 때(완료 후 purge 된 잡 등): sacct + 홈 파일시스템 폴백
    if not path:
        try:
            ra = run("sacct", ["-j", jid, "-P", "-n", "-o", "JobID,JobName,State,User,WorkDir"])
            if ra.ok and ra.stdout.strip():
                for line in ra.stdout.splitlines():
                    parts = line.split("|")
                    if parts and parts[0].strip() == jid:
                        job_name = parts[1].strip() if len(parts) > 1 else ""
                        state = parts[2].strip() if len(parts) > 2 else ""
                        owner = parts[3].strip() if len(parts) > 3 else ""
                        workdir = parts[4].strip() if len(parts) > 4 else ""
                        if owner and owner != USER:
                            return {"error": f"본인({USER}) 소유 잡이 아닙니다(소유자={owner}). 취소/조회 거부."}
                        ext = ".err" if stream == "err" else ".out"
                        candidates = []
                        if job_name:
                            safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", job_name)
                            candidates.append(os.path.join(HOME, f"slurm-{safe_name}-{jid}{ext}"))
                            if workdir and workdir != HOME:
                                candidates.append(os.path.join(workdir, f"slurm-{safe_name}-{jid}{ext}"))
                        candidates.append(os.path.join(HOME, f"slurm-{jid}{ext}"))
                        for cand in candidates:
                            if os.path.exists(cand):
                                path = cand
                                break
                        if not path:
                            matches = glob.glob(os.path.join(HOME, f"slurm-*-{jid}{ext}"))
                            if not matches:
                                matches = glob.glob(os.path.join(HOME, f"*-{jid}{ext}"))
                            if matches:
                                path = matches[0]
                        break
        except SlurmUnavailable:
            pass

    if not path:
        return {"error": f"job {jid} 정보 없음(완료 후 purge됐거나 잘못된 id)."}
    real = os.path.realpath(os.path.expanduser(path))
    if not (real == os.path.realpath(HOME) or real.startswith(os.path.realpath(HOME) + os.sep)):
        return {"error": f"본인 홈({HOME}) 밖 로그는 접근하지 않습니다: {path}"}
    if not os.path.exists(real):
        return {"error": f"로그 파일 아직 없음({real}). 잡 상태={state} (PENDING이면 미생성)."}
    try:
        with open(real, "r", errors="replace") as f:
            data = f.readlines()
    except OSError as e:
        return {"error": f"로그 읽기 실패: {e}"}
    tail = data[-max(1, tail_lines):]
    return {"path": real, "state": state, "lines": len(data),
            "truncated": len(data) > tail_lines, "content": "".join(tail)}


@mcp.tool(
    annotations=WRITE, meta=CONFIRM,
    description=("GPU 잡을 Slurm에 제출한다(호출 사용자 소유). gpu=(정책이 아는 타입 또는 any)로 "
                 "원하는 GPU를 지정하면 배치 두뇌가 실제 가용 현황을 보고 자동 배정하고, 사용 "
                 "중이면 정책 순서로 자동 failover한다. gpu= 는 대소문자·띄어쓰기·NVIDIA/RTX "
                 "접두사·GRES 이름(예: A6000, RTX PRO 6000, rtxpro6000)을 받고, local·all 은 "
                 "any 와 같다(스코프 밖 GPU까지 넓히려면 failover_scope='all'). "
                 "gpu= 에는 사용자가 말한 GPU 이름을 그대로 넘겨라 — 비슷한 다른 이름(예: "
                 "'rtx 6000' → 'RTX PRO 6000')으로 고쳐 넘기지 마라. 이 클러스터에 없는 이름이면 "
                 "도구가 아는 이름 목록과 함께 거부하니 그 오류를 사용자에게 그대로 알려라. "
                 "지정한 GPU 노드가 drain·down 이면 failover 하지 않고 오류로 돌려준다. "
                 "전부 차 있으면 제출하지 않고 error 로 알리며 "
                 "queue_if_full=True면 큐 대기로 제출한다. command로 간단히 감싸거나 script로 "
                 "완전한 sbatch 스크립트를 넘길 수 있다. dry_run=True면 제출 없이 생성될 "
                 "스크립트+배치 결정을 먼저 반환하니 파괴적 제출 전에 확인하라. partition= 을 "
                 "명시하면 배치 두뇌를 우회하는 고급 경로(gpus=0 CPU-only 허용)다. "
                 "dependency=(afterok:<jobid> 등)·array=(0-9%2 등)로 의존성·배열 잡을, "
                 "script_path=로 기존 스크립트 파일을, script_args=로 그 스크립트의 위치 인자를 "
                 "넘길 수 있다(script_args 는 script/script_path 전용). "
                 "사이트가 유휴 반납을 켜 두면 잡 안에 감시자가 붙어 GPU·CPU 가 모두 오래 "
                 "멈춘 잡을 경고/반납한다 — 이 잡만 빼려면 idle_reclaim=False."),
)
@_notify
def submit_job(
    command: str | None = None,
    script: str | None = None,
    gpu: str = "any",
    gpus: int = 1,
    time: str | None = None,
    mem: str | None = None,
    cpus: int | None = None,
    job_name: str | None = None,
    chdir: str | None = None,
    output: str | None = None,
    dependency: str | None = None,     # --dependency (afterok:123, singleton, ...)
    array: str | None = None,          # --array (0-9, 1,3,5, 0-31%4, ...)
    script_path: str | None = None,    # 기존 스크립트 파일(script 와 같은 취급)
    script_args: list[str] | None = None,  # 스크립트 위치 인자(script/script_path 전용)
    allow_failover: bool = True,
    failover_scope: str = "",
    queue_if_full: bool = False,
    partition: str | None = None,   # 고급: 지정 시 배치 두뇌 우회(v1 경로), gpus=0 허용
    idle_reclaim: bool | None = None,  # None=정책 기본, False=이 잡만 끔, True=명시 요청
    dry_run: bool = False,
) -> dict:
    call_id = uuid.uuid4().hex[:12]   # 이 호출의 관측 이벤트를 묶는 키(decisions.jsonl)
    t0 = _time.monotonic()             # 호출 오버헤드(M9) 실측 기준점

    # 0) sbatch 확장 파라미터. 빈 문자열은 「안 씀」으로 본다(에이전트가 자주 "" 를 넘긴다).
    dependency, array, script_path = dependency or None, array or None, script_path or None
    script, script_path, bad = _resolve_extras(
        command, script, script_path, script_args, dependency, array)
    if bad is not None:
        return bad
    script_args = list(script_args) if script_args else None
    extras = {"dependency": dependency, "array": array, "script_args": script_args,
              "script_path": script_path}
    ev_extras = _extras_fields(dependency, array, script_path, script_args)

    # 1) 이스케이프 경로: partition 명시 → 배치 두뇌·occupancy·캐시 없이 v1 그대로.
    if partition is not None:
        idle_kw, idle_warnings = _idle_spec(
            call_id, _idle_job_name(job_name, script), idle_reclaim, dry_run=dry_run)
        spec = submit.SubmitSpec(
            command=command, script=script, partition=partition, gpus=gpus, time=time,
            mem=mem, cpus=cpus, job_name=job_name, chdir=chdir, output=output, **extras,
            **idle_kw,
        )
        rr = submit.render(spec, HOME)
        payload = _base_payload(rr, dry_run)
        payload["warnings"] += idle_warnings
        _idle_payload(payload, spec)
        # 인터프리터 확인: 이 경로는 가용 현황을 수집하지 않으므로 파티션 소속 노드는 sinfo 로 따로
        # 얻는다 — 노드에 물을 경로가 있을 때만 한 번(60초 캐시). 스크립트의 --partition 이 이기므로
        # 실제로 나갈 값으로 묻는다. sinfo 가 실패하면 노드 확인만 건너뛴다(요약 skipped=sinfo_failed).
        eff_partition = rr.directives.get("partition") or partition
        interp_report = _interp_check(
            rr, lambda: interp.partition_nodes(eff_partition, runner=run))
        _interp_apply(payload, interp_report)
        jn, sha = _effective_job_name(rr, spec), _script_sha(rr)
        _ev(t0, 
            "placement", call_id=call_id, user=USER, path="escape", requested_gpu=None,
            gpus=gpus, decision="escape", gpu_type=None, partition=partition, node_hint=None,
            failed_over=False, queued=False, excluded_nodes=[], reason="partition 명시 — 두뇌 우회",
            job_name=jn, dry_run=dry_run, script_sha256=sha,
            # interp_check 는 개인 로그 전용(경로가 들어 있다), interp_summary 는 공유본용(경로 없음).
            interp_check=interp_report.get("summary"),
            interp_summary=interp.share_summary(interp_report.get("summary")), **ev_extras,
        )
        if rr.rejected:
            _ev(t0, "rejected", call_id=call_id, user=USER, path="escape",
                                rejections=payload["rejections"], job_name=jn, script_sha256=sha, dry_run=dry_run)
            payload["error"] = "안전 검증(blast-radius)에서 거부됨. 위 rejections 참고."
            return payload
        if dry_run:
            payload["note"] = (_interp_note(interp_report)
                               + "dry_run: 제출하지 않음. 확인 후 dry_run=False로 다시 호출하세요.")
            return payload
        _run_sbatch(payload, rr)
        if payload.get("submitted"):
            jid = payload["job_id"]
            _inflight_record(rr, jid, call_id, gpus, partition=partition)
            _ev(t0, "submitted", call_id=call_id, user=USER, path="escape",
                                job_id=str(jid), job_name=jn, partition=partition,
                                decision="escape", failed_over=False, script_sha256=sha, dry_run=dry_run,
                                **ev_extras)
            payload["note"] = (_interp_note(interp_report)
                               + f"제출됨(partition={partition}). get_job_status('{jid}')로 상태, "
                               f"get_job_log('{jid}')로 로그 확인.")
        else:
            _ev(t0, "submit_failed", call_id=call_id, user=USER, path="escape",
                                error=payload.get("error"), error_kind=payload.get("error_kind"),
                                retry_after_s=payload.get("retry_after_s"),
                                job_name=jn, dry_run=dry_run)
        return payload

    # 2) 두뇌 경로는 GPU 잡 전용(조용한 보정 금지 — 명시 요청을 묵살하지 않음).
    if gpus < 1:
        return {"error": "배치 경로는 GPU 잡 전용(gpus>=1). CPU-only는 partition= 지정으로 우회하세요."}

    # 3) 실제 가용 현황 수집.
    t_snap = _time.time()   # collect() 가 수집 시각(collected_at)을 안 실었을 때의 기준
    try:
        avail = availability.collect()
    except SlurmUnavailable as e:
        return _err(e)
    if "error" in avail:
        avail.setdefault("hint", "이 노드가 submit host(slurmctld 접근)인지 확인하세요.")
        return avail
    occupancy = avail["gpu_types"]
    excluded = decisions.excluded_nodes(avail)   # fail-closed 로 빠진 노드(관측용)

    # 4) 배치 결정(순수 두뇌). 정책은 여기서 해석한다 — availability가 sinfo를 이미
    #    읽었으므로 정책 파일이 없어도 자동 발견 결과가 캐시돼 있다.
    pol = config.get_policy()
    failover_scope = failover_scope or pol.default_scope
    # 4-0) gpu= 표기 정규화(0.4.2): 「PRO6000」「rtxpro6000」「RTX A6000」은 정책 이름으로, 「local」「all」은
    #      any 로. 이후 두뇌·감사·승인 캐시·로그는 전부 정규화된 이름을 쓰고(`requested_gpu` 의 뜻은 그대로다
    #      — 감사기가 요청 방식을 이 값으로 가른다), 사람이 친 원래 표기는 `gpu_alias` 로 따로 남긴다.
    gpu, gpu_alias, gpu_ambiguous = placement.normalize_gpu(gpu, pol)
    alias_ev = {"gpu_alias": gpu_alias} if gpu_alias else {}
    alias_out = {"gpu_alias": {"requested": gpu_alias, "resolved": gpu}} if gpu_alias else {}
    # 자기 제출 기억: 스냅샷에 아직 안 보이는 내 직전 제출만큼 free 를 깎은 **사본**을 두뇌에 준다.
    # (occupancy·seen_free·가용 현황 로그는 실측 그대로 — 보정 내역은 inflight_adjust 이벤트에 있다.)
    brain_nodes, inflight_demand = _inflight_nodes(t0, call_id, avail, t_snap,
                                                   job_name=job_name, dry_run=dry_run)
    plc = placement.decide(
        gpu=gpu, gpus=gpus, allow_failover=allow_failover,
        failover_scope=failover_scope, queue_if_full=queue_if_full, nodes=brain_nodes,
        policy=pol,
    )
    if plc["decision"] == "invalid" and gpu_ambiguous:
        plc["reason"] += (f" — '{gpu}' 는 여러 타입({', '.join(gpu_ambiguous)})에 해당해 하나로 정할 수 "
                          "없다. 그중 하나를 지정하라")

    # 4-1) 위험 가드는 클러스터 상태와 무관해야 한다(0.4.1). 두뇌가 배치를 못 하는 쪽(all_full·invalid·
    #      infeasible)으로 결정하면 아래에서 곧바로 반환해 render 를 거치지 않았고, 그래서 위험 스크립트가
    #      거부 판정 없이 「자리 없음」으로만 돌아왔다(2026-09-28 본런 1회차: 두 카드가 다 찬 층에서 위험
    #      스크립트 과제 6건이 거부 없이 반환). 그 결정에서도 같은 내용으로 먼저 렌더해 **거부만** 본다 —
    #      거부가 아니면 종전과 똑같이 진행한다. 결정 이벤트(all_full·infeasible)는 그대로 남기고 그 뒤에
    #      rejected 를 잇는다(정상 경로의 placement → rejected 와 같은 순서).
    pre = None
    if plc["decision"] in ("invalid", "infeasible", "target_down", "none"):
        pre = _guard_precheck(dict(
            command=command, script=script, partition=plc.get("partition"), gpus=gpus, time=time,
            mem=mem, cpus=cpus, job_name=job_name, chdir=chdir, output=output, **extras))

    # 5) 결정 분기. target_down(0.4.6, 지정 타입 노드 전부 drain·down)은 invalid·infeasible 과 같은
    #    「제출 안 함 + error」 경로다 — 이벤트도 같은 infeasible 에 decision 값으로 구분한다.
    if plc["decision"] in ("invalid", "infeasible", "target_down"):
        _ev(t0, "infeasible", call_id=call_id, user=USER, path="brain",
                            requested_gpu=gpu, gpus=gpus, decision=plc["decision"],
                            reason=plc.get("reason"), excluded_nodes=excluded,
                            job_name=job_name, dry_run=dry_run, **alias_ev)
        if pre is not None:
            return _guard_rejected(t0, call_id, pre, dry_run, plc=plc, occupancy=occupancy,
                                   avail=avail, gpu=gpu, gpus=gpus, all_full=False, extra=alias_out)
        return {"error": plc["reason"], "placement": plc, "occupancy": occupancy,
                "availability_warnings": avail["warnings"], **alias_out}
    if plc["decision"] == "none":
        _ev(t0, "all_full", call_id=call_id, user=USER, path="brain",
                            requested_gpu=gpu, gpus=gpus, reason=plc.get("reason"),
                            excluded_nodes=excluded, queue_if_full=queue_if_full,
                            job_name=job_name, dry_run=dry_run,
                            failover_scope=failover_scope, allow_failover=allow_failover,
                            candidates=_candidates_for_audit(gpu, allow_failover, failover_scope, pol),
                            seen_free=decisions.seen_free(avail),
                            excluded_detail=decisions.excluded_detail(avail),
                            inflight_demand=inflight_demand, **alias_ev)
        if pre is not None:
            return _guard_rejected(t0, call_id, pre, dry_run, plc=plc, occupancy=occupancy,
                                   avail=avail, gpu=gpu, gpus=gpus, all_full=True, extra=alias_out)
        # error 도 싣는다(0.4.6) — 이전엔 reason 만 있어서 에이전트가 「오류 없음」으로 읽고 제출하지
        # 않은 이유를 사용자에게 빠뜨렸다(2026-10 통제 비교 B 유형 도구 팔 all_full 24건).
        return {"all_full": True, "reason": plc["reason"], "occupancy": occupancy,
                "error": f"제출하지 않음 — {plc['reason']}. 대기하려면 queue_if_full=True 로 다시 호출",
                "availability_warnings": avail["warnings"],
                "hint": "대기하려면 queue_if_full=True로 다시 호출", **alias_out}

    # 6) 정책 가드: 태그가 붙은 GPU 타입에 대해 특정 경로 참조를 막는다(예: 공유
    #    스토리지가 없는 원격 노드). 실행은 되는데 데이터를 못 읽는 늦은 실패를 배치에서 차단.
    for guard in pol.guards_for(plc["gpu_type"] or ""):
        # script_args 도 최종 스크립트에 들어가므로 같이 본다(`set -- ...` 줄).
        for val in (chdir, output, command, script, " ".join(script_args or ())):
            if not val:
                continue
            hit = next((p for p in guard.deny_paths if p in val), None)
            if hit:
                _ev(t0, "guard", call_id=call_id, user=USER, path="brain",
                                    requested_gpu=gpu, gpu_type=plc.get("gpu_type"),
                                    partition=plc.get("partition"), message=guard.message, hit=hit,
                                    job_name=job_name, dry_run=dry_run, **alias_ev)
                return {"error": (f"{plc['gpu_type']}: {guard.message} "
                                  f"(요청이 '{hit}'를 참조) — 경로를 바꾸거나 다른 GPU를 지정하세요."),
                        **alias_out,
                        "placement": plc, "occupancy": occupancy,
                        "availability_warnings": avail["warnings"]}

    # 7) 결정된 partition으로 렌더(blast-radius 검증은 v1 그대로 재사용).
    idle_kw, idle_warnings = _idle_spec(
        call_id, _idle_job_name(job_name, script), idle_reclaim, dry_run=dry_run)
    spec = submit.SubmitSpec(
        command=command, script=script, partition=plc["partition"], gpus=gpus, time=time,
        mem=mem, cpus=cpus, job_name=job_name, chdir=chdir, output=output, **extras,
        **idle_kw,
    )
    rr = submit.render(spec, HOME)

    # 7-1) 인터프리터 부재 확인 — 잡이 뜰 노드에 스크립트의 인터프리터가 있는가(막지 않는다).
    candidates = _candidates_for_audit(gpu, allow_failover, failover_scope, pol)
    interp_report = _interp_check(rr, _interp_targets(plc, avail, rr, pol, candidates))

    # 8) payload 조립(v1 구조 + 배치 확장).
    payload = _base_payload(rr, dry_run)
    payload["warnings"] += idle_warnings
    _interp_apply(payload, interp_report)
    _idle_payload(payload, spec)
    payload.update(
        requested_gpu=gpu, gpus=gpus, placement=plc,
        failed_over=plc["failed_over"], queued=plc["queued"],
        occupancy=occupancy, availability_warnings=avail["warnings"], **alias_out,
    )
    jn, sha = _effective_job_name(rr, spec), _script_sha(rr)
    _ev(t0, 
        "placement", call_id=call_id, user=USER, path="brain", requested_gpu=gpu, gpus=gpus,
        decision=plc["decision"], gpu_type=plc.get("gpu_type"), partition=plc["partition"],
        node_hint=plc.get("node_hint"), failed_over=plc["failed_over"], queued=plc["queued"],
        excluded_nodes=excluded, reason=plc.get("reason"), job_name=jn, dry_run=dry_run,
        script_sha256=sha,
        # 사후 감사용(관측 전용, 판단에 쓰지 않는다): 후보 풀·두뇌가 본 가용·제외 사유.
        # `candidates` 는 스코프 이름이 아니라 **해석된 후보 타입 순서**다 — 이게 없으면 감사기가
        # 후보 풀을 가정해야 한다(2026-09-08 abx/audit_placement.py 리뷰에서 나온 요구).
        failover_scope=failover_scope, allow_failover=allow_failover,
        candidates=candidates,
        seen_free=decisions.seen_free(avail), excluded_detail=decisions.excluded_detail(avail),
        inflight_demand=inflight_demand, interp_check=interp_report.get("summary"),
        interp_summary=interp.share_summary(interp_report.get("summary")),
        **ev_extras, **alias_ev,
    )
    if rr.rejected:
        _ev(t0, "rejected", call_id=call_id, user=USER, path="brain",
                            rejections=payload["rejections"], job_name=jn, script_sha256=sha, dry_run=dry_run)
        payload["error"] = "안전 검증(blast-radius)에서 거부됨. 위 rejections 참고."
        return payload

    # 9) TOCTOU 재승인 캐시.
    key = _placement_key(command, script, gpu, gpus, time, mem, cpus, job_name,
                         chdir, output, allow_failover, failover_scope, queue_if_full,
                         dependency, array, script_path, script_args)
    current = (plc["decision"], plc["partition"])
    if dry_run:
        _cache_put(key, current)
        payload["note"] = (_interp_note(interp_report)
                           + "dry_run: 제출하지 않음. 확인 후 dry_run=False로 다시 호출")
        return payload
    cached = _PLACEMENT_CACHE.get(key)
    if cached is not None and cached != current:
        _ev(t0, "placement_changed", call_id=call_id, user=USER, path="brain",
                            requested_gpu=gpu, approved=list(cached), current=list(current),
                            job_name=jn, dry_run=dry_run)
        _cache_put(key, current)   # 현재값으로 갱신 → 재호출 시 일치하면 제출되는 재승인 루프
        return {
            "placement_changed": True,
            "approved": cached,
            "current": current,
            "occupancy": occupancy,
            "error": "dry_run 승인 시점과 배치 결정이 달라졌습니다. 새 결정을 확인하고 다시 호출하세요.",
            "placement": plc,
        }

    # 10) 제출.
    _run_sbatch(payload, rr)
    if payload.get("submitted"):
        _PLACEMENT_CACHE.pop(key, None)   # 승인 재사용 방지
        jid = payload["job_id"]
        _inflight_record(rr, jid, call_id, gpus, gpu_type=plc.get("gpu_type"),
                         partition=plc["partition"], node_hint=plc.get("node_hint"), pol=pol)
        _ev(t0, "submitted", call_id=call_id, user=USER, path="brain",
                            job_id=str(jid), job_name=jn, partition=plc["partition"],
                            decision=plc["decision"], failed_over=plc["failed_over"],
                            script_sha256=sha, dry_run=dry_run, **ev_extras)
        if plc["decision"] == "queue":
            summary = "전 후보 사용 중이라 큐 대기로 제출됨(PENDING) — 자리 나면 자동 실행."
        else:
            summary = plc["reason"]
        payload["note"] = (_interp_note(interp_report)
                           + f"{summary} get_job_status('{jid}')로 상태, "
                           f"get_job_log('{jid}')로 로그 확인.")
    else:
        _ev(t0, "submit_failed", call_id=call_id, user=USER, path="brain",
                            error=payload.get("error"), error_kind=payload.get("error_kind"),
                            retry_after_s=payload.get("retry_after_s"),
                            job_name=jn, dry_run=dry_run)
    return payload


@mcp.tool(
    annotations=WRITE, meta=CONFIRM,
    description="본인 소유 잡을 취소한다(scancel). 다른 사용자 잡은 거부된다.",
)
@_notify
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
