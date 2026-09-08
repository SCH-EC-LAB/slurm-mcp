"""availability 판정 영속 로그(정량지표 ③(c) 부수 지표용, JSONL append).

`availability.collect()`의 병합 판정은 지금까지 **호출자 응답으로만 반환되고 소실**됐다
(설계 `../docs/design/quant-metrics.md` §4-③(c)). 이 모듈은 그 판정 한 건을
`~/.slurm-mcp/decisions.jsonl`에 한 줄씩 덧붙여, "우회 점유(SSH squatter) 때문에 배치가
차단/강등된 횟수"를 사후에 셀 수 있게 한다. 연속 감시(봇 트랙 §4-③(b))가 아니라
**게이트 발동 기록**이므로 탐지 건수의 정본이 아니라 교차검증용 부수 지표다.

**절대 fail-silent.** 이 로그는 관측 목적이고 availability 판정 자체를 절대 방해하면
안 된다 — 디렉토리 생성 실패·읽기전용 FS·디스크 풀·NFS 정지 등 어떤 예외도 삼키고
(debug 로깅만) 조용히 넘어간다. 판정 결과·경고 문구·반환값에는 영향이 없다.

퍼미션: 개인 홈 아래에 디렉토리 700 / 파일 600으로 만든다. NFS 공유 홈이라 borg
백업에 자동 편승한다(별도 백업 경로 불필요).

v3.2(2026-09-06) 확장: `submit_job`의 배치 결정·거부·제출을 같은 파일에 이벤트로 남긴다
(`log_event`). 한 호출의 이벤트는 `call_id`로 묶인다. 설계 `설계-MCP지표수집-v3.2` §4.

env:
- `SLURM_MCP_DECISIONS=0` — 기록 끄기(그 외 값/미설정은 켜짐).
- `SLURM_MCP_DECISIONS_DIR` — 로그 디렉토리 재정의(기본 `~/.slurm-mcp`). 테스트용.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

_log = logging.getLogger(__name__)

DEFAULT_DIR = "~/.slurm-mcp"
FILENAME = "decisions.jsonl"
DIR_MODE = 0o700
FILE_MODE = 0o600

# 한 줄에 남길 노드 필드. availability 노드 dict의 부분집합(전체를 그대로 쓰지 않는 건
# 스키마를 계약으로 고정해 두려는 것 — 판정과 무관한 필드가 늘어도 로그는 안 흔들린다).
# `state`는 스키마 원안에 없었으나 포함한다: free=0의 원인이 down/drain(스케줄 불가)인지
# fail-closed 강등인지 구분해야 "강등 횟수"를 과대집계하지 않는다.
NODE_FIELDS = (
    "node", "gpu_type", "total", "slurm_free", "free", "state",
    "confidence", "ssh_occupied",
)


def enabled() -> bool:
    """`SLURM_MCP_DECISIONS=0`이면 False(기본 켜짐)."""
    return os.environ.get("SLURM_MCP_DECISIONS", "").strip() != "0"


def log_dir() -> Path:
    return Path(os.environ.get("SLURM_MCP_DECISIONS_DIR", "").strip()
                or DEFAULT_DIR).expanduser()


def log_path() -> Path:
    return log_dir() / FILENAME


def availability_payload(result: dict) -> dict:
    """merge_free 결과 → 로그 한 줄의 payload(스키마 고정 투영)."""
    nodes = result.get("nodes") or []
    return {
        "nodes": [{k: n.get(k) for k in NODE_FIELDS} for n in nodes],
        "warnings": list(result.get("warnings") or []),
        "squatter_detected": any(bool(n.get("ssh_occupied")) for n in nodes),
    }


def log_decision(event: str, payload: dict) -> None:
    """판정 한 건을 JSONL 한 줄로 append. **어떤 경우에도 예외를 올리지 않는다.**

    한 줄 스키마: `{"ts": <UTC ISO>, "event": <event>, **payload}`.
    ts는 `datetime.isoformat()` 형식(`...+00:00`) — stdlib `datetime.fromisoformat`이
    3.10에서도 그대로 파싱한다(`Z` 접미사는 3.11+라 쓰지 않는다).
    """
    try:
        if not enabled():
            return
        record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event}
        record.update(payload)
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"

        directory = log_dir()
        directory.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
        _chmod(directory, DIR_MODE)

        path = directory / FILENAME
        # O_APPEND 단일 write — 동시에 여러 세션(per-user stdio N개)이 써도 줄이 섞이지
        # 않게. mode 인자는 파일이 새로 생길 때만 적용되므로 기존 파일은 아래서 조인다.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, FILE_MODE)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        _chmod(path, FILE_MODE)
    except Exception:  # noqa: BLE001 — 관측 로그가 판정을 깨면 안 된다(설계 불변식)
        _log.debug("decisions 로그 기록 실패(무시)", exc_info=True)


def _chmod(target: Path, mode: int) -> None:
    try:
        if (target.stat().st_mode & 0o777) != mode:
            os.chmod(target, mode)
    except OSError:
        pass  # 퍼미션 조정 실패는 기록 자체를 막지 않는다


def excluded_nodes(avail: dict) -> list:
    """fail-closed 로 배정 후보에서 빠진 노드 이름 — `ssh_occupied=True`(agent 가 Slurm 밖 점유를 봄).
    `merge_free` 는 이 경우 free=0 으로 내리므로 두뇌는 그 노드를 고르지 않는다. 관측용, 실패 시 []."""
    try:
        return [n.get("node") for n in (avail.get("nodes") or []) if n.get("ssh_occupied")]
    except Exception:  # noqa: BLE001
        return []


def excluded_detail(avail: dict) -> list:
    """fail-closed 로 빠진 노드를 **사유와 함께**. `excluded_nodes` 는 이름만 주므로 사후
    감사에서 「agent 가 점유를 봤다」와 「agent 가 응답하지 않아 보수적으로 뺐다」를 가릴 수 없다.

    - `ssh_occupied` — agent 가 Slurm 밖 점유를 봤다(은폐 점유 의심).
    - `agent_unreachable` — `confidence="none"`(agent 무응답) 이라 free 를 0 으로 내렸다.
    관측용이므로 실패해도 예외를 올리지 않는다(빈 리스트)."""
    out = []
    try:
        for n in (avail.get("nodes") or []):
            if n.get("ssh_occupied"):
                reason = "ssh_occupied"
            elif n.get("confidence") == "none":
                reason = "agent_unreachable"
            else:
                continue
            out.append({"node": n.get("node"), "reason": reason,
                        "state": n.get("state"), "slurm_free": n.get("slurm_free")})
    except Exception:  # noqa: BLE001
        return []
    return out


def seen_free(avail: dict) -> dict:
    """두뇌가 **본** 가용 현황의 압축 스냅샷 — 타입별 `free/total`.

    사후 감사에서 「두뇌가 잘못 봤다(agent·sinfo 오차)」와 「두뇌가 잘못 골랐다(배치 버그)」를
    가르려면, 결정 시각의 실제 상태(DCGM 정답지)와 **그때 두뇌 눈에 보인 상태**가 둘 다 필요하다.
    이벤트 한 줄에 들어갈 만큼만 줄인다 — 타입별 `free/total`(`by_type`)과 노드별 `free`(`by_node`)."""
    try:
        out = {"by_type": {k: {"free": v.get("free"), "total": v.get("total")}
                           for k, v in (avail.get("gpu_types") or {}).items()}}
        # 노드별도 남긴다 — `local`·`all` 처럼 여러 노드를 묶은 파티션에서는 「어느 노드를
        # 유휴로 봤나」가 실제 결정 단위다. 타입별 두 숫자만으로는 사후에 못 가린다.
        out["by_node"] = {n.get("node"): n.get("free")
                          for n in (avail.get("nodes") or []) if n.get("node")}
        return out
    except Exception:  # noqa: BLE001
        return {}


def log_event(event: str, **fields) -> None:
    """`submit_job` 계열 이벤트 한 건. `log_decision` 과 같은 파일·같은 불변식(절대 fail-silent).

    이벤트: placement / rejected / guard / all_full / infeasible / placement_changed /
    submitted / submit_failed. 공통 필드 `call_id`(호출 단위 조인 키)·`user`·`path`(brain|escape).
    `placement` 는 결정을, 나머지는 그 결정의 결과를 남긴다. 실험 메타(팔·과제·상태)는 여기 없다 —
    `job_name` 접두사로 런처가 인코딩한다(MCP 는 실험을 모른다).
    """
    try:
        log_decision(event, dict(fields))
    except Exception:  # noqa: BLE001
        pass
