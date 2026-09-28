"""자기 제출 기억(in-flight ledger) — 방금 낸 잡을 다음 배치 결정에 반영한다.

**문제.** 같은 사용자가 잡을 연달아 내면 두 번째 결정 시점의 가용 현황에 첫 잡이 아직 안
보일 수 있다. sinfo `GresUsed` 는 Slurm 이 잡을 **할당한 뒤에야** 늘고(그 전의 잡은 PENDING),
agent 는 프로세스가 GPU 를 잡아야 본다. 그 틈에 두뇌는 두 번째 잡을 첫 잡과 같은 「빈」 카드로
보내고, 두 번째 잡은 첫 잡 뒤에 줄을 선다 — 다른 카드가 실제로 비어 있는데도.
(교수님 관찰: 관측된 17건이 옳아 보였던 것은 대안 카드가 늘 차 있었기 때문이고, 대안이 비어
있으면 두뇌가 틀린 답을 낸다.)

**해결.** 성공한 실제 제출을 사용자별 장부 파일에 한 줄씩 남기고, 다음 결정 직전에 「아직 가용
현황에 반영되지 않았을」 제출만큼 그 GPU 타입의 `free` 를 깎아 두뇌에 넘긴다. 한 사용자가 서버
프로세스를 여러 개 띄우는 일이 흔해서(Claude Code 세션마다 하나) 프로세스 메모리가 아니라
`fcntl.flock` 을 건 **파일**이다 — 다른 세션이 방금 낸 잡도 보여야 한다.

**무엇을 수요로 세나**(`pending_demand`, TTL 안의 항목만):

(a) 그 잡이 내 squeue 에서 PENDING/CONFIGURING — 아직 카드를 안 잡았거나 막 잡는 중이다.
(b) RUNNING 인데 `항목.ts >= 스냅샷 수집 시각` — 스냅샷이 제출보다 먼저 찍혀 반영했을 수가 없다.
    `availability.collect()` 는 결과를 캐시하지 않아(매 호출 sinfo·agent 를 새로 읽는다) 같은
    프로세스의 직전 제출이면 보통 거짓이다. 캐시가 생기거나 다른 세션이 이 스냅샷을 찍는 도중에
    제출한 경우를 위한 규칙이다.
(c) squeue 를 못 물으면(None) TTL 안의 항목을 전부 센다(보수적). 호출측이 `squeue_ok=False` 로 남긴다.

큐에 없는 잡(끝났거나 취소됐다)은 세지 않는다.

**알려진 한계.** 배열 잡은 태스크 수가 아니라 제출 한 건(`gpus`)으로 센다(과소). 의존성·보류로
PENDING 인 잡도 (a) 에 걸린다(과대). 어느 쪽이든 TTL(기본 180초)이 지나면 장부에서 빠진다 —
최악이 「그 타입을 TTL 동안 차 있다고 본다」에서 그치도록 수명을 짧게 둔다.

**절대 예외를 올리지 않는다.** 장부는 결정을 돕는 보조 자료다 — 못 읽거나 못 써도 제출은
그대로 진행하고(보정 없이), 사유는 stderr 로그로만 남긴다(stdout 은 MCP 채널이다).

env:
- `SLURM_MCP_INFLIGHT=0` — 전부 끈다(읽지도 쓰지도 않는다). 그 외 값/미설정은 켜짐.
- `SLURM_MCP_INFLIGHT_PATH` — 장부 경로(기본 `~/.cache/slurm-mcp/inflight.jsonl`).
- `SLURM_MCP_INFLIGHT_TTL_S` — 항목 수명(초, 기본 180).
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import time
from pathlib import Path

from .slurmcmd import SlurmUnavailable, run

_log = logging.getLogger(__name__)

SWITCH_ENV = "SLURM_MCP_INFLIGHT"
PATH_ENV = "SLURM_MCP_INFLIGHT_PATH"
TTL_ENV = "SLURM_MCP_INFLIGHT_TTL_S"
DEFAULT_PATH = "~/.cache/slurm-mcp/inflight.jsonl"
DEFAULT_TTL_S = 180.0
DIR_MODE = 0o700
FILE_MODE = 0o600

#: 장부 한 줄의 필드(계약). 순서는 사람이 읽기 좋게 둔 것일 뿐 의미는 없다.
FIELDS = ("ts", "job_id", "gpu_type", "partition", "gpus", "node_hint", "call_id")

#: squeue 조회 형식. 구분자 `|` 는 잡 id·상태·노드 이름에 나오지 않는다.
SQUEUE_FMT = "%i|%T|%N"

#: 아직 카드를 안 잡았거나 막 잡는 중인 상태 — (a) 규칙.
_PENDING_STATES = frozenset({"PENDING", "CONFIGURING"})

#: 배열(`123_4`, `123_[5-9%2]`)·이종(`123+0`) 잡 id 의 앞자리 = sbatch 가 돌려준 id.
_BASE_ID = re.compile(r"^(\d+)")


def enabled() -> bool:
    """`SLURM_MCP_INFLIGHT=0` 이면 False(기본 켜짐)."""
    return os.environ.get(SWITCH_ENV, "").strip() != "0"


def ledger_path() -> Path:
    return Path(os.environ.get(PATH_ENV, "").strip() or DEFAULT_PATH).expanduser()


def ttl_s() -> float:
    """항목 수명(초). 숫자가 아니거나 음수면 기본값 — 오타가 보정을 조용히 끄면 안 된다."""
    raw = os.environ.get(TTL_ENV, "").strip()
    if not raw:
        return DEFAULT_TTL_S
    try:
        val = float(raw)
    except ValueError:
        _log.warning("%s 값이 숫자가 아니라 기본값(%s초)을 씁니다(받은 값: %r)",
                     TTL_ENV, DEFAULT_TTL_S, raw)
        return DEFAULT_TTL_S
    return val if val >= 0 else DEFAULT_TTL_S


def _parse_line(line: str) -> dict | None:
    """장부 한 줄 → 항목. 깨졌거나 필수 필드가 없으면 None(그 줄은 버린다)."""
    try:
        e = json.loads(line)
    except ValueError:
        return None
    if not isinstance(e, dict):
        return None
    ts = e.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return None
    if not e.get("job_id") or not e.get("gpu_type"):
        return None
    try:
        gpus = int(e.get("gpus") or 0)
    except (TypeError, ValueError):
        return None
    if gpus < 1:
        return None
    return {**e, "ts": float(ts), "job_id": str(e["job_id"]), "gpus": gpus}


def _within(entry: dict, now: float, ttl: float) -> bool:
    """TTL 안인가. 시계가 뒤로 간 경우(미래 ts)도 TTL 만큼만 봐준다."""
    age = now - entry["ts"]
    return -ttl <= age <= ttl


def record(*, job_id, gpu_type, partition, gpus, node_hint=None, call_id=None,
           now: float | None = None) -> bool:
    """성공한 실제 제출 한 건을 장부에 남긴다 → 남겼으면 True.

    호출측 책임: dry_run·실패한 sbatch 에서는 **부르지 않는다**. 여기서는 `gpus<1`(CPU 잡)이나
    타입을 모르는 제출(여러 타입을 묶은 파티션 등)을 걸러 낸다 — 어느 타입의 수요인지 모르면
    깎을 곳도 모른다.

    같은 잠금 안에서 TTL 이 지났거나 깨진 줄을 **제자리 재작성**으로 걷어 낸다(파일이 무한히
    자라지 않게). 새 파일로 바꿔치기(os.replace)하지 않는 이유: 다른 프로세스가 옛 inode 의
    잠금을 기다리다 거기에 쓰면 그 줄이 사라진다.
    """
    if not enabled():
        return False
    try:
        gpus = int(gpus)
    except (TypeError, ValueError):
        return False
    if gpus < 1 or not gpu_type or not job_id:
        return False
    now = time.time() if now is None else float(now)
    entry = {"ts": now, "job_id": str(job_id), "gpu_type": str(gpu_type),
             "partition": partition, "gpus": gpus, "node_hint": node_hint, "call_id": call_id}
    new_line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
    path = None
    try:
        path = ledger_path()
        ttl = ttl_s()
        path.parent.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, FILE_MODE)
        with os.fdopen(fd, "r+b") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                lines = fh.read().decode("utf-8", errors="replace").splitlines()
                kept = []
                for ln in lines:
                    e = _parse_line(ln)
                    if e is not None and _within(e, now, ttl):
                        kept.append(ln)
                if len(kept) != len(lines):
                    fh.seek(0)
                    fh.truncate()
                    fh.write("".join(k + "\n" for k in kept).encode("utf-8") + new_line)
                else:
                    fh.seek(0, os.SEEK_END)
                    fh.write(new_line)
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return True
    except Exception:  # noqa: BLE001 — 장부가 제출 경로를 깨면 안 된다
        _log.warning("in-flight 장부에 기록하지 못했습니다(보정 없이 계속): %s", path, exc_info=True)
        return False


def load(now: float | None = None) -> list[dict]:
    """TTL 안의 항목(기록 순서). 꺼져 있거나 파일이 없거나 못 읽으면 []."""
    if not enabled():
        return []
    now = time.time() if now is None else float(now)
    path = None
    try:
        path = ledger_path()
        ttl = ttl_s()
        with open(path, "rb") as fh:
            fcntl.flock(fh, fcntl.LOCK_SH)
            try:
                data = fh.read()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    except FileNotFoundError:
        return []
    except Exception:  # noqa: BLE001
        _log.warning("in-flight 장부를 읽지 못했습니다(보정 없이 계속): %s", path, exc_info=True)
        return []
    out = []
    for ln in data.decode("utf-8", errors="replace").splitlines():
        e = _parse_line(ln)
        if e is not None and _within(e, now, ttl):
            out.append(e)
    return out


def base_job_id(raw: str) -> str:
    """squeue `%i` → sbatch 가 돌려준 id(배열 `_…`·이종 `+…` 접미사를 뗀다)."""
    m = _BASE_ID.match((raw or "").strip())
    return m.group(1) if m else (raw or "").strip()


def parse_squeue(text: str) -> list[dict]:
    """`squeue -h -o "%i|%T|%N"` 출력 → [{job_id(앞자리), raw_id, state, nodelist}]."""
    rows = []
    for ln in (text or "").splitlines():
        if not ln.strip():
            continue
        parts = ln.split("|")
        raw = parts[0].strip()
        rows.append({
            "job_id": base_job_id(raw),
            "raw_id": raw,
            "state": parts[1].strip().upper() if len(parts) > 1 else "",
            "nodelist": parts[2].strip() if len(parts) > 2 else "",
        })
    return rows


def query_squeue(user: str, job_ids, *, runner=None) -> list[dict] | None:
    """내 잡 중 장부에 있는 것들의 현재 상태. **못 물으면 None**(호출측이 보수적으로 센다).

    `runner` 는 `slurmcmd.run` 과 같은 모양(서버가 자기 `run` 을 넘긴다 — 서버 테스트의 가짜가
    그대로 먹게). 잡 id 하나만 물었는데 이미 purge 됐으면 squeue 가 `Invalid job id` 로 rc=1 을
    낸다 — 그건 「끝났다」이지 「못 물었다」가 아니므로 빈 목록으로 본다.
    """
    ids = sorted({str(j) for j in job_ids if str(j).isdigit()}, key=int)
    if not ids:
        return []
    runner = runner or run
    try:
        r = runner("squeue", ["-h", "-u", user, "-j", ",".join(ids), "-o", SQUEUE_FMT])
    except SlurmUnavailable:
        return None
    except Exception:  # noqa: BLE001
        _log.warning("squeue 조회 실패(보수적으로 전부 셉니다)", exc_info=True)
        return None
    if not r.ok:
        if "Invalid job id" in (r.stderr or ""):
            return []
        return None
    return parse_squeue(r.stdout)


def _counted(entries, squeue_rows, snapshot_ts, now, ttl) -> list[dict]:
    """수요로 셀 항목만(순수). 규칙은 모듈 docstring (a)(b)(c)."""
    states: dict[str, set] | None = None
    if squeue_rows is not None:
        states = {}
        for row in squeue_rows:
            states.setdefault(str(row.get("job_id")), set()).add(str(row.get("state", "")).upper())
    out = []
    for e in entries:
        try:
            if not _within(e, now, ttl):
                continue
            if states is None:                       # (c) 모르면 센다
                out.append(e)
                continue
            st = states.get(str(e["job_id"]))
            if not st:                               # 큐에 없다 = 끝났다
                continue
            if st & _PENDING_STATES:                 # (a)
                out.append(e)
            elif "RUNNING" in st and (snapshot_ts is None or e["ts"] >= snapshot_ts):   # (b)
                out.append(e)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def pending_demand(entries, squeue_rows, snapshot_ts, now, ttl) -> dict[str, int]:
    """가용 현황이 아직 반영하지 못했을 내 제출의 GPU 수 — {gpu_type: 장수}(순수).

    squeue_rows 는 `parse_squeue` 의 산출(없으면 None = 못 물었다). snapshot_ts 는 가용 현황
    수집 시각(epoch 초, 모르면 None — 그러면 RUNNING 도 센다).
    """
    demand: dict[str, int] = {}
    for e in _counted(entries, squeue_rows, snapshot_ts, now, ttl):
        demand[e["gpu_type"]] = demand.get(e["gpu_type"], 0) + int(e["gpus"])
    return demand


def node_hints(entries, squeue_rows, snapshot_ts, now, ttl) -> dict[str, list[str]]:
    """수요로 센 항목의 배치 노드(타입별, 기록 순서·중복 없음). `adjust_nodes` 가 먼저 깎을 곳."""
    hints: dict[str, list[str]] = {}
    for e in _counted(entries, squeue_rows, snapshot_ts, now, ttl):
        h = e.get("node_hint")
        if h and h not in hints.setdefault(e["gpu_type"], []):
            hints[e["gpu_type"]].append(h)
    return hints


def adjust_nodes(nodes, demand, hints=None) -> tuple[list[dict], list[dict]]:
    """노드 스냅샷 사본에서 타입별 수요만큼 `free` 를 깎는다 → (새 노드 목록, 조정 내역)(순수).

    free>0 인 그 타입 노드만 깎는다. 제출 때 두뇌가 고른 노드(`hints`)를 먼저, 나머지는 원래
    순서대로. 0 아래로는 내리지 않는다. 조정 내역 = [{node, gpu_type, before, after}].
    원본 `nodes` 는 건드리지 않는다(가용 현황 로그·seen_free 는 실측 그대로 남아야 한다).
    """
    out = [dict(n) for n in nodes]
    adjustments: list[dict] = []
    for gtype, want in (demand or {}).items():
        remaining = int(want or 0)
        if remaining <= 0:
            continue
        pref = list((hints or {}).get(gtype) or [])
        idx = [i for i, n in enumerate(out)
               if n.get("gpu_type") == gtype and int(n.get("free") or 0) > 0]
        idx.sort(key=lambda i: (pref.index(out[i].get("node")) if out[i].get("node") in pref
                                else len(pref), i))
        for i in idx:
            if remaining <= 0:
                break
            before = int(out[i].get("free") or 0)
            take = min(before, remaining)
            out[i]["free"] = before - take
            remaining -= take
            adjustments.append({"node": out[i].get("node"), "gpu_type": gtype,
                                "before": before, "after": before - take})
    return out, adjustments
