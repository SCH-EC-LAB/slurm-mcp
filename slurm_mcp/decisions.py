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

v0.3(2026-09-17) 확장: 잡 안에서 도는 유휴 반납 감시자(`idle_watch.py`)가 **같은 스키마로**
같은 파일에 append 한다. 감시자는 노드에서 패키지 없이 파일 하나로 돌기 때문에 이 모듈을
import 하지 못하고 화이트리스트 사본을 들고 다닌다(어긋나면 테스트가 잡는다).

- `idle_watch_started` — 잡 cgroup 을 찾아 감시를 시작했다(0.4.4). 커버리지를 세는 근거 — 이게 없으면
  「붙었는데 조건을 안 맞았다」와 「안 붙었다」가 구별되지 않는다.
- `idle_warn` — 세 조건이 `minutes` 분 연속 성립해 유휴로 판정. 잡 stdout 에도 경고 한 줄.
- `idle_cancel` — 정책이 `cancel` 일 때, **scancel 을 부르기 전에** 남긴다(죽은 뒤에는 못 남긴다).
- `idle_watch_disabled` — 감시를 포기했다. `idle_reason` 에 사유(`no_cgroup`·`nvidia_smi_failed`).

공통 필드: `user`·`call_id`·`job_id`·`job_name`·`path="watchdog"`.

env:
- `SLURM_MCP_DECISIONS=0` — 기록 끄기(그 외 값/미설정은 켜짐). 감시자는 이 스위치를 보지
  않는다 — 잡을 죽였다는 기록은 관측이 아니라 **감사 흔적**이라 지울 수 없어야 한다.
- `SLURM_MCP_DECISIONS_DIR` — 로그 디렉토리 재정의(기본 `~/.slurm-mcp`). 테스트용.
"""
from __future__ import annotations

import getpass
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

# ── 공유 사본(사이트 수집용) ─────────────────────────────────────────────────
# 개인 로그는 홈에 0600 으로 쌓인다 — **본인만 읽는다.** 그래서 여러 사람이 쓰는
# 사이트에서는 "MCP 계층에서 실제로 몇 건의 배치 사건이 있었나"를 아무도 셀 수 없었다
# (2026-09-09 발견: 다른 계정의 로그를 못 읽으니 관리자도 집계 불가).
# 해결: 사이트가 공유 디렉토리를 지정하면 **같은 이벤트의 축약 사본**을 거기에도 남긴다.
#   <공유>/<계정>.jsonl  (파일 0644, 각자 자기 파일에만 append)
# 개인 로그는 그대로 두고 형식도 바꾸지 않는다 — 공유본은 추가일 뿐이다.
SITE_CONFIG_PATH = "/etc/slurm-mcp/site.json"   # root 가 관리. 한 번 두면 전 계정에 적용된다
SHARED_ENV = "SLURM_MCP_DECISIONS_SHARED_DIR"   # 이 환경변수가 사이트 설정을 이긴다(테스트·임시)
SHARED_OFF_ENV = "SLURM_MCP_DECISIONS_SHARED"   # "0" 이면 공유본만 끈다(개인 로그는 계속)
SHARED_FILE_MODE = 0o644                        # 수집자가 읽어야 한다

#: 🔴 공유본에 넣는 필드 **화이트리스트**. 남의 계정이 읽을 수 있는 파일이므로
#: 「무엇이 나가는가」를 목록으로 고정한다. 명령·스크립트 본문은 애초에 로그에 없고
#: (해시만 남는다), 사용자가 친 경로가 섞일 수 있는 필드(`hit`·`rejections`·`message`)는
#: 여기서 뺀다 — 대신 개수만 남겨 「거부가 있었다」는 사실은 셀 수 있게 한다.
#: 유휴 반납(idle reclaim) 이벤트가 추가로 싣는 필드. 전부 숫자·열거값·GPU UUID 라
#: 사용자가 친 경로·명령이 섞일 자리가 없다.
#: 🔴 `reason` 을 쓰지 않고 `idle_reason` 으로 이름을 가른 이유: 기존 이벤트(placement·
#: infeasible)의 `reason` 에는 사람이 읽는 문장이 들어가는데, 그 이름을 공유 화이트리스트에
#: 올리면 **기존 이벤트의 문장까지 공유본으로 새어 나간다.** 이름이 같으면 필터가 못 가른다.
IDLE_SHARED_FIELDS = (
    "idle_minutes", "samples", "gpu_uuids", "util_last", "cpu_delta_s_last",
    "fb_mib", "action", "idle_reason", "n_targets",
)

#: 제출 실패의 **원인 분류**와 재시도 대기(초). 열거값 하나와 정수 하나라 사람이 쓴
#: 문장·경로가 샐 자리가 없다 — 그래서 자유 문장인 `error` 는 계속 공유하지 않으면서도
#: 「차단(rate_limited)인가 sbatch 오류인가」는 남의 계정에서도 셀 수 있다.
#: (2026-09-23: 공유 로그에 `submit_failed` 만 있고 원인이 없어, 스윕이 차단돼 잡 2건을
#:  잃은 사고의 사후 분석이 이벤트 시각 추정에 의존했다.)
FAILURE_SHARED_FIELDS = ("error_kind", "retry_after_s")

#: 자기 제출 기억(`inflight_adjust` 이벤트, placement·all_full 의 `inflight_demand`). GPU 타입·노드
#: 이름·장수·참거짓뿐이라 사용자가 친 경로·명령이 섞일 자리가 없다 — 「연달아 낸 잡 보정이 실제로
#: 몇 번, 어느 노드에서 일어났나」를 남의 계정에서도 셀 수 있게 싣는다.
#: 🔴 `demand`·`adjustments` 처럼 흔한 이름이다 — 이 이름에 문장·경로를 담는 이벤트를 새로 만들지
#: 말 것(`reason` 과 같은 함정: 이름이 같으면 필터가 못 가른다).
INFLIGHT_SHARED_FIELDS = ("inflight_demand", "n_entries", "demand", "adjustments", "squeue_ok")

#: 버전 불일치(`stale_server`) — 판 문자열과 16자리 소스 해시뿐. 같은 이벤트의 `pkg_dir`(설치 경로)은
#: 싣지 않는다.
STALE_SHARED_FIELDS = ("boot_version", "boot_src_sha", "disk_version", "disk_src_sha")

#: 인터프리터 확인 — 원본 `interp_check` 에는 사용자가 친 venv 경로와 따라간 링크 경로가 들어 있어
#: **싣지 않는다.** 대신 개수·노드 이름·건너뛴 사유(열거값)만 담은 `interp_summary`
#: (`interp.share_summary`)를 싣는다.
INTERP_SHARED_FIELDS = ("interp_summary",)

SHARED_FIELDS = (
    "ts", "event", "user", "call_id", "elapsed_ms", "path",
    "decision", "requested_gpu", "gpu_alias", "gpus", "gpu_type", "partition", "node_hint",
    "failed_over", "queued", "queue_if_full", "allow_failover", "failover_scope",
    "candidates", "seen_free", "excluded_nodes", "excluded_detail",
    "dry_run", "job_name", "job_id", "script_sha256", "nodes",
) + IDLE_SHARED_FIELDS + FAILURE_SHARED_FIELDS + INFLIGHT_SHARED_FIELDS + STALE_SHARED_FIELDS \
    + INTERP_SHARED_FIELDS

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


def _site_config() -> dict:
    """사이트 공통 설정(`/etc/slurm-mcp/site.json`). 없거나 깨졌으면 빈 dict."""
    try:
        with open(SITE_CONFIG_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 — 설정이 없는 사이트가 정상이다
        return {}


def shared_dir() -> Path | None:
    """공유 사본 디렉토리. 설정이 없거나 꺼져 있으면 None."""
    if os.environ.get(SHARED_OFF_ENV, "").strip() == "0":
        return None
    raw = os.environ.get(SHARED_ENV, "").strip() or _site_config().get("shared_decisions_dir") or ""
    return Path(str(raw)).expanduser() if raw else None


def safe_user(who) -> str:
    """공유본 파일명에 쓸 계정 이름. 경로 구분자·메타문자를 지워 traversal 을 막고,
    앞의 점도 턴다(숨김 파일이 되면 수집 스크립트에서 빠진다).

    `submit_job` 이 잡 안의 감시자에게 넘길 공유본 경로를 만들 때도 **같은 규칙**을 써야
    한다 — 한 계정이 두 파일에 나눠 쓰면 수집이 한쪽을 놓친다.
    """
    return "".join(c for c in str(who) if c.isalnum() or c in "._-").lstrip(".") or "unknown"


def shared_record(record: dict) -> dict:
    """공유본 한 줄 — 화이트리스트 필드만. 거부·가드는 개수/여부로만 남긴다."""
    out = {k: record[k] for k in SHARED_FIELDS if k in record}
    if "rejections" in record:
        try:
            out["rejections_n"] = len(record["rejections"])
        except Exception:  # noqa: BLE001
            out["rejections_n"] = None
    if record.get("event") == "guard":
        out["guard_hit"] = True     # 어떤 경로에 걸렸는지는 남기지 않는다
    return out


def _append(path: Path, line: str, dir_mode: int, file_mode: int) -> None:
    """O_APPEND 단일 write. 동시에 여러 세션이 써도 줄이 섞이지 않는다."""
    path.parent.mkdir(mode=dir_mode, parents=True, exist_ok=True)
    _chmod(path.parent, dir_mode)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, file_mode)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)
    _chmod(path, file_mode)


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

        _append(log_dir() / FILENAME, line, DIR_MODE, FILE_MODE)
    except Exception:  # noqa: BLE001 — 관측 로그가 판정을 깨면 안 된다(설계 불변식)
        _log.debug("decisions 로그 기록 실패(무시)", exc_info=True)

    # 공유 사본은 **따로** try 한다 — 공유 디렉토리가 없거나 권한이 막혀도 개인 로그는 남는다.
    try:
        d = shared_dir()
        if d is not None:
            safe = safe_user(record.get("user") or getpass.getuser())
            shared_line = json.dumps(shared_record(record), ensure_ascii=False, default=str) + "\n"
            # 디렉토리는 사이트가 만든다(1777 등). 여기서 mode 를 강제하지 않는다 — 남의 것을 건드리지 않게.
            d.mkdir(parents=True, exist_ok=True)
            _append(d / f"{safe}.jsonl", shared_line, 0o777, SHARED_FILE_MODE)
    except Exception:  # noqa: BLE001
        _log.debug("decisions 공유 사본 기록 실패(무시)", exc_info=True)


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
    submitted / submit_failed / inflight_adjust / stale_server. 공통 필드 `call_id`(호출 단위 조인
    키)·`user`·`path`(brain|escape). `placement` 는 결정을, 나머지는 그 결정의 결과를 남긴다. 실험
    메타(팔·과제·상태)는 여기 없다 — `job_name` 접두사로 런처가 인코딩한다(MCP 는 실험을 모른다).

    - `stale_server` — 제출과 무관하다(`call_id` 없음, `path="server"`). 디스크의 패키지가 이
      프로세스의 기동 판과 달라졌음을 **프로세스당 처음 한 번** 남긴다(`staleness.py`):
      `boot_version`·`boot_src_sha`·`disk_version`·`disk_src_sha`·`pid`·`pkg_dir`. 공유본에는 판·해시
      네 개만 나간다(`STALE_SHARED_FIELDS`).

    - `inflight_adjust` — 두뇌 경로가 결정 **직전에** 남긴다(같은 `call_id`). 가용 현황에 아직 안
      보이는 내 직전 제출(`inflight.py`) 때문에 free 를 깎았다: `n_entries`(TTL 안 장부 항목 수)·
      `demand`({gpu_type: 장수})·`adjustments`([{node, gpu_type, before, after}])·`squeue_ok`
      (False 면 squeue 를 못 물어 장부를 전부 셌다). 수요가 없으면 남기지 않는다. `placement`·
      `all_full` 에는 같은 수요가 `inflight_demand` 로 실린다(없으면 None). `seen_free` 는 보정
      **전** 실측이다 — 두뇌가 실제로 본 노드별 free 는 `seen_free.by_node` 에 `adjustments` 의
      `after` 를 덮어쓴 값이다. 이 필드들은 공유본에도 나간다(`INFLIGHT_SHARED_FIELDS`).

    - 두뇌 경로의 `requested_gpu` 는 **정규화된** 이름(정책 이름 또는 any)이다(0.4.2). 사람이 친 표기가
      달랐으면(`PRO6000`·`rtxpro6000`·`local` 등) 원래 표기를 `gpu_alias` 로 싣는다(같을 땐 필드 없음).
      GPU 이름 표기뿐이라 공유본에도 나간다.

    - `placement`(두 경로)의 `interp_check` — 인터프리터 부재 확인 요약(`interp.check_script`,
      꺼져 있으면 None): `candidates`·`nodes`·`node_local`·`shared_missing`·`missing`·`unknown`·
      `skipped` 등. 사용자 경로가 들어 있어 공유 사본 화이트리스트에는 넣지 않는다. 같은 이벤트의
      `interp_summary`(개수·노드 이름·`skipped` 만, `interp.share_summary`)가 대신 공유본에 나간다.
    """
    try:
        log_decision(event, dict(fields))
    except Exception:  # noqa: BLE001
        pass
