#!/usr/bin/env python3
"""MCP 경유 잡의 유휴 반납 감시자 — 잡 **안에서** 도는 자족형 스크립트.

**왜 잡 안인가.** 밖(컨트롤러)에서 보면 「이 잡이 GPU 를 쓰고 있나」를 알 수 없다.
nvidia-smi 는 노드의 **모든** 프로세스를 보여주고(pro6000 은 교수님 vLLM 이 상주한다),
Slurm 은 자원을 배정했다는 사실만 안다. 잡 안에서는 자기 cgroup 을 알 수 있으므로
「이 GPU 프로세스가 내 잡의 것인가」를 PID→cgroup 으로 확실히 가를 수 있다.

**왜 파일 하나인가.** 계산 노드에는 `slurm_mcp` 패키지가 설치돼 있지 않다. 제출 시
`submit.ensure_watchdog()` 가 이 파일 하나를 `~/.slurm-mcp/bin/idle_watch.py` 로 복사하고
(홈은 NFS 라 노드에서 같은 경로로 보인다) 잡 스크립트가 그걸 띄운다. 그래서 여기서는
**stdlib 만 쓰고 패키지를 import 하지 않는다.** 공유본 화이트리스트(`SHARED_FIELDS`)도
사본을 들고 다니며, 본체(`decisions.SHARED_FIELDS`)와 어긋나면 테스트가 잡는다.

**판정(세 조건이 동시에 `minutes` 분 연속)**
  ① 잡 프로세스가 올라간 GPU 의 `utilization.gpu` 가 전 표본에서 `util_thr` 이하.
     잡의 GPU 프로세스가 **아예 없으면** 이 조건은 참이다(카드를 잡아만 둔 잡).
  ② 잡 cgroup 의 `cpu.stat usage_usec` 델타에서 **감시자 자신의 소비를 뺀 값**이
     `cpu_thr_s` 이하. 빼지 않으면 감시자가 자기 CPU 를 보고 "활동 중"이라 오판한다.
  ③ 표본 `ceil(minutes*60/every)` 개가 연속. 한 번이라도 활동이면 카운터는 0으로.

**모르면 유휴가 아니다.** util 값을 못 읽거나 nvidia-smi 가 실패한 표본은 유휴로 세지
않는다(리셋도 하지 않는다). 남의 잡을 죽이는 기능이라 불확실은 항상 「살려둔다」 쪽으로
기운다. nvidia-smi 가 연속 5회 실패하면 감시를 아예 끈다(`idle_watch_disabled`).

I/O 는 보지 않는다 — 이 사이트의 잡 cgroup 에는 io 컨트롤러가 없다(실측:
`cgroup.controllers` = cpuset cpu memory). 없는 신호를 추측으로 채우지 않는다.

**반납은 PID 에 직접 신호를 보낸다.** `scancel --signal=TERM <job>` 은 쓰지 않는다 —
`man scancel` 실측: "By default, signals other than SIGKILL are not sent to the batch step
(the shell script)". 즉 배치 셸과 그 자식(사용자 학습 프로세스)에는 **아무 신호도 가지 않는다.**
`--full` 을 붙이면 반대로 배치 셸·감시자까지 TERM 을 받아 감시자가 유예 뒤 `scancel` 을
부르지 못한다. 그래서 잡 cgroup 의 `user` 하위 PID 에 직접 TERM 을 보내고, 감시자 자신은
**반납에 들어가는 순간부터** SIGTERM·SIGINT·SIGHUP 을 무시해 유예 구간을 살아남는다
(SIGKILL 은 무시 못 하므로 마지막 `scancel` 은 그대로 먹는다).

진단은 **stderr**, 사용자에게 보이는 경고는 **stdout**(= 잡의 `--output` 파일)로 나간다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

NVIDIA_SMI = "/usr/bin/nvidia-smi"
#: 노드의 모든 카드에 올라간 프로세스. 출력 예: `3543167, GPU-a3bc0c01-…, 7164`
QUERY_APPS = ["--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"]
#: 카드별 사용률. 출력 예: `GPU-a3bc0c01-…, 91`
QUERY_UTIL = ["--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"]

SMI_TIMEOUT_S = 20
#: nvidia-smi 실패가 이만큼 연속되면 감시를 끈다. 눈이 없는 채로 계속 돌면
#: 「판정하지 않는 감시자」가 조용히 살아 있게 된다 — 차라리 껐다고 기록한다.
MISSING_LIMIT = 5

#: 🔴 `decisions.SHARED_FIELDS` 의 **사본**. 감시자는 패키지를 import 할 수 없어 들고 다닌다.
#: 본체와 어긋나면 tests/test_idle_watch.py 가 잡는다(공유본에 뭐가 나가는지는 계약이다).
SHARED_FIELDS = (
    "ts", "event", "user", "call_id", "elapsed_ms", "path",
    "decision", "requested_gpu", "gpu_alias", "gpus", "gpu_type", "partition", "node_hint",
    "failed_over", "queued", "queue_if_full", "allow_failover", "failover_scope",
    "candidates", "seen_free", "excluded_nodes", "excluded_detail",
    "dry_run", "job_name", "job_id", "script_sha256", "nodes",
    "idle_minutes", "samples", "gpu_uuids", "util_last", "cpu_delta_s_last",
    "fb_mib", "action", "idle_reason", "n_targets",
    "error_kind", "retry_after_s",
    "inflight_demand", "n_entries", "demand", "adjustments", "squeue_ok",
    "boot_version", "boot_src_sha", "disk_version", "disk_src_sha",
    "interp_summary",
)

FILE_MODE = 0o600
DIR_MODE = 0o700
SHARED_FILE_MODE = 0o644

#: 반납 구간에서만 무시할 신호. 자기 잡에 날아오는 TERM 을 **살아남아야** 유예 뒤
#: scancel 을 부를 수 있다(누가 `scancel --full` 을 쓰면 배치 셸·감시자까지 TERM 을 받는다).
IGNORED_SIGNALS = ("SIGTERM", "SIGINT", "SIGHUP")

# Tracker 가 돌려주는 다음 행동.
ACT_NONE = "none"
ACT_IDLE = "idle"
ACT_DISABLE = "disable"

#: cgroup 경로 구성요소 중 잡을 가리키는 것. 스코프 이름은 노드마다 다르다(실측):
#:   a6000   `0::/system.slice/slurmstepd.scope/job_1409/step_batch/user/task_0`
#:   pro6000 `0::/system.slice/gpu-local-02_slurmstepd.scope/job_1386/step_batch/...`
#: 그래서 경로를 통째로 박지 않고 구성요소를 훑어 `job_<숫자>` 를 찾는다.
_JOB_COMP = re.compile(r"^job_(\d+)$")


# ── 설정 ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class WatchConfig:
    job: str
    call_id: str
    user: str
    job_name: str
    minutes: int
    util_thr: float
    cpu_thr_s: float
    every: int
    grace: int
    action: str
    log: str
    shared: str | None = None
    dry_run: bool = False
    array_job: str = ""      # SLURM_ARRAY_JOB_ID(배열 잡이 아니면 빈 문자열)
    array_task: str = ""     # SLURM_ARRAY_TASK_ID

    def cancel_target(self) -> str:
        """`scancel` 에 넘길 id. 배열 태스크면 `<배열잡>_<태스크>`, 아니면 `job`.

        🔴 배열에서 `SLURM_JOB_ID` 는 태스크마다 다르지만, 태스크 하나는 **배열 원래 레코드의
        id(= SLURM_ARRAY_JOB_ID)를 그대로 물려받는다.** 그 태스크에서 `scancel $SLURM_JOB_ID`
        를 부르면 `scancel <배열잡>` 이 되어 **배열 전체**가 취소된다(Slurm job_array 문서:
        배열 잡 id 만 주면 모든 태스크가 대상). 그래서 배열이면 태스크를 명시한다.
        cgroup 판정(`job_<숫자>`)은 여전히 태스크 고유 `job` 으로 한다.
        """
        if self.array_job and self.array_task:
            return f"{self.array_job}_{self.array_task}"
        return self.job


def parse_args(argv=None) -> WatchConfig:
    ap = argparse.ArgumentParser(
        prog="idle_watch.py",
        description="MCP 경유 잡의 유휴 반납 감시자(잡 안에서 실행된다).")
    ap.add_argument("--job", required=True, help="감시할 SLURM_JOB_ID")
    ap.add_argument("--call-id", default="", help="제출 호출 id(decisions.jsonl 조인 키)")
    ap.add_argument("--user", default="", help="잡 소유 계정")
    ap.add_argument("--job-name", default="", help="잡 이름(회계·필터용)")
    ap.add_argument("--minutes", type=int, default=60, help="이만큼 연속 유휴면 판정")
    ap.add_argument("--util-thr", type=float, default=5.0, help="GPU util(%%) 유휴 임계")
    ap.add_argument("--cpu-thr", type=float, default=2.0, dest="cpu_thr",
                    help="표본당 CPU 소비(초) 유휴 임계")
    ap.add_argument("--every", type=int, default=60, help="표본 간격(초)")
    ap.add_argument("--grace", type=int, default=120, help="TERM 뒤 scancel 까지 유예(초)")
    ap.add_argument("--action", choices=("warn", "cancel"), default="warn")
    ap.add_argument("--log", required=True, help="개인 판정 로그 경로(절대경로)")
    ap.add_argument("--shared", default=None, help="공유 사본 경로(<공유디렉토리>/<계정>.jsonl)")
    ap.add_argument("--array-job", default="", help="SLURM_ARRAY_JOB_ID(배열 잡일 때만)")
    ap.add_argument("--array-task", default="", help="SLURM_ARRAY_TASK_ID(배열 잡일 때만)")
    ap.add_argument("--dry-run", action="store_true",
                    help="판정·기록은 하되 scancel 은 부르지 않는다(리허설)")
    a = ap.parse_args(argv)
    return WatchConfig(
        job=str(a.job), call_id=a.call_id, user=a.user, job_name=a.job_name,
        minutes=max(1, a.minutes), util_thr=a.util_thr, cpu_thr_s=a.cpu_thr,
        every=max(1, a.every), grace=max(0, a.grace), action=a.action,
        log=a.log, shared=a.shared, dry_run=bool(a.dry_run),
        array_job=str(a.array_job or "").strip(), array_task=str(a.array_task or "").strip(),
    )


def samples_needed(minutes: int, every_s: int) -> int:
    """연속 유휴로 셀 표본 수. 올림 — 모자란 시간으로 죽이지 않는다."""
    return max(1, int(math.ceil(minutes * 60.0 / max(1, every_s))))


# ── cgroup / nvidia-smi 파싱 (순수 함수) ──────────────────────────────────────

def find_job_cgroup(proc_cgroup_text: str, cgroup_root: str = "/sys/fs/cgroup"):
    """`/proc/<pid>/cgroup` 내용 → (잡 cgroup 디렉토리, job id). 못 찾으면 None.

    한 줄 형식은 `<hierarchy>:<controllers>:<path>` 라 마지막 콜론 뒤가 경로다.
    경로 구성요소를 앞에서부터 훑어 `job_<숫자>` 를 만나면 **거기까지**가 잡 cgroup 이다.
    """
    for line in (proc_cgroup_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        path = line.split(":", 2)[-1]
        parts = [p for p in path.split("/") if p]
        for i, comp in enumerate(parts):
            m = _JOB_COMP.match(comp)
            if m:
                return Path(cgroup_root).joinpath(*parts[:i + 1]), m.group(1)
    return None


def parse_compute_apps(text: str) -> list:
    """`--query-compute-apps=pid,gpu_uuid,used_memory` 출력 → [(pid, uuid, MiB)].

    메모리 칸은 `[N/A]`/`[Not Supported]` 가 올 수 있다 — 그렇다고 그 프로세스를 버리면
    「GPU 를 쓰는 프로세스가 없다」로 읽혀 유휴 판정이 뒤집힌다. 메모리만 0 으로 둔다.
    """
    out = []
    for line in (text or "").splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        try:
            mib = float(fields[2])
        except ValueError:
            mib = 0.0
        out.append((int(fields[0]), fields[1], mib))
    return out


def parse_gpu_util(text: str) -> dict:
    """`--query-gpu=uuid,utilization.gpu` 출력 → {uuid: util%}.

    값을 못 읽은 카드는 **넣지 않는다.** 호출측이 「모름」으로 보고 유휴로 세지 않는다.
    """
    out = {}
    for line in (text or "").splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2 or not fields[0]:
            continue
        try:
            out[fields[0]] = float(fields[1])
        except ValueError:
            continue
    return out


def pid_in_job(pid: int, job_id: str, proc_root: str = "/proc") -> bool:
    """이 PID 가 내 잡 cgroup 소속인가.

    pro6000 의 nvidia-smi 는 교수님 vLLM 프로세스까지 보여준다 — 이 필터가 없으면
    남의 상주 프로세스를 내 잡의 활동으로 읽는다(그러면 영영 유휴가 아니게 된다).
    읽지 못하면(이미 죽었거나 접근 불가) **내 잡이 아니라고** 본다.
    """
    try:
        text = Path(proc_root, str(pid), "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    needle = "/job_" + str(job_id)
    for line in text.splitlines():
        path = line.split(":", 2)[-1]
        if path.endswith(needle) or (needle + "/") in path:
            return True
    return False


def read_cpu_usage_s(job_cgroup) -> float | None:
    """잡 cgroup 의 누적 CPU 초(`cpu.stat` 의 `usage_usec`). 못 읽으면 None.

    `cpu.stat` 은 0444 라 비특권으로 읽힌다(실측: 첫 줄 `usage_usec 4020025955`).
    """
    try:
        text = Path(job_cgroup, "cpu.stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "usage_usec":
            try:
                return int(parts[1]) / 1e6
            except ValueError:
                return None
    return None


def _is_batch_shell(pid: int, proc_root: str) -> bool:
    """배치 셸(`slurm_script`)인가.

    이걸 죽이면 잡이 **즉시** 끝나 유예가 사라진다 — 사용자 프로세스가 정리할 시간을
    받도록 셸은 남긴다(실측: `/bin/bash /var/spool/slurmd/job01410/slurm_script`,
    `/proc/<pid>/comm` = `slurm_script`).
    """
    try:
        comm = Path(proc_root, str(pid), "comm").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return comm.strip() == "slurm_script"


def job_user_pids(job_cgroup, proc_root: str = "/proc", self_pid=None) -> list:
    """신호를 보낼 대상 = 잡 cgroup **`user` 하위 트리**의 프로세스들(정렬·중복 제거).

    실측 구조:
      `job_1410/step_batch/user/task_0/cgroup.procs` — 사용자 PID 들(여기가 대상)
      `job_1410/step_batch/slurm/cgroup.procs`       — slurmstepd 헬퍼(건드리지 않는다)

    제외: 감시자 자신, 그리고 배치 셸(`slurm_script`).
    """
    self_pid = os.getpid() if self_pid is None else self_pid
    root = Path(job_cgroup)
    out = set()
    try:
        files = sorted(root.rglob("cgroup.procs"))
    except OSError:
        return []
    for f in files:
        try:
            parts = f.relative_to(root).parts
        except ValueError:
            continue
        if "slurm" in parts or "user" not in parts:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for token in text.split():
            if not token.isdigit():
                continue
            pid = int(token)
            if pid == self_pid or _is_batch_shell(pid, proc_root):
                continue
            out.add(pid)
    return sorted(out)


def self_cpu_s() -> float:
    """감시자 자신이 쓴 CPU 초(자식 프로세스 = nvidia-smi 포함).

    감시자도 잡 cgroup 안에서 돌기 때문에 `cpu.stat` 델타에 **자기 소비가 섞인다.**
    60초마다 nvidia-smi 를 두 번 부르는 것만으로도 표본당 수백 ms 가 잡히므로,
    빼지 않으면 임계(기본 2초)를 넘길 수 있고 그러면 영영 유휴 판정이 나지 않는다.
    """
    total = 0.0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        ru = resource.getrusage(who)
        total += ru.ru_utime + ru.ru_stime
    return total


def cpu_delta_s(cpu_now, cpu_prev, self_now, self_prev) -> float | None:
    """표본 구간에서 **잡이** 쓴 CPU 초 = cgroup 델타 − 감시자 자신의 델타.

    둘 중 하나라도 모르면 None(= 판정 불가 표본). 음수는 0 으로 — cgroup 카운터가
    리셋되거나 rusage 가 반올림되면 아주 작은 음수가 나올 수 있다.
    """
    if cpu_now is None or cpu_prev is None:
        return None
    return max(0.0, (cpu_now - cpu_prev) - max(0.0, self_now - self_prev))


# ── 표본·판정 ────────────────────────────────────────────────────────────────

@dataclass
class Sample:
    ts: float
    gpu_uuids: list          # 내 잡 프로세스가 올라간 카드(정렬)
    util_by_uuid: dict       # 그 카드들의 util%(모르는 카드는 빠진다)
    fb_mib: float            # 내 잡 프로세스의 GPU 메모리 합
    cpu_delta_s: float | None
    gpu_idle: bool
    cpu_idle: bool
    is_idle: bool
    missing: str | None = None   # 판정 불가 사유(있으면 세지도 리셋하지도 않는다)


def build_sample(*, ts, apps, util, job_id, cpu_delta, cfg,
                 proc_root: str = "/proc", missing=None) -> Sample:
    """파싱된 nvidia-smi 출력 + CPU 델타 → 표본 하나(순수 함수).

    `apps` 는 노드 **전체**의 GPU 프로세스다 — 여기서 내 잡 cgroup 소속만 남긴다.
    """
    mine = [(pid, uuid, mib) for (pid, uuid, mib) in apps
            if pid_in_job(pid, job_id, proc_root)]
    uuids = sorted({uuid for (_pid, uuid, _mib) in mine})
    fb = sum(mib for (_pid, _uuid, mib) in mine)
    seen = {u: util[u] for u in uuids if u in util}

    gpu_idle = True
    for u in uuids:
        v = util.get(u)
        if v is None or v > cfg.util_thr:
            gpu_idle = False       # 모르는 값도 「유휴 아님」이다(불확실은 살려두는 쪽으로)
            break
    cpu_idle = cpu_delta is not None and cpu_delta <= cfg.cpu_thr_s
    if cpu_delta is None and missing is None:
        missing = "cpu_stat_unreadable"
    return Sample(ts=ts, gpu_uuids=uuids, util_by_uuid=seen, fb_mib=fb,
                  cpu_delta_s=cpu_delta, gpu_idle=gpu_idle, cpu_idle=cpu_idle,
                  is_idle=bool(gpu_idle and cpu_idle and missing is None),
                  missing=missing)


def judge(sample: Sample, cfg: WatchConfig) -> bool:
    """표본 하나가 유휴인가(조건 ①②). 조건 ③ 연속은 `Tracker` 가 센다.

    판정 불가 표본은 유휴가 아니다 — `Tracker` 가 따로 처리한다(세지도 리셋하지도 않음).
    """
    if sample.missing is not None:
        return False
    return bool(sample.gpu_idle and sample.cpu_idle)


@dataclass
class Tracker:
    """연속 유휴 카운터 + 다음 행동 결정."""

    needed: int
    streak: int = 0
    samples: int = 0
    missing_streak: int = 0
    warned: bool = False

    def update(self, sample: Sample, cfg: WatchConfig) -> str:
        self.samples += 1
        if sample.missing is not None:
            # 판정 불가: 유휴로 세지도, 쌓인 연속을 지우지도 않는다. 다만 계속 실패하면 끈다.
            self.missing_streak += 1
            return ACT_DISABLE if self.missing_streak >= MISSING_LIMIT else ACT_NONE
        self.missing_streak = 0
        if not judge(sample, cfg):
            self.streak = 0
            return ACT_NONE
        self.streak += 1
        if self.streak < self.needed or self.warned:
            return ACT_NONE       # warn 정책은 한 번만 알린다 — 재경고는 소음이다
        self.warned = True
        return ACT_IDLE


# ── 기록(개인 로그 + 공유 사본) ───────────────────────────────────────────────

def event_record(event: str, **fields) -> dict:
    """한 줄 스키마: `{"ts": <UTC isoformat>, "event": ..., **fields}` — decisions 와 동일."""
    record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event}
    record.update(fields)
    return record


def event_line(event: str, **fields) -> str:
    return json.dumps(event_record(event, **fields), ensure_ascii=False, default=str) + "\n"


def shared_line(record: dict) -> str:
    """공유 사본 한 줄 — `SHARED_FIELDS` 화이트리스트만. 남의 계정이 읽는 파일이다."""
    return json.dumps({k: record[k] for k in SHARED_FIELDS if k in record},
                      ensure_ascii=False, default=str) + "\n"


def write_line(path, line: str, mode: int = FILE_MODE, err=None,
               dir_mode: int = DIR_MODE) -> bool:
    """O_APPEND 단일 write 로 한 줄 덧붙인다(동시 write 가 섞이지 않는다).

    `os.open` 의 mode 는 **생성 시점에만, umask 를 통과해서** 적용된다 — umask 077 인
    계정이 공유 사본을 먼저 만들면 0600 이 되어 수집자가 못 읽는다. 그래서 만든 뒤
    모드가 다르면 맞춘다(`decisions._append` 와 같은 처리).

    실패해도 예외를 올리지 않되 **조용히 넘어가지도 않는다** — 사유를 stderr 로 남긴다.
    로그를 못 써도 경고·반납 자체는 계속해야 한다(기록 실패가 감시를 멈추면 안 된다).
    """
    err = sys.stderr if err is None else err
    try:
        p = Path(path)
        if not p.parent.is_dir():
            os.makedirs(str(p.parent), mode=dir_mode, exist_ok=True)
        fd = os.open(str(p), os.O_WRONLY | os.O_APPEND | os.O_CREAT, mode)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        try:
            if (os.stat(str(p)).st_mode & 0o777) != mode:
                os.chmod(str(p), mode)
        except OSError:
            pass          # 남이 만든 파일이라 못 바꿀 수도 있다 — 기록 자체는 성공했다
        return True
    except OSError as exc:
        print("[slurm-mcp] idle_watch: 로그 기록 실패(%s): %s" % (path, exc), file=err)
        return False


def emit(cfg: WatchConfig, event: str, *, err=None, **fields) -> dict:
    """이벤트 한 건을 개인 로그에, 공유 경로가 있으면 사본도."""
    record = event_record(event, user=cfg.user, call_id=cfg.call_id, job_id=cfg.job,
                          job_name=cfg.job_name, path="watchdog", dry_run=cfg.dry_run,
                          **fields)
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    write_line(cfg.log, line, FILE_MODE, err=err)
    if cfg.shared:
        # 🔴 공유 디렉토리는 사이트가 만든다 — 없다고 0700 으로 만들면 수집자가 못 읽는다.
        #    여기서 모드를 강제하지 않는다(`decisions.log_decision` 과 같은 규약).
        write_line(cfg.shared, shared_line(record), SHARED_FILE_MODE, err=err, dir_mode=0o777)
    return record


# ── 실행 ─────────────────────────────────────────────────────────────────────

def _read_text(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _smi(run, args, err):
    """nvidia-smi 한 번. (출력, None) 또는 (None, 사유)."""
    try:
        proc = run([NVIDIA_SMI] + list(args), stdout=subprocess.PIPE,
                   stderr=subprocess.PIPE, timeout=SMI_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 — 타임아웃·바이너리 부재 등 전부 같은 취급
        print("[slurm-mcp] idle_watch: nvidia-smi 실행 실패: %r" % (exc,), file=err)
        return None, "nvidia_smi_failed"
    rc = getattr(proc, "returncode", 1)
    if rc != 0:
        print("[slurm-mcp] idle_watch: nvidia-smi rc=%s" % (rc,), file=err)
        return None, "nvidia_smi_failed"
    out = getattr(proc, "stdout", "") or ""
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return out, None


def _policy_fields(cfg: WatchConfig) -> dict:
    return {"minutes": cfg.minutes, "util_thr": cfg.util_thr, "cpu_thr_s": cfg.cpu_thr_s,
            "every": cfg.every, "grace": cfg.grace}


def _idle_fields(cfg: WatchConfig, tracker: Tracker, sample: Sample) -> dict:
    return {
        "idle_minutes": cfg.minutes,
        "samples": tracker.samples,
        "gpu_uuids": list(sample.gpu_uuids),
        "util_last": dict(sample.util_by_uuid) if sample.util_by_uuid else None,
        "cpu_delta_s_last": sample.cpu_delta_s,
        "fb_mib": sample.fb_mib,
        "action": cfg.action,
        "policy": _policy_fields(cfg),
    }


def warning_lines(cfg: WatchConfig) -> list:
    """잡 stdout 에 나갈 경고. 사용자가 여기서 **끄는 법**까지 읽을 수 있어야 한다."""
    first = ("[slurm-mcp] 이 잡은 {m}분 동안 GPU·CPU 모두 유휴였습니다"
             "(GPU util ≤{u:g}%, CPU ≤{c:g}s/표본). 정책: {a}. "
             "끄려면 submit_job(idle_reclaim=False).").format(
                 m=cfg.minutes, u=cfg.util_thr, c=cfg.cpu_thr_s, a=cfg.action)
    if cfg.action != "cancel":
        return [first]
    return [first, "[slurm-mcp] {g}초 뒤 scancel 합니다.".format(g=cfg.grace)]


def _ignore_job_signals(setsignal, err) -> None:
    """감시자가 자기 잡의 종료 신호를 무시하게 한다. **반납을 시작할 때만 부른다.**

    유예(`grace_s`) 동안 살아남아야 마지막 `scancel` 을 부를 수 있다. SIGKILL 은 무시할
    수 없으므로 그 `scancel`(기본 SIGKILL)은 감시자에게도 그대로 먹는다 — 의도한 대로다.

    🔴 프로세스 시작 시점에 걸지 않는 이유: 그러면 **정상적으로 끝나는 잡**에도 값이 붙는다.
    잡이 끝나면 slurmstepd 가 cgroup 에 TERM 을 보내는데, 감시자가 그걸 무시하면 `KillWait`
    (기본 30초) 뒤 SIGKILL 이 올 때까지 잡이 COMPLETING 에 머문다 — MCP 로 제출한 모든 잡에
    지연을 얹게 된다. 보호가 필요한 구간은 TERM 을 우리가 쏘기 시작한 뒤부터다.
    """
    for name in IGNORED_SIGNALS:
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            setsignal(sig, signal.SIG_IGN)
        except (OSError, ValueError) as exc:
            print("[slurm-mcp] idle_watch: %s 무시 설정 실패: %s" % (name, exc), file=err)


def _cancel(cfg: WatchConfig, targets, *, run, sleep, kill, setsignal, err) -> None:
    """사용자 프로세스에 TERM → `grace_s` 대기 → `scancel <job>`(기본 SIGKILL).

    배열 태스크면 `<job>` 은 `<배열잡>_<태스크>` 다(`WatchConfig.cancel_target`) — 배열
    전체가 아니라 **이 태스크만** 취소한다.

    🔴 `scancel --signal=TERM <job>` 을 쓰지 않는다. `man scancel` 실측: "By default,
    signals other than SIGKILL are not sent to the batch step (the shell script)" —
    배치 셸과 그 자식(= 실제 학습 프로세스)에는 **아무 신호도 가지 않아** 유예가 무의미해진다.
    `--full` 은 반대로 감시자까지 죽여 유예 뒤 scancel 을 못 부르게 만든다. 그래서 신호는
    우리가 PID 에 직접 보낸다.

    **이벤트(`idle_cancel`)는 호출 전에 이미 남겼다** — 죽은 뒤에는 남길 기회가 없다.
    """
    err = sys.stderr if err is None else err      # 진단은 언제나 stderr 로(잡 stdout 오염 금지)
    if cfg.dry_run:
        print("[slurm-mcp] idle_watch: dry-run 이라 신호·scancel 을 보내지 않습니다"
              "(대상 %d개, job=%s)" % (len(targets), cfg.job), file=err)
        return
    # 여기서부터 유예가 끝날 때까지는 죽지 않아야 한다(사용자 프로세스가 죽으면 배치 셸이
    # 끝나고 slurmstepd 가 스텝 전체에 TERM 을 쏜다 — 그때 같이 죽으면 scancel 을 못 부른다).
    _ignore_job_signals(setsignal, err)
    sent = gone = denied = 0
    for pid in targets:
        try:
            kill(pid, signal.SIGTERM)
            sent += 1
        except ProcessLookupError:
            gone += 1        # 방금 끝난 프로세스 — 정상이다
        except PermissionError:
            denied += 1      # 남의 프로세스가 섞여 있다는 뜻이라 세어만 둔다
        except OSError as exc:
            print("[slurm-mcp] idle_watch: kill(%d) 실패: %s" % (pid, exc), file=err)
    print("[slurm-mcp] idle_watch: TERM 전송 %d건(이미 종료 %d, 권한 거부 %d)"
          % (sent, gone, denied), file=err)
    sleep(cfg.grace)
    try:
        run(["scancel", cfg.cancel_target()], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=SMI_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 — 취소 실패도 감시자를 죽이지 않는다
        print("[slurm-mcp] idle_watch: scancel 실패: %r" % (exc,), file=err)


def main(argv=None, *, run=subprocess.run, sleep=time.sleep, now=time.time,
         cpu_self=self_cpu_s, kill=os.kill, setsignal=signal.signal,
         proc_cgroup_path="/proc/self/cgroup", cgroup_root="/sys/fs/cgroup",
         proc_root="/proc", out=None, err=None, max_samples=None) -> int:
    """감시 루프. 외부 의존(명령 실행·시계·경로)은 전부 주입 가능하다(테스트용).

    `max_samples` 는 표본 수 상한이다 — 평상시 None(잡이 끝나면 slurmstepd 가 감시자를
    같이 죽인다). 잡 cgroup 디렉토리가 사라지면 조용히 0 으로 끝낸다.
    """
    cfg = parse_args(argv)
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    found = find_job_cgroup(_read_text(proc_cgroup_path), cgroup_root)
    if found is None or found[1] != cfg.job:
        # 추측하지 않는다 — 어느 cgroup 을 보는지 모르는 채로 감시하면 남의 잡을 죽일 수 있다.
        emit(cfg, "idle_watch_disabled", err=err, idle_reason="no_cgroup", samples=0,
             action=cfg.action, policy=_policy_fields(cfg),
             found_job=(found[1] if found else None))
        print("[slurm-mcp] idle_watch: 잡 cgroup(job_%s)을 찾지 못해 감시를 끕니다." % cfg.job,
              file=err)
        return 0
    job_cgroup = found[0]
    # 부착 기록(0.4.4) — 경고·취소·포기만 남기면 「붙었는데 조건을 안 맞았다」와 「안 붙었다」가 로그상 같다.
    # 감시 커버리지(도구 경유 잡 중 감시자가 실제로 돈 잡)를 세려면 시작을 한 줄 남겨야 한다.
    emit(cfg, "idle_watch_started", err=err, idle_minutes=cfg.minutes, samples=0,
         action=cfg.action, policy=_policy_fields(cfg))

    tracker = Tracker(needed=samples_needed(cfg.minutes, cfg.every))
    prev_cpu = read_cpu_usage_s(job_cgroup)   # 첫 표본은 기준선만 잡는다(판정하지 않음)
    prev_self = cpu_self()
    n = 0
    while max_samples is None or n < max_samples:
        sleep(cfg.every)
        n += 1
        if not job_cgroup.is_dir():
            return 0                          # 잡이 끝났다 — 조용히 물러난다
        apps_text, miss = _smi(run, QUERY_APPS, err)
        util_text, miss2 = _smi(run, QUERY_UTIL, err)
        cpu_now, self_now = read_cpu_usage_s(job_cgroup), cpu_self()
        sample = build_sample(
            ts=now(), apps=parse_compute_apps(apps_text), util=parse_gpu_util(util_text),
            job_id=cfg.job, cpu_delta=cpu_delta_s(cpu_now, prev_cpu, self_now, prev_self),
            cfg=cfg, proc_root=proc_root, missing=miss or miss2,
        )
        prev_cpu, prev_self = cpu_now, self_now

        act = tracker.update(sample, cfg)
        if act == ACT_DISABLE:
            emit(cfg, "idle_watch_disabled", err=err,
                 idle_reason=sample.missing or "unknown", samples=tracker.samples,
                 action=cfg.action, policy=_policy_fields(cfg))
            print("[slurm-mcp] idle_watch: 표본을 %d회 연속 읽지 못해 감시를 끕니다(%s)."
                  % (MISSING_LIMIT, sample.missing), file=err)
            return 0
        if act != ACT_IDLE:
            continue

        emit(cfg, "idle_warn", err=err, **_idle_fields(cfg, tracker, sample))
        for line in warning_lines(cfg):
            print(line, file=out, flush=True)
        if cfg.action == "cancel":
            # 대상 수를 먼저 센다 — 이벤트에 `n_targets` 가 있어야 사후에 "무엇을 죽였나"를 안다.
            targets = job_user_pids(job_cgroup, proc_root)
            emit(cfg, "idle_cancel", err=err, n_targets=len(targets),
                 **_idle_fields(cfg, tracker, sample))
            _cancel(cfg, targets, run=run, sleep=sleep, kill=kill,
                    setsignal=setsignal, err=err)
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
