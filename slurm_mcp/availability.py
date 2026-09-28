"""GPU 가용성 수집·병합 (v2 컷오버 전 SSH squatter 방어).

free 판정 = **Slurm GresUsed AND :7777 nvidia-smi agent 교차확인**. Slurm만 보면
누군가 SSH로 직접 GPU를 점유해도(cgroup 밖이라 Slurm은 모름) idle로 오판할 수 있다.
agent(각 GPU 노드의 nvidia-smi 폴링 HTTP)를 같이 봐서, agent가 "Slurm이 모르는
점유"를 발견하면 그 노드는 통째로 배정 후보에서 제외한다(ssh_occupied=True, free=0).

**ConstrainDevices=yes 실측 확정**(cgroup v2, task/cgroup): Slurm이 할당한 잡끼리는
GPU device가 격리된다. 그래서 "Slurm이 아는 사용량(used)"만큼은 agent가 뭐라 하든
안전하게 걷어낸 나머지를 배치 후보로 인정한다(부분점유 신뢰). agent가 Slurm이 모르는
추가 점유(busy_gpus > used)를 보고할 때만 squatter로 간주 — 이 초과분은 cgroup 밖의
SSH 직접 실행일 수밖에 없고, 어느 물리 GPU인지 agent가 지목하지 않으므로(agent는
gpu_idx만 주고 Slurm 할당과의 매핑을 안 함) 노드 전체를 배제하는 게 유일한 안전한 선택.

**fail-closed가 기본.** agent가 응답 안 하거나(방화벽/agent 다운) nvml_ok=False면
교차확인이 원천적으로 불가능하다 — 컷오버(pam_slurm_adopt 등 거버넌스 트랙) 전까지는
이 agent 교차확인이 SSH 점유를 잡아낼 유일한 수단이라, 확인 못 하면 자원 낭비보다
안전(free=0)을 택한다. `SLURM_MCP_ALLOW_SLURM_ONLY=1`로 완화 가능(confidence로 항상
구분 노출: 'both'/'slurm-only'/'none').

다인 사용 함의: agent 좌표는 라이브 gpu-monitor 봇의 `.env`/`GPU_AGENTS`를 절대 읽지
않는다(완전 독립 도구, IP 하드코딩 금지) — `SLURM_MCP_GPU_AGENTS` 자체 env로만 구성.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, decisions, parse, placement
from .config import Policy
from .slurmcmd import run

AGENT_IDLE_VRAM_PCT = float(os.environ.get("SLURM_MCP_AGENT_IDLE_VRAM_PCT", "5"))
AGENT_TIMEOUT = float(os.environ.get("SLURM_MCP_AGENT_TIMEOUT", "1.5"))

# sinfo StateLong 값 중 "스케줄 가능"으로 취급할 프리픽스. 그 외(down/drain/fail/
# maint 등)는 agent 교차확인과 무관하게 free=0 — 애초에 잡을 못 올린다.
_ACTIVE_STATE_PREFIXES = ("idle", "mix", "alloc")


def _state_is_active(state: str) -> bool:
    return (state or "").strip().lower().startswith(_ACTIVE_STATE_PREFIXES)


def agent_map(nodes: list[str]) -> dict[str, str]:
    """노드명 → agent URL.

    env `SLURM_MCP_GPU_AGENTS="node-a=http://node-a:7777,..."` (콤마
    구분 node=url)로 명시한 노드는 그 URL, 명시 안 된 노드는 f"http://{node}:7777"
    로 유도한다. 라이브 봇의 GPU_AGENTS/.env는 참조하지 않는다(독립 도구).
    """
    raw = os.environ.get("SLURM_MCP_GPU_AGENTS", "")
    explicit: dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        node, _, url = pair.partition("=")
        node = node.strip()
        url = url.strip().rstrip("/")
        if node and url:
            explicit[node] = url
    return {node: explicit.get(node, f"http://{node}:7777") for node in nodes}


def fetch_agent(url: str) -> dict | None:
    """agent `{url}/gpus`를 GET(stdlib urllib, 신규 의존성 없음).

    JSON 파싱 실패/타임아웃/HTTP 오류/그 외 예외는 전부 None(fail-closed 판정은
    merge_free 몫 — 여기서는 "확인 불가"만 알린다).
    """
    try:
        with urllib.request.urlopen(f"{url}/gpus", timeout=AGENT_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _agent_busy_gpus(agent: dict) -> int:
    gpus = agent.get("gpus") or []
    return sum(
        1 for g in gpus
        if g.get("processes") or (g.get("vram_pct") or 0) >= AGENT_IDLE_VRAM_PCT
    )


def merge_free(slurm_rows: list[dict], agents: dict[str, dict | None],
               *, allow_slurm_only: bool = False, policy: Policy | None = None) -> dict:
    """Slurm sinfo 행 + agent 응답을 병합해 실제 배치 가능 GPU를 판정(순수 함수).

    `policy`는 GRES 타입 별칭(예 `rtxpro6000`→`pro6000`)과 파티션 이름을 정한다.
    안 주면 프로세스 정책(정책 파일 → sinfo 자동 발견)을 쓴다. 자동 발견이면
    GRES 타입명이 그대로 사용자향 이름이 되므로 별칭 경고는 나오지 않는다.
    """
    pol = policy or config.get_policy(slurm_rows)
    warnings: list[str] = []
    nodes: list[dict] = []
    raw_partition_by_type: dict[str, str] = {}
    seen: set[str] = set()

    for row in slurm_rows:
        node = row.get("node", "")
        if not node or node in seen:
            continue
        seen.add(node)

        gres: dict = row.get("gres") or {}
        if not gres:
            continue  # GPU 없는 노드는 결과에서 제외

        gres_used: dict = row.get("gres_used") or {}
        # 현재 클러스터는 노드당 gpu gres 타입 1개(실측 확정). 다중 타입은 미지원.
        raw_type, total = next(iter(gres.items()))
        used = gres_used.get(raw_type, 0)

        gpu_type = pol.type_of_gres(raw_type) or raw_type
        if pol.type_of_gres(raw_type) is None:
            warnings.append(f"{node}: 미지 GPU gres 타입 '{raw_type}', 이름 그대로 사용")
        raw_partition_by_type.setdefault(gpu_type, row.get("partition", ""))

        state = row.get("state", "")
        slurm_free = max(total - used, 0)

        if not _state_is_active(state):
            # down/drain/fail/maint 등 — 스케줄 불가이니 agent 교차확인 자체가 무의미.
            nodes.append({
                "node": node, "gpu_type": gpu_type, "total": total,
                "slurm_free": slurm_free, "free": 0, "state": state,
                "confidence": "none", "ssh_occupied": False,
            })
            continue

        agent = agents.get(node)
        if agent and agent.get("nvml_ok"):
            busy_gpus = _agent_busy_gpus(agent)
            # 🔑 Slurm 관리 밖 카드 차감.
            # 에이전트는 노드의 **물리** GPU 를 전부 세지만, Slurm 이 스케줄하는 건 gres.conf 에
            # 선언된 것뿐이다. 둘이 다르면 그 차이는 "Slurm 이 애초에 배정할 수 없는 카드"이므로
            # squatter 판정에서 빼야 한다. 안 빼면 관리 밖 카드 한 장이 노드 전체를 버린다 —
            # 물리 2·선언 1 인 노드에서 상주 서비스가 한 장을 쥐면 busy(1) > used(0) 이 되어
            # **비어 있는 나머지 한 장까지** 배치 후보에서 빠진다.
            #
            # 어느 카드인지 식별하지 않는 이유: 에이전트 gpu_idx(NVML 열거순 = PCI 오름차순)와
            # Slurm GRES 인덱스(gres.conf File= 순 = /dev/nvidiaN minor)는 **서로 다른 체계**이고
            # 실제로 역전된 노드가 있다(NVML 0 ↔ /dev/nvidia1). 인덱스로 맞추면 정반대 카드를
            # 가리키므로, 식별 없이 **개수만으로** 판정한다.
            physical = len(agent.get("gpus") or [])
            unmanaged = max(0, physical - total)
            busy_in_pool = max(0, busy_gpus - unmanaged)
            if unmanaged:
                warnings.append(
                    f"{node}: 물리 {physical}장 중 {unmanaged}장은 Slurm 관리 밖"
                    "(gres.conf 미선언) — squatter 판정에서 차감."
                )
            if busy_in_pool > used:
                free = 0
                confidence = "both"
                ssh_occupied = True
                detail = f"agent busy={busy_gpus}"
                if unmanaged:
                    detail += f", 관리 밖 {unmanaged} 차감 → {busy_in_pool}"
                warnings.append(
                    f"{node}: SSH squatter 의심({detail} > slurm used={used}) "
                    "— 노드 전체를 배치 후보에서 제외, free=0."
                )
            else:
                free = min(slurm_free, total - busy_in_pool)
                confidence = "both"
                ssh_occupied = False
        else:
            ssh_occupied = False
            if allow_slurm_only:
                free = slurm_free
                confidence = "slurm-only"
                warnings.append(
                    f"{node}: agent 응답 없음/nvml 실패 — Slurm 정보만으로 free 산정"
                    "(SSH 점유 교차확인 안 됨, SLURM_MCP_ALLOW_SLURM_ONLY=1)."
                )
            else:
                free = 0
                confidence = "none"
                warnings.append(
                    f"{node}: agent 응답 없음/nvml 실패 — fail-closed로 free=0 처리"
                    "(SLURM_MCP_ALLOW_SLURM_ONLY=1로 완화 가능, 단 SSH 점유 미확인 위험)."
                )

        nodes.append({
            "node": node, "gpu_type": gpu_type, "total": total,
            "slurm_free": slurm_free, "free": free, "state": state,
            "confidence": confidence, "ssh_occupied": ssh_occupied,
        })

    gpu_types: dict[str, dict] = {}
    for n in nodes:
        gt = n["gpu_type"]
        entry = gpu_types.setdefault(gt, {
            "partition": pol.partition_of(gt) or raw_partition_by_type.get(gt, ""),
            "total": 0, "free": 0, "capacity": 0,
        })
        entry["total"] += n["total"]
        entry["free"] += n["free"]
        entry["capacity"] = max(entry["capacity"], n["total"])

    return {"gpu_types": gpu_types, "nodes": nodes, "warnings": warnings}


def collect() -> dict:
    """IO 오케스트레이션: sinfo → agent 병렬 fetch → merge_free.

    SlurmUnavailable(바이너리 없음/타임아웃)은 여기서 잡지 않고 상위(server)로
    전파한다 — 그쪽이 사용자향 에러 포맷(_err)을 책임진다.

    결과에 `collected_at`(epoch 초)을 싣는다 — sinfo 를 부르기 **직전** 시각이라, 그 뒤에 들어간
    제출은 이 스냅샷에 없을 수 있다. 이 결과는 **캐시하지 않는다**(호출마다 sinfo·agent 를 새로
    읽는다). in-flight 장부(`inflight.pending_demand` 규칙 (b))가 이 시각을 기준으로 삼는다.
    """
    collected_at = time.time()
    r = run("sinfo", ["-N", "-h", "-O", parse.SINFO_GRES_FMT])
    if not r.ok:
        return {"error": r.stderr.strip() or f"sinfo rc={r.rc}"}

    rows = parse.parse_sinfo_gres(r.stdout)
    gpu_nodes = sorted({row["node"] for row in rows if row.get("gres")})
    urls = agent_map(gpu_nodes)

    agents: dict[str, dict | None] = {}
    if gpu_nodes:
        with ThreadPoolExecutor(max_workers=3) as ex:
            future_to_node = {ex.submit(fetch_agent, urls[n]): n for n in gpu_nodes}
            for fut in as_completed(future_to_node):
                agents[future_to_node[fut]] = fut.result()

    allow_slurm_only = os.environ.get("SLURM_MCP_ALLOW_SLURM_ONLY") == "1"
    result = merge_free(rows, agents, allow_slurm_only=allow_slurm_only)
    result["collected_at"] = collected_at
    # 판정 영속화(정량지표 ③(c)): 노드 루프 밖에서 병합 판정 1건당 1줄. merge_free가
    # 아니라 여기에 다는 이유 — merge_free는 순수 함수 계약이고, 실제 "게이트 발동"
    # (gpu_availability 조회·submit_job 배치)은 전부 collect를 지난다. fail-silent라
    # 아래 호출이 무슨 일이 있어도 반환값·경고를 바꾸지 않는다.
    decisions.log_decision("availability", decisions.availability_payload(result))
    return result
