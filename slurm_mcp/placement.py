"""배치 결정 순수 로직(target-first-with-failover).

설계: "사용자가 원하는 GPU를 지정 → 사용 중이면 정해진 순서로 자동 failover →
전부 없으면 '전부 사용 중'임을 알리고 큐 대기는 사용자 선택"(교수 요청 v2 설계).
이 모듈은 네트워크·subprocess·파일IO를 절대 하지 않는다(순수 함수) — 클러스터
없이 유닛테스트로 결정 로직 전체를 검증하기 위함. 실제 노드 스냅샷은
`availability.collect()`가 만들어 여기 넘긴다.

failover 우선순위·파티션·GRES 별칭은 **정책**(`config.Policy`)이 정한다 — 사이트 고유값은
코드에 없다. 정책 미지정 시 `DEFAULT_POLICY`(현 클러스터 값, R2 2단계에서 제거 예정).
**L40(node-remote, 서울 WAN)은 기본 failover 풀에서 제외한다**: /data 미마운트 +
WAN 실측 11MB/s로 데이터 접근이 사실상 막혀 있어, scope='asan'(기본, 아산 로컬
2노드만) 에서는 후보에 아예 들어오지 않는다. scope='all'을 명시해야 L40까지 확장.
단 사용자가 **명시적으로 l40을 target으로 지정**하면 scope와 무관하게 항상 첫
후보로 시도한다(원하는 GPU를 못 쓰게 막을 이유는 없다).

⚠️ **GRES 별칭 함정(2026-07-15 실측)**: 사용자향 이름과 Slurm GRES 타입명이
어긋나는 노드가 있다 — pro6000 노드의 실제 GRES 타입은 `rtxpro6000`이다(a6000/l40은
동일). `GPU_GRES_TYPE`/`GRES_GPU_TYPE`으로 왕복 변환한다. 이 모듈 내부 로직은
전부 **사용자향 이름**(a6000/pro6000/l40)으로 동작하고, GRES 원시 타입 매칭은
`availability` 쪽(노드 스냅샷 정규화 단계)의 책임이다 — 여기 들어오는 `nodes`의
`gpu_type`은 이미 사용자향 이름으로 정규화되어 있다고 가정한다.
"""
from __future__ import annotations

from .config import SCOPE_ALL, Policy

# ⚠️ **사이트 고유값 — R2 2단계에서 정책 파일로 옮기고 여기는 비운다.**
#    지금은 동작 불변을 보장하려고 우리 클러스터 값을 기본 정책으로 남겨둔다.
#    사이트는 `$SLURM_MCP_POLICY`/`~/.config/slurm-mcp/policy.json`으로 덮어쓰거나,
#    파일이 없으면 `Policy.discover(sinfo 결과)`로 자동 구성한다(config.py).
DEFAULT_POLICY = Policy.from_dict(
    {
        "gpu_types": [
            {"name": "a6000", "partition": "a6000", "gres_type": "a6000"},
            {"name": "pro6000", "partition": "pro6000", "gres_type": "rtxpro6000"},
            {
                "name": "l40",
                "partition": "l40",
                "gres_type": "l40",
                "tags": ["wan", "no-shared-data"],
            },
        ],
        "any_partition": "local",
        "scopes": {"asan": ["a6000", "pro6000"]},
        "guards": [
            {
                "when_tag": "no-shared-data",
                "deny_paths": ["/data"],
                "message": "이 노드에는 공유 스토리지(/data)가 마운트되지 않는다",
            }
        ],
    }
)

# 하위호환 뷰 — 기존 임포트(availability 등)를 깨지 않으려고 정책에서 파생시킨다.
GPU_PARTITION = {
    **{t.name: t.partition for t in DEFAULT_POLICY.gpu_types},
    "any": DEFAULT_POLICY.any_partition,
}
FAILOVER_ORDER = DEFAULT_POLICY.names
SCOPE_ALLOWED = {
    **{k: set(v) for k, v in DEFAULT_POLICY.scopes.items()},
    SCOPE_ALL: set(DEFAULT_POLICY.names),
}
GPU_GRES_TYPE = {t.name: t.gres_type for t in DEFAULT_POLICY.gpu_types}
GRES_GPU_TYPE = {v: k for k, v in GPU_GRES_TYPE.items()}  # 역매핑(availability가 사용)

# sinfo 상태(%t)가 이 접두사로 시작하면 "가동 중"으로 본다(idle/mix/alloc/completing
# 계열). 그 외(down/drain/maint/unknown 등)는 배치 불가 노드로 취급한다.
_UP_STATE_PREFIXES = ("idle", "mix", "alloc", "comp")


def _is_up_state(state: str) -> bool:
    return (state or "").strip().lower().startswith(_UP_STATE_PREFIXES)


def _is_down_state(state: str) -> bool:
    return not _is_up_state(state)


def resolve_candidates(
    gpu: str, allow_failover: bool, scope: str, policy: Policy | None = None
) -> list[str]:
    """배치 후보 GPU 타입을 우선순위 순으로 반환한다.

    - gpu="any": target 개념이 없다 — 정책 순서(failover 우선순위) 중 scope가 허용하는 타입 전부가
      후보(allow_failover=False여도 "아무거나"이므로 scope 내 전부를 본다).
    - 그 외: [gpu] + (allow_failover면 정책 순서에서 gpu를 제외하고 scope가
      허용하는 타입만 순서대로 추가). target은 scope 밖이라도 항상 첫 후보다
      (예: gpu="l40", scope="asan"이어도 l40은 시도한다).
    - 정책에 없는 scope면 여기서 예외를 던지지 않는다(빈 허용집합으로
      취급) — 유효성 검증은 호출측인 decide()가 먼저 하고 invalid로 처리한다.
    """
    p = policy or DEFAULT_POLICY
    allowed = p.scope_types(scope)
    order = p.names
    if gpu == "any":
        return [t for t in order if t in allowed]
    candidates = [gpu]
    if allow_failover:
        candidates += [t for t in order if t != gpu and t in allowed]
    return candidates


def _result(
    decision: str,
    *,
    gpu_type: str | None = None,
    partition: str | None = None,
    node_hint: str | None = None,
    failed_over: bool = False,
    queued: bool = False,
    reason: str,
) -> dict:
    return {
        "decision": decision,
        "gpu_type": gpu_type,
        "partition": partition,
        "node_hint": node_hint,
        "failed_over": failed_over,
        "queued": queued,
        "reason": reason,
    }


def _capacity_reason(per_type_max: dict[str, int], cap: int, gpus: int) -> str:
    detail = ", ".join(f"{t} 최대 {m}대" for t, m in per_type_max.items())
    return f"gpus={gpus} > 단일노드 최대 {cap}대 ({detail}) — 큐 대기해도 영원히 못 실행되므로 제안하지 않음"


def _none_reason(candidates: list[str], nodes: list[dict], gpus: int) -> str:
    """전 후보 미배치 사유 요약. busy(사용 중)와 down(다운/제외)을 구분해서 보고한다."""
    parts: list[str] = []
    any_busy = False
    any_down = False
    for t in candidates:
        tnodes = [n for n in nodes if n.get("gpu_type") == t]
        if not tnodes:
            parts.append(f"{t}: 노드 없음")
            continue
        down = sum(1 for n in tnodes if _is_down_state(n.get("state", "")))
        busy = len(tnodes) - down
        if busy:
            any_busy = True
        if down:
            any_down = True
        if busy and down:
            parts.append(f"{t}: 사용 중 {busy}대, 다운/제외 {down}대")
        elif busy:
            parts.append(f"{t}: 사용 중 {busy}대")
        else:
            parts.append(f"{t}: 다운/제외 {down}대")
    detail = ", ".join(parts)
    if any_busy and not any_down:
        return f"전 후보 사용 중 — {detail}"
    if any_down and not any_busy:
        return f"전 후보 노드가 다운/제외 상태라 배치 불가 — {detail}"
    if any_busy and any_down:
        return f"전 후보 사용 중이거나 다운 — {detail}"
    return f"배치 가능한 후보 없음 — {detail}"


def decide(
    *,
    gpu: str,
    gpus: int,
    allow_failover: bool,
    failover_scope: str,
    queue_if_full: bool,
    nodes: list[dict],
    policy: Policy | None = None,
) -> dict:
    """배치 결정.

    nodes는 `availability.collect()['nodes']`(이미 정규화된 순수 데이터):
        [{'node': str, 'gpu_type': str(사용자향 이름, 예 'pro6000'), 'total': int,
          'slurm_free': int, 'free': int, 'state': str, 'confidence': str,
          'ssh_occupied': bool}, ...]
    `free`는 이미 slurm/ssh 교차검증이 반영된 최종 가용 수이므로 배치 판단은 이
    필드만 본다.

    알고리즘:
      1) gpu가 정책에 없거나(‘any’ 제외) failover_scope가 정책에 없거나
         gpus<1이면 invalid.
      2) candidates = resolve_candidates(...).
      3) cap = 후보 타입 노드들의 단일노드 최대 total(state 무관, down 노드도 포함
         — 지금 다운이어도 언젠가 복구되면 수용 가능한 물리 한계이므로). gpus가
         cap을 넘으면 infeasible(영구 PENDING 방지 위해 큐 대기 제안 안 함).
      4) 후보를 순서대로 순회하며 그 타입의 가동 중(state 무관 아님 — down 제외)
         노드 중 free >= gpus인 첫 노드를 찾으면 그 자리에 배치.
         - gpu="any": 어떤 타입이 선택되든 "아무거나 원한 것"이므로 failed_over
           는 항상 False, decision은 항상 "target".
         - 그 외: 선택된 타입이 gpu 자신이면 "target", 아니면 "failover".
      5) 못 찾으면:
         - queue_if_full=True → decision="queue"(partition=(p.partition_of(gpu) or p.any_partition)).
         - False → decision="none", reason에 후보별 busy/down 내역.
    """
    p = policy or DEFAULT_POLICY
    known_gpu = gpu == "any" or p.get(gpu) is not None
    if not known_gpu or not p.has_scope(failover_scope) or gpus < 1:
        bad: list[str] = []
        if not known_gpu:
            bad.append(f"알 수 없는 gpu='{gpu}'")
        if not p.has_scope(failover_scope):
            bad.append(f"알 수 없는 failover_scope='{failover_scope}'")
        if gpus < 1:
            bad.append(f"gpus={gpus}(1 이상이어야 함)")
        return _result("invalid", reason="잘못된 요청: " + ", ".join(bad))

    candidates = resolve_candidates(gpu, allow_failover, failover_scope, p)

    per_type_max = {
        t: max((n.get("total", 0) for n in nodes if n.get("gpu_type") == t), default=0)
        for t in candidates
    }
    cap = max(per_type_max.values(), default=0)
    if gpus > cap:
        return _result("infeasible", reason=_capacity_reason(per_type_max, cap, gpus))

    for t in candidates:
        for n in nodes:
            if n.get("gpu_type") != t or _is_down_state(n.get("state", "")):
                continue
            if n.get("free", 0) >= gpus:
                node_name = n.get("node")
                if gpu == "any":
                    reason = f"'any' 요청 → {t} 선택(node={node_name}, free={n.get('free')})"
                    return _result(
                        "target", gpu_type=t, partition=p.partition_of(t),
                        node_hint=node_name, failed_over=False, reason=reason,
                    )
                if t == gpu:
                    reason = f"{gpu} 여유 있음(node={node_name}, free={n.get('free')}) — 그대로 배치"
                    return _result(
                        "target", gpu_type=t, partition=p.partition_of(t),
                        node_hint=node_name, failed_over=False, reason=reason,
                    )
                reason = f"{gpu} 사용 중 → failover: {t} 선택(node={node_name}, free={n.get('free')})"
                return _result(
                    "failover", gpu_type=t, partition=p.partition_of(t),
                    node_hint=node_name, failed_over=True, reason=reason,
                )

    if queue_if_full:
        return _result(
            "queue",
            gpu_type=None if gpu == "any" else gpu,
            partition=(p.partition_of(gpu) or p.any_partition),
            queued=True,
            reason="전 후보 사용 중 — 큐 등록, 자리 나면 자동 실행",
        )
    return _result("none", reason=_none_reason(candidates, nodes, gpus))
