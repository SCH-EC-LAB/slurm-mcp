"""배치 결정 순수 로직(target-first-with-failover).

설계: "사용자가 원하는 GPU를 지정 → 사용 중이면 정해진 순서로 자동 failover →
전부 없으면 '전부 사용 중'임을 알리고 큐 대기는 사용자 선택"(교수 요청 v2 설계).
이 모듈은 네트워크·subprocess·파일IO를 절대 하지 않는다(순수 함수) — 클러스터
없이 유닛테스트로 결정 로직 전체를 검증하기 위함. 실제 노드 스냅샷은
`availability.collect()`가 만들어 여기 넘긴다.

failover 우선순위·파티션·GRES 별칭은 **정책**(`config.Policy`)이 정한다 — 사이트 고유값은
코드에 없다. 정책 미지정 시 `config.get_policy()`(정책 파일 → sinfo 자동 발견).
**WAN 너머 노드는 정책으로 failover 풀에서 뺄 수 있다**(태그 기반): 공유 스토리지 미마운트 +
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

import re

from . import config
from .config import Policy

# 사이트 고유값은 이 모듈에 **없다**. 정책(`config.Policy`)이 파티션·GRES 별칭·
# failover 순서·스코프·가드를 전부 정한다. 정책은 호출측(availability/server)이
# 파일 또는 sinfo 자동 발견으로 만들어 넘긴다. 인자로 안 주면 빈 정책이라
# `decide()`는 모든 gpu 이름을 invalid로 떨어뜨린다(조용한 오배치보다 명시적 실패).
EMPTY_POLICY = Policy()

# sinfo 상태(%t)가 이 접두사로 시작하면 "가동 중"으로 본다(idle/mix/alloc/completing
# 계열). 그 외(down/drain/maint/unknown 등)는 배치 불가 노드로 취급한다.
_UP_STATE_PREFIXES = ("idle", "mix", "alloc", "comp")


def _is_up_state(state: str) -> bool:
    return (state or "").strip().lower().startswith(_UP_STATE_PREFIXES)


def _is_down_state(state: str) -> bool:
    return not _is_up_state(state)


# ── gpu= 이름 정규화(0.4.2) ────────────────────────────────────────────────────
# 사람(과 에이전트)은 정책 이름을 그대로 치지 않는다. 2026-09-28 판정 로그 실측: 랩원 둘이 두뇌를 거치지
# 않는 `partition="local"` 을 1,265번 썼고, GRES 이름 `gpu="rtxpro6000"` 이 13번 들어왔다. 정책 이름과
# 글자가 다르다는 이유만으로 거부하면 사람은 두뇌를 포기하고 partition= 으로 우회한다.
# 그래서 **정책이 이미 아는 이름들**(타입 이름·GRES 이름·파티션)과 `any` 의 별칭을 같은 규칙으로
# 정규화해 대조한다. 사이트 값은 여전히 정책에서만 온다 — 여기 있는 것은 GPU 이름 표기 관례뿐이다.

#: 이름 사이의 구분자 — 「RTX PRO 6000」「rtx_pro_6000」「rtx-pro-6000」을 같은 이름으로 본다.
_NAME_NOISE = re.compile(r"[\s_\-.]+")
#: 사람이 앞에 붙여 쓰는 제조사·제품군 접두사(「NVIDIA RTX A6000」). 정책 쪽 이름에도 똑같이 적용하므로
#: GRES 이름 `rtxpro6000` 과 사용자 입력 `PRO6000` 이 같은 키(`pro6000`)가 된다.
_NAME_PREFIXES = ("nvidia", "rtx")


def _name_key(s: str | None) -> str:
    k = _NAME_NOISE.sub("", (s or "").strip().lower())
    for pre in _NAME_PREFIXES:
        if k.startswith(pre) and len(k) > len(pre):
            k = k[len(pre):]
    return k


def any_aliases(policy: Policy) -> list[str]:
    """`any` 와 같은 뜻으로 받는 이름 — 예약 스코프 `all` 과 `any` 가 큐에 거는 파티션(`any_partition`).

    🔴 `all` 은 **후보를 넓히지 않는다**. Slurm 의 `all` 파티션에는 스코프 밖 노드(WAN 너머 등)가
    들어 있을 수 있지만, 그 노드까지 쓰려면 지금처럼 `failover_scope='all'` 을 명시해야 한다 —
    파티션 이름 한 단어에 끌려 원격 노드로 가지 않게.
    """
    out = [config.SCOPE_ALL]
    if policy.any_partition and policy.any_partition not in out:
        out.append(policy.any_partition)
    return out


def normalize_gpu(gpu: str, policy: Policy | None = None) -> tuple[str, str | None, list[str]]:
    """사람이 칠 만한 GPU 이름 → 정책 이름 또는 `any`.

    반환 `(이름, 별칭으로_받은_원래_입력 | None, 모호할_때의_후보들)`.
    - 정책 이름(정확히 일치)이나 `any` 는 그대로, 원래 입력 None.
    - 대소문자·구분자·「NVIDIA」「RTX」 접두사를 걷어 낸 키로 ① 타입 이름 ② `any` 별칭(`all`·
      `any_partition`) ③ GRES 이름·파티션 순으로 대조한다. 앞 단계가 이긴다(타입 이름이 GRES 이름보다 우선).
    - 한 키가 서로 다른 타입 둘 이상에 걸리면(예: 두 타입이 파티션 하나를 같이 쓰는데 그게 any 파티션이
      아닐 때) 추측하지 않는다 — 입력을 그대로 돌려주고 후보를 알린다(decide 가 invalid 로 처리).
    - 못 찾으면 입력을 그대로 돌려준다(decide 가 아는 이름 목록과 함께 invalid 로 처리).
    """
    p = policy or config.get_policy()
    raw = gpu if isinstance(gpu, str) else str(gpu)
    if raw == "any" or p.get(raw) is not None:
        return raw, None, []
    key = _name_key(raw)
    if not key:
        return raw, None, []
    by_name = sorted({t.name for t in p.gpu_types if _name_key(t.name) == key})
    if len(by_name) == 1:
        return by_name[0], raw, []
    if len(by_name) > 1:
        return raw, None, by_name
    if key == "any" or key in {_name_key(a) for a in any_aliases(p)}:
        return "any", raw, []
    hits = sorted({t.name for t in p.gpu_types
                   for s in (t.gres_type, t.partition) if _name_key(s) == key})
    if len(hits) == 1:
        return hits[0], raw, []
    return raw, None, hits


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
    p = policy or config.get_policy()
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


#: 정책이 없을 때 사람이 다음에 뭘 해야 하는지. 메시지마다 다시 적지 않는다.
POLICY_HINT = ("사이트 정책 /etc/slurm-mcp/policy.json 또는 개인 정책 "
               "~/.config/slurm-mcp/policy.json 을 만들 것. 그때까지는 partition= 으로 "
               "직접 지정하면 제출된다.")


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
      3-1) gpu가 특정 타입이고 그 타입 노드가 전부 가동 중이 아니면(drain·down) target_down —
         failover·큐 없이 반환(0.4.6).
      5) 못 찾으면:
         - queue_if_full=True → decision="queue"(partition=(p.partition_of(gpu) or p.any_partition)).
         - False → decision="none", reason에 후보별 busy/down 내역.
    """
    p = policy or config.get_policy()
    known_gpu = gpu == "any" or p.get(gpu) is not None
    if not known_gpu or not p.has_scope(failover_scope) or gpus < 1:
        bad: list[str] = []
        if not known_gpu:
            if p.names:
                known = ", ".join(p.names + [f"any(={'·'.join(any_aliases(p))})"])
                bad.append(f"알 수 없는 gpu='{gpu}' — 아는 이름: {known}"
                           " (대소문자·띄어쓰기·NVIDIA/RTX 접두사·GRES 이름도 받는다)")
            else:
                bad.append(f"알 수 없는 gpu='{gpu}' — 아는 이름: (정책이 비어 있음). {POLICY_HINT}")
        if not p.has_scope(failover_scope):
            bad.append(f"알 수 없는 failover_scope='{failover_scope}'")
        if gpus < 1:
            bad.append(f"gpus={gpus}(1 이상이어야 함)")
        return _result("invalid", reason="잘못된 요청: " + ", ".join(bad))

    candidates = resolve_candidates(gpu, allow_failover, failover_scope, p)
    if not candidates:
        # 정책이 비어 있으면 cap 이 0 이라 아래 용량 검사가 "단일노드 최대 0대 ()" 로 떨어진다.
        # 그 문구는 클러스터가 작아서 못 넣는다는 뜻으로 읽히지만 실제 원인은 정책이다 —
        # 진단이 엉뚱한 곳을 가리키면 쓰는 사람이 몇 시간을 잃는다.
        return _result("invalid", reason=(
            "정책에 GPU 타입이 하나도 없다 — 정책 파일이 없고 sinfo 자동 발견도 비었다. "
            f"{POLICY_HINT}"))

    per_type_max = {
        t: max((n.get("total", 0) for n in nodes if n.get("gpu_type") == t), default=0)
        for t in candidates
    }
    cap = max(per_type_max.values(), default=0)
    if gpus > cap:
        return _result("infeasible", reason=_capacity_reason(per_type_max, cap, gpus))

    # 0.4.6: 지정한 타입의 노드가 **전부** 가동 중이 아니면(drain·down 등) failover 하지 않는다.
    # failover 는 「사용 중」일 때의 대안이다 — 관리자가 빼 둔 노드를 「사용 중」이라 말하고 다른
    # 카드로 옮기면 사용자는 원한 GPU 가 왜 안 됐는지 모른 채 다른 곳에서 돌게 된다(2026-10 통제
    # 비교 MB03: DRAIN 된 l40 요청이 a6000·pro6000 으로 배치). 큐에 걸어도 영영 안 돈다.
    if gpu != "any":
        tnodes = [n for n in nodes if n.get("gpu_type") == gpu]
        if tnodes and all(_is_down_state(n.get("state", "")) for n in tnodes):
            states = ", ".join(f"{n.get('node')}={n.get('state') or '?'}" for n in tnodes)
            return _result("target_down", reason=(
                f"요청한 {gpu} 노드가 지금 배치 불가 상태다({states}) — 사용 중이 아니라 관리상 빠져 "
                "있어서 다른 GPU 로 자동 failover 하지 않고 큐에도 걸지 않는다. 다른 GPU 를 써도 "
                "되면 gpu='any' 나 그 타입을 지정해 다시 호출하라"))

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
