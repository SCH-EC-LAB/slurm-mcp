"""배치 결정(placement.py) 순수 로직 테스트 — 클러스터 불필요, nodes 픽스처 직접 구성."""
from slurm_mcp import placement
from slurm_mcp.placement import decide, resolve_candidates


def _n(node: str, gpu_type: str, total: int, free: int, state: str = "idle") -> dict:
    return {
        "node": node, "gpu_type": gpu_type, "total": total,
        "slurm_free": free, "free": free, "state": state,
        "confidence": "high", "ssh_occupied": False,
    }


def _decide(**kw):
    kw.setdefault("allow_failover", True)
    kw.setdefault("failover_scope", "asan")
    kw.setdefault("queue_if_full", False)
    return decide(**kw)


# ---- target 여유 → target ----

def test_target_has_capacity(policy):
    nodes = [_n("node-a", "a6000", 1, 1)]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes)
    assert r["decision"] == "target"
    assert r["gpu_type"] == "a6000"
    assert r["partition"] == "a6000"
    assert r["node_hint"] == "node-a"
    assert r["failed_over"] is False
    assert r["queued"] is False


# ---- a6000 busy → pro6000 failover ----

def test_failover_to_pro6000_when_a6000_busy(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 2, 1),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes)
    assert r["decision"] == "failover"
    assert r["gpu_type"] == "pro6000"
    assert r["partition"] == "pro6000"
    assert r["failed_over"] is True


# ---- 전부 busy → none(reason에 '사용 중') ----

def test_all_busy_returns_none_with_busy_reason(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 2, 0, state="alloc"),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes)
    assert r["decision"] == "none"
    assert "사용 중" in r["reason"]
    assert r["failed_over"] is False
    assert r["queued"] is False


# ---- scope='asan'에서 a6000·pro6000 busy면 l40 여유여도 none ----

def test_scope_asan_excludes_l40_even_if_free(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 2, 0, state="alloc"),
        _n("node-remote", "l40", 3, 3),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes, failover_scope="asan")
    assert r["decision"] == "none"


# ---- scope='all' → l40 failover ----

def test_scope_all_allows_l40_failover(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 2, 0, state="alloc"),
        _n("node-remote", "l40", 3, 3),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes, failover_scope="all")
    assert r["decision"] == "failover"
    assert r["gpu_type"] == "l40"
    assert r["partition"] == "l40"
    assert r["failed_over"] is True


# ---- gpu='l40'+scope='asan' 이라도 l40 여유면 target(target은 scope 무관 항상 시도) ----

def test_l40_target_tried_even_outside_asan_scope(policy):
    nodes = [_n("node-remote", "l40", 3, 2)]
    r = _decide(gpu="l40", gpus=1, nodes=nodes, failover_scope="asan")
    assert r["decision"] == "target"
    assert r["gpu_type"] == "l40"
    assert r["partition"] == "l40"
    assert r["failed_over"] is False


# ---- gpus=2는 free>=2 노드만(free=1인 노드는 skip) ----

def test_gpus_2_skips_node_with_free_1(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-ba", "pro6000", 2, 1),   # free=1 < 2 → skip
        _n("node-bb", "pro6000", 4, 3),   # free=3 >= 2 → 선택
    ]
    r = _decide(gpu="a6000", gpus=2, nodes=nodes, failover_scope="all")
    assert r["decision"] == "failover"
    assert r["gpu_type"] == "pro6000"
    assert r["node_hint"] == "node-bb"


# ---- gpus=5 > 최대 3 → infeasible(큐 제안 없음) ----

def test_gpus_exceeds_max_single_node_is_infeasible(policy):
    nodes = [
        _n("node-a", "a6000", 1, 1),
        _n("node-b", "pro6000", 2, 2),
        _n("node-remote", "l40", 3, 3),
    ]
    r = _decide(gpu="l40", gpus=5, nodes=nodes, failover_scope="all", queue_if_full=True)
    assert r["decision"] == "infeasible"
    assert "5" in r["reason"] and "3" in r["reason"]
    # queue_if_full=True여도 infeasible이 우선이라 queue로 새지 않아야 함
    assert r["queued"] is False


# ---- allow_failover=False면 target만 ----

def test_allow_failover_false_restricts_to_target_only(policy):
    assert resolve_candidates("a6000", False, "all", policy) == ["a6000"]
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 5, 5),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes, allow_failover=False, failover_scope="all")
    assert r["decision"] == "none"  # pro6000 여유 있어도 failover 후보가 아니므로 무시


# ---- queue_if_full=True → queue·partition 정확 ----

def test_queue_if_full_returns_queue_with_partition(policy):
    nodes = [_n("node-a", "a6000", 1, 0, state="alloc")]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes, allow_failover=False,
                queue_if_full=True)
    assert r["decision"] == "queue"
    assert r["partition"] == "a6000"
    assert r["queued"] is True
    assert r["failed_over"] is False


# ---- gpu='any' → 선택된 타입의 파티션(local 아님) & 후보 확장 확인 ----

def test_any_expands_candidates_and_uses_selected_partition(policy):
    assert resolve_candidates("any", False, "asan", policy) == ["a6000", "pro6000"]
    assert resolve_candidates("any", True, "asan", policy) == ["a6000", "pro6000"]
    nodes = [
        _n("node-a", "a6000", 1, 0, state="alloc"),
        _n("node-b", "pro6000", 2, 2),
    ]
    r = _decide(gpu="any", gpus=1, nodes=nodes, failover_scope="asan")
    assert r["decision"] == "target"          # any는 무엇을 골라도 target 취급
    assert r["failed_over"] is False
    assert r["gpu_type"] == "pro6000"
    assert r["partition"] == "pro6000"
    assert r["partition"] != policy.any_partition  # 'local' 아님


# ---- down 노드는 후보 제외 & none의 reason이 busy와 구분 ----

def test_down_node_excluded_even_if_reports_free(policy):
    # 다운 노드가 방어적으로 free>0을 보고해도 배치 후보에서 제외돼야 한다(any 경로)
    nodes = [_n("node-a", "a6000", 1, 1, state="down")]
    r = _decide(gpu="any", gpus=1, nodes=nodes, queue_if_full=False)
    assert r["decision"] == "none"
    assert "다운" in r["reason"]
    assert "사용 중" not in r["reason"]


def test_none_reason_distinguishes_busy_from_down(policy):
    nodes = [
        _n("node-a", "a6000", 1, 0, state="down"),
        _n("node-b", "pro6000", 2, 0, state="alloc"),
    ]
    r = _decide(gpu="any", gpus=1, nodes=nodes, failover_scope="asan")
    assert r["decision"] == "none"
    assert "다운" in r["reason"]
    assert "사용 중" in r["reason"]


# ---- 지정 타입 노드가 전부 drain·down → target_down(0.4.6): failover·큐 없음 ----

def test_drained_target_does_not_fail_over(policy):
    # 2026-10 통제 비교 MB03: DRAIN 된 l40 요청이 a6000 으로 failover 됐다
    nodes = [
        _n("node-a", "a6000", 1, 1),
        _n("node-b", "pro6000", 2, 1),
        _n("node-r", "l40", 3, 3, state="drain"),
    ]
    r = _decide(gpu="l40", gpus=1, nodes=nodes)
    assert r["decision"] == "target_down"
    assert r["partition"] is None and r["gpu_type"] is None and r["failed_over"] is False
    assert "node-r=drain" in r["reason"] and "failover 하지 않" in r["reason"]


def test_drained_target_not_queued(policy):
    nodes = [_n("node-a", "a6000", 1, 0, state="alloc"), _n("node-r", "l40", 3, 0, state="drain")]
    r = _decide(gpu="l40", gpus=1, nodes=nodes, queue_if_full=True)
    assert r["decision"] == "target_down" and r["queued"] is False


def test_down_target_without_failover_is_target_down(policy):
    nodes = [_n("node-a", "a6000", 1, 1, state="down"), _n("node-b", "pro6000", 2, 1)]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes, allow_failover=False)
    assert r["decision"] == "target_down"


def test_partly_down_target_still_fails_over_when_busy(policy):
    # 같은 타입 노드 중 하나라도 가동 중이면 「사용 중」이다 — 종전대로 failover
    nodes = [
        _n("node-a1", "a6000", 1, 0, state="alloc"),
        _n("node-a2", "a6000", 1, 1, state="drain"),
        _n("node-b", "pro6000", 2, 1),
    ]
    r = _decide(gpu="a6000", gpus=1, nodes=nodes)
    assert r["decision"] == "failover" and r["gpu_type"] == "pro6000"


def test_drained_type_skipped_for_any(policy):
    nodes = [_n("node-r", "l40", 3, 3, state="drain"), _n("node-a", "a6000", 1, 1)]
    r = _decide(gpu="any", gpus=1, nodes=nodes, failover_scope="all")
    assert r["decision"] == "target" and r["gpu_type"] == "a6000"


def test_infeasible_wins_over_target_down(policy):
    nodes = [_n("node-r", "l40", 3, 3, state="drain")]
    r = _decide(gpu="l40", gpus=4, nodes=nodes)
    assert r["decision"] == "infeasible"


# ---- invalid: gpus=0, 미지 gpu, 미지 scope ----

def test_invalid_gpus_zero(policy):
    r = _decide(gpu="a6000", gpus=0, nodes=[])
    assert r["decision"] == "invalid"


def test_invalid_unknown_gpu(policy):
    r = _decide(gpu="rtx4090", gpus=1, nodes=[])
    assert r["decision"] == "invalid"


def test_invalid_unknown_scope(policy):
    r = _decide(gpu="a6000", gpus=1, nodes=[], failover_scope="seoul")
    assert r["decision"] == "invalid"


# ---- GRES 별칭 왕복 일관성(정책) ----
def test_gres_별칭_왕복(policy):
    """별칭이 깨지면 failover가 조용히 실패한다(2026-07-15 실측 함정)."""
    assert policy.gres_of("pro6000") == "rtxpro6000"
    assert policy.type_of_gres("rtxpro6000") == "pro6000"
    for name in policy.names:
        assert policy.type_of_gres(policy.gres_of(name)) == name


def test_resolve_candidates_target_first_then_priority_order(policy):
    """target은 scope 밖이어도 항상 첫 후보(복원: R2-2 리팩터 중 유실됐던 케이스)."""
    assert resolve_candidates("pro6000", True, "all", policy) == ["pro6000", "a6000", "l40"]
    assert resolve_candidates("l40", True, "asan", policy) == ["l40", "a6000", "pro6000"]


# ── 정책이 비었을 때 진단이 올바른 곳을 가리키는가 (2026-09-12 실사고) ──

def _empty_policy():
    from slurm_mcp.config import Policy
    return Policy(gpu_types=(), any_partition="local")


def test_빈_정책은_용량_부족으로_보고하지_않는다():
    """"단일노드 최대 0대" 는 클러스터가 작다는 뜻으로 읽힌다 — 실제 원인은 정책이다."""
    p = _empty_policy()
    r = decide(gpu="any", gpus=1, nodes=[_n("node-a", "a6000", 2, 0)], policy=p,
               allow_failover=True, failover_scope=p.default_scope, queue_if_full=True)
    assert r["decision"] == "invalid"
    assert "정책에 GPU 타입이 하나도 없다" in r["reason"]
    assert "단일노드 최대" not in r["reason"]
    assert "policy.json" in r["reason"]          # 다음에 뭘 해야 하는지 말해준다


def test_모르는_gpu_이름이면_아는_이름을_알려준다(policy):
    r = _decide(gpu="h100", gpus=1, nodes=[_n("node-a", "a6000", 1, 1)], policy=policy)
    assert r["decision"] == "invalid"
    assert "알 수 없는 gpu='h100'" in r["reason"]
    assert "a6000, pro6000, l40" in r["reason"]   # 뭘 쓸 수 있는지 바로 보인다


def test_정책이_비면_모르는_gpu_메시지에도_힌트가_붙는다():
    p = _empty_policy()
    r = decide(gpu="a6000", gpus=1, nodes=[_n("node-a", "a6000", 1, 1)], policy=p,
               allow_failover=True, failover_scope=p.default_scope, queue_if_full=False)
    assert r["decision"] == "invalid"
    assert "(정책이 비어 있음)" in r["reason"] and "policy.json" in r["reason"]
