"""클러스터 정책 — 사이트 고유값을 코드 밖으로 뺀 단일 정의처.

**왜 있는가.** v0.2까지 GPU 타입·파티션·GRES 별칭·failover 순서·경로 가드가 소스에
하드코딩돼 있었다(우리 랩 값). 그대로 공개하면 **우리 클러스터에서만 동작**한다.
이 모듈은 그 값들을 `Policy` 하나로 모으고, 세 경로로 얻는다:

1. **정책 파일** — `$SLURM_MCP_POLICY` 또는 `~/.config/slurm-mcp/policy.json`
2. **자동 발견** — 파일이 없으면 `sinfo`가 보여준 GRES/파티션에서 구성(`discover`)
3. **명시 주입** — 테스트·호출측이 만든 `Policy`를 그대로 전달

JSON을 쓰는 이유: `tomllib`은 3.11+인데 이 패키지는 **3.10을 지원**한다(배포 대상
control이 3.10.12). 의존성을 늘리지 않으려고 stdlib `json`으로 간다.

정책 파일 예시::

    {
      "gpu_types": [
        {"name": "a6000",   "partition": "a6000",   "gres_type": "a6000"},
        {"name": "pro6000", "partition": "pro6000", "gres_type": "rtxpro6000"},
        {"name": "l40",     "partition": "l40",     "gres_type": "l40",
         "tags": ["wan", "no-shared-data"]}
      ],
      "any_partition": "local",
      "scopes": {"asan": ["a6000", "pro6000"]},
      "guards": [
        {"when_tag": "no-shared-data", "deny_paths": ["/data"],
         "message": "이 노드에는 /data가 마운트되지 않는다"}
      ],
      "idle_reclaim": {"enabled": true, "action": "warn", "minutes": 60},
      "limits": {"max_submits_per_min": 12}
    }

`failover` 순서 = `gpu_types` 배열 순서. `scopes`에 없는 이름으로 조회하면 빈 집합이라
호출측(`placement.decide`)이 invalid로 처리한다. `all` 스코프는 항상 전체 타입이다.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

#: 정책 파일 탐색 순서. env가 최우선.
_log = logging.getLogger(__name__)

POLICY_ENV = "SLURM_MCP_POLICY"
DEFAULT_POLICY_PATH = Path.home() / ".config" / "slurm-mcp" / "policy.json"
#: 사이트 공통 정책. 개인 파일이 없을 때 여기를 본다.
#:
#: 왜 필요한가 — 개인 홈에만 두면 **정책을 쓴 사람만 도구가 제대로 돈다.** 2026-09-11 실측:
#: 랩원 둘이 `gpu="pro6000"`·`gpu="a6000"`·`gpu="any"` 를 차례로 시도했는데 전부 거부됐고
#: (빈 정책이라 "알 수 없는 gpu" / "단일노드 최대 0대"), 결국 `partition=` 직접 지정으로
#: 우회했다 — 배치 두뇌를 한 번도 못 쓴 채로. 사용자 눈에는 "도구가 GPU 이름을 모른다"로
#: 보이고, 관리자 계정에서는 재현되지 않아 원인을 찾기 어렵다.
SITE_POLICY_PATH = Path("/etc/slurm-mcp/policy.json")

#: 모든 타입을 포함하는 예약 스코프 이름.
SCOPE_ALL = "all"

#: 세션 폭주 차단기의 코드 기본값(성공 제출/분). `limits.SessionLimiter` 가 쓴다.
#:
#: 6 → 12 로 올린 근거(2026-09-23 판정 로그 실측): 사용자별 「정상 사용의 60초 최대 성공
#: 제출 수」는 7·6·5·4 였다(도구 저자 본인만 16 — 그런 사용 패턴이면 사이트가 정책으로
#: 올리라는 뜻이고, 그래서 한도를 정책 값으로 뺐다). 6 은 그 최대(7)보다 낮아, 스윕을 정상
#: 속도로 내던 사용자가 60초 안에 8건을 내다 7·8번째를 잃었다(실사고). 12 는 관측된 정상
#: 최대의 약 2배이면서, 폭주 사고(스크립트가 5초에 895건 시도)는 여전히 12건 뒤부터 막는다.
#: 창이 60초이므로 폭주가 통과시킬 수 있는 총량은 분당 12건이 상한이다.
DEFAULT_MAX_SUBMITS_PER_MIN = 12

#: 감시자 표본 간격의 하한(초). 이보다 촘촘하면 감시자 자신이 노드 부하가 된다
#: (표본 한 번에 nvidia-smi 2회 + cgroup 파일 읽기). 정책이 더 작은 값을 주면 거부한다.
MIN_CHECK_EVERY_S = 10


@dataclass(frozen=True)
class Limits:
    """세션 폭주 차단기 한도(`limits.SessionLimiter` 의 설정).

    **왜 정책에 있나.** 적정 한도는 사이트의 사용 패턴이 정한다 — 스윕을 자주 도는 랩과
    큰 잡을 드물게 내는 랩이 같을 수 없다. 코드에 박아두면 사이트는 계정마다 환경변수를
    심는 수밖에 없고(그러면 아무도 안 심는다), 한 명이 정상 작업 중에 막힌다.

    max_submits_per_min  60초 창 안의 **성공 제출** 상한. `0` 은 전면 차단이다.
    configured           정책 파일에 블록이 있었는가. 값이 기본값과 같아도 「사이트가 적었다」는
                         사실은 남겨야 한도의 출처(policy/default)를 정직하게 보고할 수 있다.
    error                블록이 잘못됐을 때의 사유(`IdleReclaim.error` 와 같은 패턴). 값이
                         있으면 **기본값으로 동작**하고, 정책의 나머지는 정상 로드된다.
    """

    max_submits_per_min: int = DEFAULT_MAX_SUBMITS_PER_MIN
    configured: bool = False
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Limits":
        """정책 파일의 `limits` 블록 → 설정. 잘못된 값은 ValueError(호출측이 사유를 들고 간다)."""
        if not isinstance(data, dict):
            raise ValueError(f"limits 는 객체여야 합니다(받은 값: {type(data).__name__})")
        return cls(
            max_submits_per_min=_int_field(
                data, "max_submits_per_min", DEFAULT_MAX_SUBMITS_PER_MIN,
                minimum=0, block="limits"),
            configured=True,
        )


@dataclass(frozen=True)
class IdleReclaim:
    """MCP 경유 잡의 유휴 반납 정책(잡 안에서 도는 감시자 `idle_watch.py` 의 설정).

    **왜 있는가.** GPU 를 잡아둔 채 아무것도 돌리지 않는 잡이 카드를 몇 시간씩 묶는다.
    Slurm 은 「자원을 배정했다」는 알아도 「쓰고 있나」는 모른다. 감시자가 잡 안에서
    ① 그 잡의 프로세스가 올라간 GPU 의 util ② 그 잡 cgroup 의 CPU 소비를 주기적으로 보고,
    둘 다 `minutes` 분 연속으로 멈춰 있으면 경고하거나(`warn`) 반납한다(`cancel`).

    기본값이 `enabled=False` 인 이유: 남의 잡을 죽이는 기능이라 **사이트가 명시적으로
    켜야 한다.** 켤 때도 `warn` 으로 한동안 돌려 오탐이 없는지 보고 나서 `cancel` 로 올린다.

    exclude_job_name_prefixes  이 접두사로 시작하는 잡은 감시하지 않는다. 기본값 `abx-` 는
                               측정 실험 잡이다 — 감시자가 붙으면 그 자체가 교란이 된다.
    """

    enabled: bool = False
    action: str = "warn"            # "warn" | "cancel"
    minutes: int = 60               # 이만큼 연속 유휴여야 판정
    util_thr: float = 5.0           # GPU util(%) 이 이하면 유휴로 본다
    cpu_thr_s: float = 2.0          # 표본 구간의 CPU 소비(초)가 이하면 유휴로 본다
    check_every_s: int = 60         # 표본 간격(초)
    grace_s: int = 120              # TERM 뒤 scancel 까지의 유예(초)
    exclude_job_name_prefixes: tuple[str, ...] = ("abx-",)
    #: 정책 블록이 잘못됐을 때의 사유. 값이 있으면 **감시자를 넣지 않고** 호출측이
    #: 이 문구를 모든 제출 응답의 warnings 에 실어 보낸다(조용히 삼키지 않기 위해).
    error: str | None = None

    def excludes(self, job_name: str | None) -> bool:
        """이 잡 이름이 감시 제외 대상인가. 이름을 모르면(None) 제외하지 않는다."""
        if not job_name:
            return False
        return any(job_name.startswith(p) for p in self.exclude_job_name_prefixes)

    @classmethod
    def from_dict(cls, data: dict) -> "IdleReclaim":
        """정책 파일의 `idle_reclaim` 블록 → 설정. **잘못된 값은 ValueError 로 크게 실패한다.**

        조용히 기본값으로 떨어뜨리지 않는 이유: 그러면 「정책 파일에 적었는데 아무 일도
        일어나지 않는다」가 되고, 오타 하나를 찾겠다고 감시자·노드·cgroup 을 다 뒤지게 된다
        (2026-09-12 빈 정책 캐시 사고와 같은 종류의 실패다). 호출측(`load_policy`)이
        이 예외를 잡아 **사유와 함께** 경고를 남기고 다음 후보 파일로 넘어간다.
        """
        if not isinstance(data, dict):
            raise ValueError(f"idle_reclaim 은 객체여야 합니다(받은 값: {type(data).__name__})")
        action = data.get("action", "warn")
        if action not in ("warn", "cancel"):
            raise ValueError(
                f"idle_reclaim.action 은 'warn' 또는 'cancel' 이어야 합니다(받은 값: {action!r})")
        enabled = data.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(f"idle_reclaim.enabled 는 true/false 여야 합니다(받은 값: {enabled!r})")
        raw_prefixes = data.get("exclude_job_name_prefixes", ("abx-",))
        if isinstance(raw_prefixes, str) or not isinstance(raw_prefixes, (list, tuple)):
            raise ValueError("idle_reclaim.exclude_job_name_prefixes 는 문자열 배열이어야 합니다")
        return cls(
            enabled=enabled,
            action=action,
            minutes=_int_field(data, "minutes", 60, minimum=1),
            util_thr=_float_field(data, "util_thr", 5.0, minimum=0.0),
            cpu_thr_s=_float_field(data, "cpu_thr_s", 2.0, minimum=0.0),
            check_every_s=_int_field(data, "check_every_s", 60, minimum=MIN_CHECK_EVERY_S),
            grace_s=_int_field(data, "grace_s", 120, minimum=0),
            exclude_job_name_prefixes=tuple(str(p) for p in raw_prefixes),
        )


def _int_field(data: dict, key: str, default: int, *, minimum: int,
               block: str = "idle_reclaim") -> int:
    """정수 필드 하나. bool 을 정수로 받지 않는다(`True` 가 1분이 되면 아무도 못 찾는다).

    `block` 은 오류 문구에 붙일 정책 블록 이름이다 — 「어느 블록의 어느 키가 문제인가」가
    메시지만 보고 드러나야 한다. 기본값은 호출이 가장 많은 `idle_reclaim`.
    """
    val = data.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or val != int(val):
        raise ValueError(f"{block}.{key} 는 정수여야 합니다(받은 값: {val!r})")
    val = int(val)
    if val < minimum:
        raise ValueError(f"{block}.{key} 는 {minimum} 이상이어야 합니다(받은 값: {val})")
    return val


def _float_field(data: dict, key: str, default: float, *, minimum: float) -> float:
    val = data.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"idle_reclaim.{key} 는 숫자여야 합니다(받은 값: {val!r})")
    val = float(val)
    if val < minimum:
        raise ValueError(f"idle_reclaim.{key} 는 {minimum} 이상이어야 합니다(받은 값: {val})")
    return val


@dataclass(frozen=True)
class GpuType:
    """사용자향 GPU 이름 하나의 정의.

    name       사용자가 `gpu=` 로 쓰는 이름(예: a6000)
    partition  제출 파티션
    gres_type  Slurm GRES 타입 별칭. 실측 사례: pro6000의 GRES는 `rtxpro6000`이라
               별칭이 없으면 failover가 **조용히** 실패한다.
    tags       정책의 단위. 가드·스코프가 이름이 아니라 태그로 걸린다.
    """

    name: str
    partition: str
    gres_type: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Guard:
    """태그가 붙은 노드에 특정 경로를 쓰는 잡을 막는다.

    사이트 사례: WAN 너머 노드에 공유 스토리지가 없어 그 경로를 참조하는 잡이
    배치되면 실행은 되는데 데이터를 못 읽는다 — 실패가 늦게 드러나므로 배치에서 막는다.
    """

    when_tag: str
    deny_paths: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class Policy:
    gpu_types: tuple[GpuType, ...] = ()
    any_partition: str = "local"
    default_scope: str = SCOPE_ALL
    scopes: dict[str, frozenset[str]] = field(default_factory=dict)
    guards: tuple[Guard, ...] = ()
    #: 유휴 반납. 블록이 없으면 기본값(비활성) — 자동 발견으로는 만들 수 없는 설정이다.
    idle_reclaim: IdleReclaim = IdleReclaim()
    #: 폭주 차단기 한도. 블록이 없으면 코드 기본값(자동 발견이 만들 수 없는 설정이다).
    limits: Limits = Limits()

    # ── 파생 조회 ─────────────────────────────────────────────────────────
    @property
    def names(self) -> list[str]:
        """failover 우선순위 순서(= 정의 순서)."""
        return [t.name for t in self.gpu_types]

    def get(self, name: str) -> GpuType | None:
        return next((t for t in self.gpu_types if t.name == name), None)

    def partition_of(self, name: str) -> str | None:
        t = self.get(name)
        return t.partition if t else None

    def gres_of(self, name: str) -> str | None:
        t = self.get(name)
        return t.gres_type if t else None

    def type_of_gres(self, gres_type: str) -> str | None:
        """GRES 타입 → 사용자향 이름(역매핑). availability가 노드 라벨링에 쓴다."""
        return next((t.name for t in self.gpu_types if t.gres_type == gres_type), None)

    def scope_types(self, scope: str) -> frozenset[str]:
        if scope == SCOPE_ALL:
            return frozenset(self.names)
        return self.scopes.get(scope, frozenset())

    def has_scope(self, scope: str) -> bool:
        return scope == SCOPE_ALL or scope in self.scopes

    def guards_for(self, name: str) -> list[Guard]:
        t = self.get(name)
        if not t:
            return []
        return [g for g in self.guards if g.when_tag in t.tags]

    # ── 생성 ──────────────────────────────────────────────────────────────
    @classmethod
    def from_dict(cls, data: dict) -> "Policy":
        types = tuple(
            GpuType(
                name=d["name"],
                partition=d.get("partition", d["name"]),
                gres_type=d.get("gres_type", d["name"]),
                tags=tuple(d.get("tags", ())),
            )
            for d in data.get("gpu_types", [])
        )
        scopes = {k: frozenset(v) for k, v in data.get("scopes", {}).items()}
        guards = tuple(
            Guard(
                when_tag=g["when_tag"],
                deny_paths=tuple(g.get("deny_paths", ())),
                message=g.get("message", "이 노드에서는 해당 경로를 쓸 수 없다"),
            )
            for g in data.get("guards", [])
        )
        idle = data.get("idle_reclaim")
        if idle is None:
            idle_reclaim = IdleReclaim()
        else:
            try:
                idle_reclaim = IdleReclaim.from_dict(idle)
            except ValueError as exc:
                # 🔴 여기서 예외를 올리면 `load_policy` 가 **파일을 통째로 건너뛰어**
                #    GPU 타입·파티션까지 사라진다 — 2026-09-12 빈 정책 사고와 같은 증상이
                #    idle_reclaim 오타 하나로 재발한다. 폭발 반경을 블록 안에 가둔다:
                #    감시자는 끄고, 사유는 들고 가서 매 제출 응답의 경고로 드러낸다.
                _log.warning("idle_reclaim 정책 블록이 잘못돼 비활성으로 둡니다: %s", exc)
                idle_reclaim = IdleReclaim(enabled=False, error=str(exc))
        lim = data.get("limits")
        if lim is None:
            limits = Limits()
        else:
            try:
                limits = Limits.from_dict(lim)
            except ValueError as exc:
                # idle_reclaim 과 같은 처리: 블록 하나가 틀렸다고 정책 전체(GPU 타입·파티션)를
                # 날리지 않는다. 한도는 기본값으로 돌리고 사유만 들고 간다.
                _log.warning("limits 정책 블록이 잘못돼 기본 한도를 씁니다: %s", exc)
                limits = Limits(error=str(exc))
        return cls(
            gpu_types=types,
            any_partition=data.get("any_partition", "local"),
            default_scope=data.get("default_scope", SCOPE_ALL),
            scopes=scopes,
            guards=guards,
            idle_reclaim=idle_reclaim,
            limits=limits,
        )

    @classmethod
    def discover(cls, nodes: list[dict], *, any_partition: str = "local") -> "Policy":
        """`sinfo` 파싱 결과에서 정책을 유도한다(정책 파일이 없을 때의 기본).

        nodes 원소: `{"partition": str, "gres": {"<gres_type>": count}}` 형태를 기대한다
        (`parse.parse_gpu_gres` 산출과 같은 모양). GRES 타입명을 그대로 사용자향
        이름으로 쓰고, 그 타입이 처음 보인 파티션을 제출 파티션으로 삼는다.
        타입 없는 `gpu:N`(무타입 GRES)은 이름을 만들 수 없어 건너뛴다.

        발견 순서를 그대로 failover 순서로 쓴다 — 사이트가 순서를 정하고 싶으면
        정책 파일로 명시해야 한다(자동 발견은 추측하지 않는다).
        """
        seen: dict[str, str] = {}
        for n in nodes:
            part = (n.get("partition") or "").rstrip("*")
            for gres_type in (n.get("gres") or {}):
                if gres_type and gres_type not in seen:
                    seen[gres_type] = part or gres_type
        types = tuple(
            GpuType(name=g, partition=p, gres_type=g) for g, p in seen.items()
        )
        return cls(gpu_types=types, any_partition=any_partition)


def policy_candidates(path: str | os.PathLike | None = None) -> list[Path]:
    """정책 파일 탐색 순서. 앞의 것이 이긴다.

    명시 인자 > `SLURM_MCP_POLICY` > 개인(`~/.config/slurm-mcp/policy.json`) > 사이트(`/etc/slurm-mcp/policy.json`).
    개인이 사이트를 이기는 순서다 — 사이트 기본값 위에 개인이 덮어쓸 수 있어야 한다.
    """
    if path:
        return [Path(path)]
    env = os.environ.get(POLICY_ENV, "").strip()
    if env:
        return [Path(env)]
    return [DEFAULT_POLICY_PATH, SITE_POLICY_PATH]


def load_policy(path: str | os.PathLike | None = None) -> Policy | None:
    """정책 파일을 읽는다. 없으면 None(호출측이 자동 발견으로 넘어간다).

    읽다가 깨진 파일을 만나면 **다음 후보로 넘어간다** — 개인 파일 하나가 망가졌다고
    사이트 기본값까지 못 쓰게 되면 안 된다. 전부 실패하면 None.
    """
    for candidate in policy_candidates(path):
        if not candidate.is_file():
            continue
        try:
            with candidate.open(encoding="utf-8") as f:
                return Policy.from_dict(json.load(f))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # 사유를 메시지에 직접 싣는다 — exc_info 는 로깅 설정에 따라 안 찍히는데,
            # 「정책을 적었는데 안 먹는다」의 원인은 거의 항상 이 한 줄에 있다.
            _log.warning("정책 파일을 읽지 못해 건너뜀: %s (%s: %s)",
                         candidate, type(exc).__name__, exc, exc_info=True)
    return None


_CACHED: Policy | None = None


def get_policy(nodes: list[dict] | None = None, *, refresh: bool = False) -> Policy:
    """이 프로세스가 쓸 정책. 파일 → 자동 발견 → 빈 정책 순으로 해석한다.

    `nodes`(sinfo 파싱 결과)를 주면 파일이 없을 때 자동 발견에 쓴다. per-user stdio라
    프로세스가 짧게 살고 클러스터 구성이 그 사이 바뀔 일이 없어 결과를 캐시한다
    (`refresh=True`로 무효화 — 테스트용).

    🔴 **빈 정책은 캐시하지 않는다.** `nodes` 없이 먼저 불리면 자동 발견에 쓸 재료가 없어
    빈 정책이 나오는데, 그걸 캐시하면 나중에 `nodes` 를 넘겨도 영영 복구되지 않는다. 그러면
    그 프로세스에서는 모든 `gpu=` 이름이 "알 수 없는 gpu" 가 되고 `any` 는 "단일노드 최대
    0대" 로 떨어진다 — 도구가 설치돼 있는데도 쓸 수가 없다(2026-09-12 교수님 계정 실사고).
    """
    global _CACHED
    if _CACHED is not None and not refresh:
        return _CACHED
    policy = load_policy()
    if policy is None or not policy.gpu_types:
        policy = Policy.discover(nodes or [])
    if policy.gpu_types:
        _CACHED = policy
    return policy


def idle_policy() -> IdleReclaim:
    """유휴 반납 설정만 꺼낸다. 프로세스 캐시가 있으면 그것, 없으면 정책 **파일**에서.

    🔴 `get_policy()` 를 쓰지 않는 이유: 그 함수는 파일이 없을 때 `sinfo` 결과로 정책을
    **자동 발견**하는데, `submit_job` 의 이스케이프 경로(partition 명시)는 가용 현황을
    아예 수집하지 않아 재료가 없다. 재료 없이 부르면 빈 정책이 나오고(캐시는 안 되지만)
    사이트가 켜 둔 idle_reclaim 이 조용히 사라진다. idle_reclaim 은 자동 발견이 만들어낼
    수 있는 값이 아니므로 **파일이 유일한 출처**다.
    """
    pol = _CACHED if _CACHED is not None else load_policy()
    return pol.idle_reclaim if pol is not None else IdleReclaim()


def known_policy() -> Policy | None:
    """프로세스 캐시 정책, 없으면 정책 **파일**(자동 발견 없이). 둘 다 없으면 None.

    가용 현황을 수집하지 않는 이스케이프 경로가 파티션 → GPU 타입을 되짚을 때 쓴다
    (in-flight 장부). `get_policy()` 를 피하는 이유는 `idle_policy()` 와 같다 — 재료 없이
    부르면 빈 정책이 나온다.
    """
    return _CACHED if _CACHED is not None else load_policy()
