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
      ]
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
        return cls(
            gpu_types=types,
            any_partition=data.get("any_partition", "local"),
            default_scope=data.get("default_scope", SCOPE_ALL),
            scopes=scopes,
            guards=guards,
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
        except (OSError, ValueError, KeyError, TypeError):
            _log.warning("정책 파일을 읽지 못해 건너뜀: %s", candidate, exc_info=True)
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
