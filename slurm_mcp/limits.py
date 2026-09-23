"""단일 세션 에이전트 폭주 차단기 (process-local, best-effort).

⚠️ 이것은 '서버측 강제'가 아니다. per-user stdio MCP는 사용자가 직접 띄우는
프로세스라 특권 공유 컴포넌트가 없다 → 이 카운터는 이 프로세스(=한 Claude 세션)
안에서만 산다. 사용자가 세션을 2개 열거나 셸에서 raw sbatch를 치면 우회된다.
사용자 총량/세션횡단 강제는 Slurm QOS의 몫이다(거버넌스 트랙). 이 차단기의 목적은
'한 세션의 에이전트가 잡을 폭주 제출'하는 사고를 완화하는 것뿐이다.

**한도는 어디서 오나** — 앞의 것이 이긴다.

1. 생성자 인자 `max_per_minute` (호출측·테스트가 직접 지정).
2. 환경변수 `SLURM_MCP_MAX_SUBMITS_PER_MIN` — **비어 있지 않으면 이긴다(`0` 포함).**
   `0` 은 전면 차단이고, 평가 하네스가 「실제 제출이 원리적으로 일어나지 않게」 거는
   킬 스위치다. 사이트 정책 파일이 이걸 덮어쓸 수 있으면 킬 스위치가 아니게 된다.
3. 정책 파일의 `limits.max_submits_per_min`(사이트 또는 개인).
4. 코드 기본값 `config.DEFAULT_MAX_SUBMITS_PER_MIN`.

정책 파일은 **한도를 처음 읽을 때(= 첫 `check()`) 한 번만** 읽는다(import 시점이 아니라). import 시점에
읽으면 ① 호출측이 env 를 세우기 전에 값이 굳고 ② 서버가 뜨는 것만으로 홈·`/etc` 를
건드리며 ③ 정책 파일이 깨졌을 때 모듈 import 가 위험해진다. 한 번 정해진 한도는 그
프로세스가 사는 동안 바뀌지 않는다(세션 중간에 한도가 달라지면 사용자가 원인을 못 찾는다).
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections import deque

from . import config

_log = logging.getLogger(__name__)

#: 한도 환경변수. 비어 있지 않으면 정책 파일을 이긴다(`0` = 전면 차단).
ENV_MAX_PER_MIN = "SLURM_MCP_MAX_SUBMITS_PER_MIN"

#: 슬라이딩 창 길이(초).
WINDOW_S = 60.0


class RateLimited(RuntimeError):
    """한도 초과.

    retry_after_s  창이 풀릴 때까지 남은 초(올림). **0 이면 기다려도 풀리지 않는다**
                   (한도가 0 = 전면 차단). 호출측이 사용자에게 그대로 돌려준다.
    """

    def __init__(self, message: str, retry_after_s: int = 0):
        super().__init__(message)
        self.retry_after_s = retry_after_s


def resolve_limit() -> tuple[int, str, str | None]:
    """(한도, 출처, 정책 오류) 를 정한다. 출처는 `env`·`policy`·`default`.

    세 번째 값은 정책 파일의 `limits` 블록이 잘못됐을 때의 사유다(없으면 None). 호출측이
    제출 응답에 실어 보인다 — 로그에만 남기면 「정책에 적었는데 아무 일도 안 일어난다」가
    된다(`idle_reclaim` 과 같은 처리).

    **어떤 경우에도 예외를 올리지 않는다** — 한도를 못 읽었다고 제출 경로가 죽으면
    차단기가 차단기 이상의 일을 하게 된다. 읽기 실패는 경고 후 다음 후보로 내려간다.
    """
    raw = os.environ.get(ENV_MAX_PER_MIN, "").strip()
    if raw:
        try:
            # 음수는 0(전면 차단)으로 본다 — 「음수면 무제한」으로 읽히면 사고가 조용해진다.
            return max(0, int(raw)), "env", None
        except ValueError:
            _log.warning("%s 값이 정수가 아니라 무시합니다(받은 값: %r)", ENV_MAX_PER_MIN, raw)
    try:
        # 🔴 `get_policy()` 가 아니라 `load_policy()` 를 쓴다. 전자는 파일이 없을 때 sinfo
        #    결과로 자동 발견을 시도하고 프로세스 캐시를 건드리는데, 한도는 자동 발견이
        #    만들어낼 수 있는 값이 아니고(파일이 유일한 출처) 차단기가 정책 캐시의 상태를
        #    바꾸면 안 된다. `idle_policy()` 가 파일을 유일한 출처로 삼는 것과 같은 이유다.
        pol = config.load_policy()
    except Exception:  # noqa: BLE001 — 정책 파일 하나로 제출 경로가 죽으면 안 된다
        _log.debug("정책 파일을 읽지 못해 기본 한도를 씁니다", exc_info=True)
        pol = None
    err = pol.limits.error if pol is not None else None
    if pol is not None and pol.limits.configured:
        return pol.limits.max_submits_per_min, "policy", err
    return config.DEFAULT_MAX_SUBMITS_PER_MIN, "default", err


class SessionLimiter:
    def __init__(self, max_per_minute: int | None = None):
        self._limit: int | None = max_per_minute
        #: 한도의 출처 — `explicit`·`env`·`policy`·`default`. 한도가 정해지기 전에는 None.
        self.limit_source: str | None = "explicit" if max_per_minute is not None else None
        #: 정책 파일의 `limits` 블록이 잘못됐을 때의 사유. `policy_warnings()` 로 나간다.
        self.limit_error: str | None = None
        self._submits: deque[float] = deque()
        self.session_job_ids: set[str] = set()

    @property
    def max_per_minute(self) -> int:
        """이 세션의 한도. **처음 읽을 때** 한 번 정하고 그 뒤로는 그 값을 쓴다.

        속성을 읽는 것만으로 정책 파일을 읽을 수 있다(그래서 게으르다). 생성자에 값을
        주면 그 값이고, 아니면 env → 정책 파일 → 코드 기본값 순으로 정해진다.
        """
        if self._limit is None:
            self._limit, self.limit_source, self.limit_error = resolve_limit()
        return self._limit

    def policy_warnings(self) -> list[str]:
        """정책의 `limits` 블록이 잘못됐을 때 사용자에게 보일 경고(없으면 빈 목록).

        차단기가 조용히 기본값으로 돌아가면 사이트는 자기가 적은 한도가 안 먹는다는 걸
        영영 모른다 — `idle_reclaim` 의 사유를 제출 응답 warnings 에 싣는 것과 같은 처리다.
        """
        _ = self.max_per_minute          # 게으른 해석을 여기서 확정한다
        if not self.limit_error:
            return []
        return [f"정책의 limits 블록이 잘못돼 기본 한도({self._limit}건/분)를 씁니다: "
                f"{self.limit_error}"]

    def _prune(self, now: float) -> None:
        while self._submits and now - self._submits[0] > WINDOW_S:
            self._submits.popleft()

    def retry_after_s(self, now: float | None = None) -> int:
        """가장 오래된 창 안 제출이 창 밖으로 나가기까지 남은 초(올림). 창이 비면 0.

        올림이고 최소 1인 이유: 0.2초가 남았을 때 「0초 뒤 다시 시도」라고 답하면
        곧바로 재시도해서 또 막힌다.
        """
        if not self._submits:
            return 0
        now = time.monotonic() if now is None else now
        return max(1, math.ceil(WINDOW_S - (now - self._submits[0])))

    def check(self) -> None:
        """제출 직전 호출. 한도 초과면 RateLimited(재시도 가능 시각 포함)."""
        now = time.monotonic()
        self._prune(now)
        limit = self.max_per_minute
        if len(self._submits) < limit:
            return
        if limit <= 0:
            # 전면 차단(킬 스위치). 기다려서 풀리는 상태가 아니므로 그렇게 말해준다.
            raise RateLimited(
                f"제출이 전면 차단돼 있습니다(한도 0). {ENV_MAX_PER_MIN} 를 1 이상으로 "
                "바꾸기 전에는 기다려도 풀리지 않습니다.",
                retry_after_s=0,
            )
        wait = self.retry_after_s(now)
        raise RateLimited(
            f"이 세션에서 최근 1분 제출이 {limit}건 한도에 도달했습니다. "
            f"{wait}초 뒤 다시 시도하세요. 에이전트 폭주 방지용 차단기입니다 "
            f"(사이트 정책 limits.max_submits_per_min 또는 {ENV_MAX_PER_MIN} 로 조정).",
            retry_after_s=wait,
        )

    def record(self, job_id: str) -> None:
        self._submits.append(time.monotonic())
        if job_id:
            self.session_job_ids.add(str(job_id))

    def submitted_here(self, job_id: str) -> bool:
        return str(job_id) in self.session_job_ids
