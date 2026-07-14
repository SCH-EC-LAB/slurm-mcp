"""단일 세션 에이전트 폭주 차단기 (process-local, best-effort).

⚠️ 이것은 '서버측 강제'가 아니다. per-user stdio MCP는 사용자가 직접 띄우는
프로세스라 특권 공유 컴포넌트가 없다 → 이 카운터는 이 프로세스(=한 Claude 세션)
안에서만 산다. 사용자가 세션을 2개 열거나 셸에서 raw sbatch를 치면 우회된다.
사용자 총량/세션횡단 강제는 Slurm QOS의 몫이다(거버넌스 트랙). 이 차단기의 목적은
'한 세션의 에이전트가 잡을 폭주 제출'하는 사고를 완화하는 것뿐이다.
"""
from __future__ import annotations

import os
import time
from collections import deque


class RateLimited(RuntimeError):
    pass


class SessionLimiter:
    def __init__(self, max_per_minute: int | None = None):
        if max_per_minute is None:
            max_per_minute = int(os.environ.get("SLURM_MCP_MAX_SUBMITS_PER_MIN", "6"))
        self.max_per_minute = max_per_minute
        self._submits: deque[float] = deque()
        self.session_job_ids: set[str] = set()

    def _prune(self, now: float) -> None:
        while self._submits and now - self._submits[0] > 60.0:
            self._submits.popleft()

    def check(self) -> None:
        """제출 직전 호출. 한도 초과면 RateLimited."""
        now = time.monotonic()
        self._prune(now)
        if len(self._submits) >= self.max_per_minute:
            raise RateLimited(
                f"이 세션에서 최근 1분 제출이 {self.max_per_minute}건 한도에 도달. "
                f"에이전트 폭주 방지용 차단기입니다. 잠시 후 재시도하거나 "
                f"SLURM_MCP_MAX_SUBMITS_PER_MIN로 한도를 조정하세요."
            )

    def record(self, job_id: str) -> None:
        self._submits.append(time.monotonic())
        if job_id:
            self.session_job_ids.add(str(job_id))

    def submitted_here(self, job_id: str) -> bool:
        return str(job_id) in self.session_job_ids
