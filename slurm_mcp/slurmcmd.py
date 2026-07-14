"""Slurm 바이너리 subprocess 래퍼.

shell=True 미사용(인젝션 방지), 항상 인자 리스트로 실행. 바이너리 경로는
shutil.which로 자동 감지하되 SLURM_MCP_BIN_DIR로 재정의 가능(비표준 설치 대비).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

DEFAULT_TIMEOUT = float(os.environ.get("SLURM_MCP_CMD_TIMEOUT", "30"))
_BIN_DIR = os.environ.get("SLURM_MCP_BIN_DIR", "").strip() or None


class SlurmUnavailable(RuntimeError):
    """Slurm 바이너리를 찾을 수 없거나 실행할 수 없음(예: submit host가 아님)."""


@dataclass
class CmdResult:
    rc: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.rc == 0


def resolve(binary: str) -> str:
    """slurm 바이너리 절대경로. 없으면 SlurmUnavailable."""
    if _BIN_DIR:
        cand = os.path.join(_BIN_DIR, binary)
        if os.access(cand, os.X_OK):
            return cand
    found = shutil.which(binary)
    if not found:
        raise SlurmUnavailable(
            f"'{binary}' 를 찾을 수 없음. 이 노드가 submit host인지, "
            f"Slurm client가 설치됐는지 확인하세요(SLURM_MCP_BIN_DIR로 경로 지정 가능)."
        )
    return found


def run(binary: str, args: list[str], *, stdin: str | None = None,
        timeout: float = DEFAULT_TIMEOUT) -> CmdResult:
    """slurm 바이너리를 인자 리스트로 실행. stdin 문자열 전달 가능(sbatch 스크립트)."""
    path = resolve(binary)
    try:
        proc = subprocess.run(
            [path, *args],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise SlurmUnavailable(
            f"'{binary}' 가 {timeout}s 안에 응답하지 않음(slurmctld 부하/장애 가능)."
        ) from exc
    return CmdResult(proc.returncode, proc.stdout or "", proc.stderr or "")


def available() -> dict[str, bool]:
    """진단용: 주요 바이너리 가용성 맵."""
    out: dict[str, bool] = {}
    for b in ("squeue", "sinfo", "sacct", "scontrol", "sbatch", "scancel"):
        try:
            resolve(b)
            out[b] = True
        except SlurmUnavailable:
            out[b] = False
    return out
