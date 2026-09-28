"""버전 불일치 경고 — 디스크의 패키지는 새 판인데 이 서버 프로세스는 옛 판으로 돌 때 알린다.

MCP 서버는 Claude Code 세션이 켜질 때 한 번 떠서 세션이 끝날 때까지 산다(stdio). 그 사이에
관리자가 공용 venv 를 **제자리** 갱신하면(`scripts/install_shared_venv.sh`) 디스크의 코드는 새
판인데 돌고 있는 세션은 옛 판 그대로다. 사용자 눈에는 「고쳤다는 버그가 그대로다」로 보이고,
판정 로그에는 어느 판이 남긴 줄인지 가를 근거가 없다.

그래서 import 시점의 지문(버전 + 소스 해시)을 기억해 두고, 도구 응답 때마다(최대
`SLURM_MCP_STALE_CHECK_S` 초에 한 번) **같은 디렉토리의** 디스크 지문과 비교한다. 달라졌으면
재시작할 때까지 **모든 응답**의 `notices` 에 싣는다 — 유휴 반납 알림처럼 한 번 보여 주고 끝내지
않는다(재시작 전에는 계속 사실이다). `stale_server` 이벤트는 프로세스당 처음 한 번만 남긴다.

지문 = `{version, src_sha}`. `src_sha` 는 패키지 디렉토리의 `*.py` 를 이름순으로 `이름 \\0 내용 \\0`
이어 붙인 sha256 의 앞 16자리 — abx 하네스가 도구 판본을 찍는 정의(`abx/mcpu/run_bench.py`
`tool_version.src_sha256`)와 같아서 두 기록을 그대로 맞대 볼 수 있다. 디스크 쪽 버전은 import 하지
않고 `__init__.py` 텍스트에서 정규식으로 읽는다(다시 import 하면 이미 올라온 모듈이 돌아올 뿐이다).

**절대 예외를 올리지 않는다.** 확인에 실패하면 「알 수 없음」(None)이지 경고가 아니다.
"""
from __future__ import annotations

import getpass
import hashlib
import logging
import os
import re
import time
from pathlib import Path

from . import __version__, decisions

_log = logging.getLogger(__name__)

#: 이 프로세스가 올라온 패키지 디렉토리(= `Path(slurm_mcp.__file__).parent`).
PKG_DIR = Path(__file__).parent
INTERVAL_ENV = "SLURM_MCP_STALE_CHECK_S"
DEFAULT_INTERVAL_S = 60.0
_VERSION_RE = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)


def interval_s() -> float:
    """디스크 재확인 간격(초). 숫자가 아니거나 음수면 기본값, `0` 이면 응답마다 본다."""
    raw = os.environ.get(INTERVAL_ENV, "").strip()
    try:
        val = float(raw) if raw else DEFAULT_INTERVAL_S
    except ValueError:
        return DEFAULT_INTERVAL_S
    return val if val >= 0 else DEFAULT_INTERVAL_S


def src_sha(files) -> str:
    """(파일명, 내용 bytes) 쌍들 → 소스 해시 16자리. 이름순으로 정렬해 순회 순서와 무관하다.

    설치 스크립트가 wheel 안의 파일로 같은 값을 계산할 수 있게 파일시스템과 떼어 둔다.
    """
    h = hashlib.sha256()
    for name, data in sorted(files, key=lambda f: f[0]):
        h.update(name.encode("utf-8") + b"\0" + data + b"\0")
    return h.hexdigest()[:16]


def fingerprint(pkg_dir) -> dict | None:
    """디스크에서 읽은 지문 `{version, src_sha}`. 디렉토리를 못 읽거나 `.py` 가 없으면 None."""
    try:
        d = Path(pkg_dir)
        files = [(p.name, p.read_bytes()) for p in d.glob("*.py") if p.is_file()]
        if not files:
            return None
        m = _VERSION_RE.search((d / "__init__.py").read_text(encoding="utf-8"))
        return {"version": m.group(1) if m else None, "src_sha": src_sha(files)}
    except Exception:  # noqa: BLE001 — 설치가 반쯤 진행된 순간(파일 교체 중) 등
        return None


class StaleCheck:
    """한 패키지 디렉토리의 기동 지문과 디스크 지문을 비교한다.

    기본 인스턴스(`_DEFAULT`)는 import 시점에 이 프로세스의 패키지로 만든다. 테스트는 가짜
    디렉토리로 따로 만든다. `boot_version` 을 주면 기동 버전은 **메모리에 올라온** `__version__`
    이다(디스크 텍스트가 아니라).
    """

    def __init__(self, pkg_dir, *, boot_version: str | None = None):
        self.pkg_dir = Path(pkg_dir)
        self.boot = fingerprint(self.pkg_dir)
        if self.boot is not None and boot_version is not None:
            self.boot["version"] = boot_version
        self.disk: dict | None = None
        self._checked_at: float | None = None
        self._notice: str | None = None
        self._logged = False

    def check(self, now: float | None = None) -> str | None:
        """달라졌으면 한국어 알림 문장, 같거나 알 수 없으면 None.

        간격 안의 호출은 **마지막 판정을 그대로** 돌려준다 — 그래서 한 번 잡힌 불일치는 다음
        재확인까지 매 응답에 계속 실린다(재확인 때 디스크가 기동 판으로 돌아왔으면 사라진다).
        """
        try:
            now = time.monotonic() if now is None else float(now)
            if self._checked_at is not None and now - self._checked_at < interval_s():
                return self._notice
            self._checked_at = now
            self._notice = self._compare()
            return self._notice
        except Exception:  # noqa: BLE001
            return None

    def notice(self, now: float | None = None) -> dict | None:
        """`notices` 목록에 얹을 항목(달라졌을 때만)."""
        msg = self.check(now)
        if not msg:
            return None
        return {"event": "stale_server", "message": msg,
                "running": dict(self.boot or {}), "disk": dict(self.disk or {})}

    def _compare(self) -> str | None:
        if self.boot is None:
            return None
        disk = fingerprint(self.pkg_dir)
        self.disk = disk
        if disk is None:
            return None
        if disk["src_sha"] == self.boot["src_sha"] and disk["version"] == self.boot["version"]:
            return None
        boot_v, disk_v = self.boot["version"] or "?", disk["version"] or "?"
        msg = (f"slurm-mcp 가 디스크에서 {disk_v}(src {disk['src_sha']})로 갱신됐지만 이 세션은 "
               f"{boot_v}(src {self.boot['src_sha']})으로 돌고 있습니다 — Claude Code 세션을 "
               "재시작하면 새 판이 적용됩니다.")
        if not self._logged:
            self._logged = True
            decisions.log_event(
                "stale_server", user=getpass.getuser(), path="server", pid=os.getpid(),
                pkg_dir=str(self.pkg_dir), boot_version=self.boot["version"],
                boot_src_sha=self.boot["src_sha"], disk_version=disk["version"],
                disk_src_sha=disk["src_sha"])
            _log.warning("%s", msg)
        return msg


try:
    _DEFAULT: StaleCheck | None = StaleCheck(PKG_DIR, boot_version=__version__)
except Exception:  # noqa: BLE001 — 지문을 못 떠도 서버는 떠야 한다
    _DEFAULT = None


def check(now: float | None = None) -> str | None:
    """이 프로세스의 불일치 알림(간격 안에서는 마지막 판정). 절대 예외를 올리지 않는다."""
    try:
        return _DEFAULT.check(now) if _DEFAULT is not None else None
    except Exception:  # noqa: BLE001
        return None


def notice(now: float | None = None) -> dict | None:
    """`notices` 에 얹을 항목 또는 None. 절대 예외를 올리지 않는다."""
    try:
        return _DEFAULT.notice(now) if _DEFAULT is not None else None
    except Exception:  # noqa: BLE001
        return None
