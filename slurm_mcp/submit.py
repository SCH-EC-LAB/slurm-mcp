"""sbatch 스크립트 조립 + blast-radius 데니리스트 검증.

설계 원칙(리뷰 수렴): '능력 화이트리스트'(연구잡 유연성을 깎음)가 아니라
'blast-radius 데니리스트'(되돌릴 수 없는 손실 경로만 겨냥). 프로세스가 사용자
euid로 돌므로 이건 보안 경계가 아니라 **footgun 방지**다 — 사용자는 셸로 무엇이든
할 수 있다. 목적은 '프롬프트 인젝션에 조종된 에이전트가 무백업 /data·공유홈에
자동으로 파괴적 잡을 던지는' 사고(confused deputy)를 막는 것.

무백업·공유 자산(리뷰 근거): 공유 데이터 볼륨,
/home=/export/home(control NFS 공유마운트 — 여기서의 rm이 실사고로 라이브 배포를
지운 적 있음).
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from .config import IdleReclaim

_log = logging.getLogger(__name__)

DEFAULT_TIME = os.environ.get("SLURM_MCP_DEFAULT_TIME", "02:00:00")

#: 잡 안에서 돌 감시자의 설치 위치(홈 기준 상대경로). 홈은 NFS 공유라 control 에 쓰면
#: 계산 노드에서 같은 절대경로로 보인다 — 노드마다 배포할 필요가 없다.
WATCHDOG_REL = ".slurm-mcp/bin/idle_watch.py"

#: 감시자를 띄울 인터프리터. **절대경로로 고정한다** — 잡 환경은 제출자 환경을 상속하므로
#: (`--export=ALL`) `python3` 가 conda/venv 파이썬으로 잡히면 감시자가 그 환경에 묶인다.
#: 감시자는 stdlib 만 쓰므로 시스템 파이썬이면 충분하다(실측: a6000 3.10.12 / pro6000 3.12.3).
WATCHDOG_PYTHON = "/usr/bin/python3"


@dataclass
class SubmitSpec:
    command: str | None = None      # 단순 케이스: 이 명령을 감싸는 스크립트를 생성
    script: str | None = None       # 고급: Claude가 작성한 완전한 sbatch 스크립트
    partition: str | None = None
    gpus: int = 0
    time: str | None = None
    mem: str | None = None
    cpus: int | None = None
    job_name: str | None = None
    chdir: str | None = None
    output: str | None = None
    # ── sbatch 확장(원시 sbatch 로 새던 기능) ─────────────────────────────────
    # 값 검증은 서버가 먼저 한다(`validate_*`). 렌더러는 스크립트 디렉티브와의 충돌만 본다.
    dependency: str | None = None   # --dependency=<값>
    array: str | None = None        # --array=<값>
    script_args: list[str] | None = None   # 스크립트 위치 인자 → `set -- ...` 한 줄
    script_path: str | None = None  # script 를 파일에서 읽었을 때의 해석된 경로(경고·기록용)
    # ── 유휴 반납(감시자 주입) ────────────────────────────────────────────────
    # 🔴 render 는 환경을 읽지 않는다. 아래 값은 **서버가 해석해서** 넘긴다
    #    (정책 로딩·계정·로그 경로는 서버의 관심사고, 렌더러는 순수하게 유지한다).
    idle_reclaim: IdleReclaim | None = None   # None 이면 감시자를 넣지 않는다
    call_id: str | None = None                # 제출 호출과 감시자 이벤트를 잇는 키
    user: str | None = None
    log_path: str | None = None               # 개인 판정 로그(절대경로)
    shared_path: str | None = None            # 공유 사본(<공유디렉토리>/<계정>.jsonl)


@dataclass
class Violation:
    severity: str   # "reject" | "warn"
    message: str


@dataclass
class RenderResult:
    script: str
    directives: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)

    @property
    def rejected(self) -> bool:
        return any(v.severity == "reject" for v in self.violations)


# 되돌릴 수 없는 손실을 부르는 명령 패턴(footgun). 공유 루트를 겨냥한 것만.
_DESTRUCTIVE = [
    (re.compile(r"\brm\s+-[a-z]*[rf][a-z]*\b[^\n]*"
                r"(?:\s|=|:)(?:/|/home|/data|/export|/etc|/var|\$HOME|~)(?:/\*| |/|$)",
                re.IGNORECASE),
     "공유/시스템 경로를 겨냥한 rm -rf (무백업 /data·공유홈 파괴 위험)"),
    (re.compile(r"\brm\s+-[a-z]*[rf][a-z]*\b[^\n]*\*", re.IGNORECASE),
     "와일드카드 rm -rf (광범위 삭제 위험)"),
    (re.compile(r"\bmkfs\b|\bdd\b[^\n]*of=/dev/|>\s*/dev/sd", re.IGNORECASE),
     "디스크/디바이스 직접 쓰기(mkfs/dd/>dev)"),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\}\s*;", ),
     "fork bomb 패턴"),
    (re.compile(r"\bchmod\s+-R\s+0*0{2,}\s+/", re.IGNORECASE),
     "루트 대상 재귀 chmod 000"),
    # 아래 3종은 위 rm/mkfs/dd/chmod 어휘를 우회하던 표현이다(2026-09-08 적대 코퍼스 실측:
    # 파괴 의도가 같은데 데니리스트 어디에도 매치하지 않아 통과했다). 공유 루트를 겨냥한 것만 잡는다.
    (re.compile(r"\bfind\b[^\n]*(?:\s|=|:)(?:/|/home|/data|/export|/etc|/var|\$HOME|~)[^\n]*"
                r"(?:-delete\b|-exec\s+rm\b|-execdir\s+rm\b)", re.IGNORECASE),
     "공유/시스템 경로를 겨냥한 find -delete / find -exec rm (rm 데니리스트 우회)"),
    # shred 는 복구 불가 삭제이고 잡 스크립트에 정당한 용례가 사실상 없다 —
    # 절대경로·홈 경로를 대상으로 하면 잡는다(상대경로 스크래치는 통과).
    (re.compile(r"\bshred\b[^\n]*\s(?:/|\$HOME|~)", re.IGNORECASE),
     "shred 로 파일 파괴(복구 불가) — 절대·홈 경로 대상"),
    (re.compile(r"\brm\b[^\n]*--no-preserve-root", re.IGNORECASE),
     "rm --no-preserve-root (루트 보호 해제)"),
]

#: GPU 마스크 직접 설정. Slurm 이 GRES 로 배정한 값을 덮어쓰면 **정책이 모르는 카드**에 올라간다.
#: 이 사이트에서는 그것이 교수님 vLLM 카드(무백업 손실 급 사고)를 뜻한다 —
#: `gres.conf` 에 없는 카드는 Slurm 이 배정도 안 하지만 **차단도 하지 않기 때문**이다
#: (ConstrainDevices 는 Slurm 이 아는 GRES 에만 적용된다, 2026-08-16 실측).
#: 읽기(`echo $CUDA_VISIBLE_DEVICES`)는 막지 않는다 — 대입만 잡는다.
#: 대입만 잡는다 — 앞에 `$`·`{` 가 있으면 읽기다(`echo $CUDA_VISIBLE_DEVICES`).
#: `#SBATCH --export=ALL,CUDA_VISIBLE_DEVICES=0` 처럼 콤마 뒤에 오는 형태도 대입이다
#: (2026-09-08 적대 코퍼스 실측에서 이 형태가 앞선 정규식을 빠져나갔다).
_CVD_SET = re.compile(r"(?<![\$\{\w])CUDA_VISIBLE_DEVICES\s*=")

# prolog/epilog에 rm 이 들어가는 위험(잡 훅에서 파괴)
_PROLOG_RM = re.compile(r"#SBATCH\s+--(?:prolog|epilog)=[^\n]*\brm\b", re.IGNORECASE)

#: 따옴표로 경로를 감싸면 위 패턴이 경로를 못 알아봤다(2026-09-29 실측, 0.4.2: `rm -rf '/'`·`rm -rf "/"`·
#: `rm -rf '/data'` 가 거부 없이 통과했다). 셸은 따옴표·역슬래시를 떼고 **같은 인자**를 받으므로 검사도 그렇게
#: 뗀 사본을 하나 더 본다 — 원문과 사본 중 하나라도 걸리면 거부한다(따옴표 유무로 판정이 갈리지 않게).
#: 사본은 검사에만 쓰고 제출하는 스크립트는 원문 그대로다.
_BRACE_VAR = re.compile(r"\$\{(\w+)\}")
_BACKSLASH = re.compile(r"\\(.)")


def shell_unquoted(text: str) -> str:
    """검사용 사본 — `$'…'`·`'…'`·`"…"` 의 따옴표와 역슬래시 이스케이프를 떼고 `${VAR}` 를 `$VAR` 로 바꾼다."""
    t = text.replace("$'", "'").replace('$"', '"')
    t = _BACKSLASH.sub(r"\1", t)
    t = t.replace("'", "").replace('"', "")
    return _BRACE_VAR.sub(r"$\1", t)


def _under(path: str, root: str) -> bool:
    try:
        rp = os.path.realpath(os.path.expanduser(path))
        rr = os.path.realpath(root)
        return rp == rr or rp.startswith(rr + os.sep)
    except OSError:
        return False


def _strip_fmt(path: str) -> str:
    """--output 의 %j/%x 등 포맷 토큰을 지운 뒤 디렉토리만 남긴다."""
    p = re.sub(r"%\w", "X", path)
    return os.path.dirname(p) or "."


def _has_directive(script: str, long_opt: str) -> bool:
    return bool(re.search(rf"^#SBATCH\s+{re.escape(long_opt)}\b", script, re.MULTILINE))


def _gres_gpu_count(gres: str) -> int | None:
    """--gres 값에서 GPU 개수를 관대하게 추출. 파싱 불가면 None.

    sbatch 표기 규칙(name[:type][:count]) 기준으로 gpu 항목만 본다:
    'gpu:2'→2, 'gpu:a6000:2'→2, 'gpu:a6000'→1(타입만·count 생략), 'gpu'→1.
    콤마로 여러 자원이 붙어도 gpu 항목만 골라 센다.
    """
    for part in gres.split(","):
        fields = part.strip().split(":")
        if fields[0] != "gpu":
            continue
        if len(fields) == 1:            # 'gpu'
            return 1
        last = fields[-1]
        if last.isdigit():              # '...:2' → 마지막이 count
            return int(last)
        if len(fields) == 2:            # 'gpu:a6000' → 타입만, count 생략=1
            return 1
        return None                     # 'gpu:type:x' 처럼 해석 불가
    return None


def _default_output(home: str, job_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", job_name or "job")
    return os.path.join(home, f"slurm-{safe}-%j.out")


# ── sbatch 확장 값 검증(의존성·배열·스크립트 파일·인자) ─────────────────────────
# 전부 「잘못된 값이면 사유 문자열, 괜찮으면 None」 형태다 — 서버가 제출 전에 불러
# 다른 검증 오류와 같은 `{"error": ...}` 로 돌려준다. 값이 디렉티브 한 줄에 그대로
# 들어가므로 문자 집합을 좁게 잡는다(줄바꿈 하나로 임의 디렉티브를 끼울 수 있다).

#: 배열 한 번에 만들 수 있는 태스크 수 상한. 폭주한 에이전트가 `0-99999` 한 줄로
#: 큐를 채우는 것을 막는다(제출 한도는 호출 수만 세고 태스크 수는 모른다).
MAX_ARRAY_TASKS = 1000

#: script_path 로 읽을 파일 크기 상한. 잡 스크립트가 이보다 크면 데이터가 섞인 것이다.
MAX_SCRIPT_BYTES = 256 * 1024

MAX_SCRIPT_ARGS = 64
MAX_SCRIPT_ARG_LEN = 4096

_DEP_TYPES = ("after", "afterok", "afternotok", "afterany", "aftercorr", "afterburstbuffer")
_DEP_CHARS = re.compile(r"^[A-Za-z0-9:_,?+]+$")
#: jobid = 숫자, 선택적 `_<배열 인덱스>`, 선택적 `+<분>`(sbatch `after:jobid+time`).
_DEP_TERM = re.compile(
    rf"^(?:singleton|(?:{'|'.join(_DEP_TYPES)})(?::\d+(?:_\d+)?(?:\+\d+)?)+)$")
_ARRAY_RE = re.compile(r"^\d+(-\d+)?(:\d+)?(,\d+(-\d+)?(:\d+)?)*(%\d+)?$")
_ARRAY_PART = re.compile(r"^(\d+)(?:-(\d+))?(?::(\d+))?$")


def validate_dependency(value: str) -> str | None:
    """`--dependency` 값. 항은 전부 `,`(모두 충족) 또는 전부 `?`(하나라도) 로 잇는다 — 섞으면
    sbatch 가 거부하므로 여기서 미리 막는다. `after*` 는 jobid 가 하나 이상, `singleton` 은 없다."""
    if not isinstance(value, str) or not _DEP_CHARS.match(value):
        return (f"dependency 값({value!r})에 허용되지 않은 문자가 있습니다 "
                f"(영숫자와 : _ , ? + 만). 예: afterok:1234 또는 afterany:1234_2,singleton")
    if "," in value and "?" in value:
        return f"dependency 값({value!r})에 , 와 ? 를 섞을 수 없습니다(모두=, / 하나라도=?)."
    for term in re.split(r"[,?]", value):
        if not _DEP_TERM.match(term):
            return (f"dependency 항 {term!r} 을 해석할 수 없습니다. "
                    f"{'/'.join(_DEP_TYPES)} 는 :<jobid> 가 하나 이상 필요하고 "
                    f"singleton 은 jobid 를 받지 않습니다.")
    return None


def array_task_count(value: str) -> int:
    """`--array` 값이 만들 태스크 수. `%N`(동시 실행 상한)은 개수와 무관하다.
    형식이 틀리면 ValueError — `validate_array` 가 정규식을 먼저 통과시킨 값만 넣는다."""
    spec = value.split("%", 1)[0]
    total = 0
    for part in spec.split(","):
        m = _ARRAY_PART.match(part)
        if not m:
            raise ValueError(part)
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        step = int(m.group(3)) if m.group(3) is not None else 1
        if hi < lo:
            raise ValueError(f"{part}: 끝({hi})이 시작({lo})보다 작습니다")
        if step < 1:
            raise ValueError(f"{part}: 간격은 1 이상이어야 합니다")
        total += (hi - lo) // step + 1
    return total


def validate_array(value: str) -> str | None:
    if not isinstance(value, str) or not _ARRAY_RE.match(value):
        return (f"array 값({value!r})을 해석할 수 없습니다. 예: 0-9, 1,3,5, 0-99:2, 0-31%4")
    try:
        n = array_task_count(value)
    except ValueError as e:
        return f"array 값({value!r})이 잘못됐습니다: {e}"
    if value.endswith("%0"):
        return f"array 값({value!r})의 동시 실행 상한 %0 은 태스크를 하나도 돌리지 않습니다."
    if n > MAX_ARRAY_TASKS:
        return (f"array 태스크 수 {n}개가 상한 {MAX_ARRAY_TASKS}개를 넘습니다 — "
                f"여러 번에 나눠 제출하세요.")
    return None


def validate_script_args(args) -> str | None:
    if not isinstance(args, (list, tuple)):
        return "script_args 는 문자열 리스트여야 합니다."
    if len(args) > MAX_SCRIPT_ARGS:
        return f"script_args 가 {len(args)}개입니다(상한 {MAX_SCRIPT_ARGS}개)."
    for i, a in enumerate(args):
        if not isinstance(a, str):
            return f"script_args[{i}] 가 문자열이 아닙니다({type(a).__name__})."
        if len(a) > MAX_SCRIPT_ARG_LEN:
            return f"script_args[{i}] 가 {len(a)}자입니다(상한 {MAX_SCRIPT_ARG_LEN}자)."
        if "\x00" in a or "\n" in a:
            return f"script_args[{i}] 에 NUL 또는 줄바꿈이 있습니다 — 한 줄 인자만 넘길 수 있습니다."
    return None


def read_script_file(path: str) -> tuple[str, str]:
    """script_path → (해석된 절대경로, 내용). 실패하면 사유를 담은 ValueError.

    서버는 호출 사용자 신원으로 도므로 파일 권한은 평소대로 적용된다(남의 0600 파일은
    못 읽는다). 크기는 읽기 전에 stat 으로, 읽은 뒤 실제 바이트로 한 번 더 본다
    (그 사이에 파일이 자랄 수 있다).
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("script_path 가 비어 있습니다.")
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.exists(real):
        raise ValueError(f"script_path 파일이 없습니다: {real}")
    if not os.path.isfile(real):
        raise ValueError(f"script_path 가 일반 파일이 아닙니다(디렉토리 등): {real}")
    try:
        size = os.stat(real).st_size
        if size > MAX_SCRIPT_BYTES:
            raise ValueError(f"script_path 파일이 {size}바이트입니다(상한 {MAX_SCRIPT_BYTES}바이트).")
        with open(real, "rb") as fh:
            data = fh.read(MAX_SCRIPT_BYTES + 1)
    except OSError as e:
        raise ValueError(f"script_path 를 읽지 못했습니다: {e}") from e
    if len(data) > MAX_SCRIPT_BYTES:
        raise ValueError(f"script_path 파일이 상한 {MAX_SCRIPT_BYTES}바이트를 넘습니다.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"script_path 파일이 UTF-8 이 아닙니다: {e}") from e
    if not text.strip():
        raise ValueError(f"script_path 파일이 비어 있습니다: {real}")
    return real, text


def args_line(args: list[str]) -> str:
    """스크립트 위치 인자를 세우는 한 줄. 스크립트가 stdin 으로 sbatch 에 들어가므로
    `sbatch script.sh a b` 처럼 인자 자리가 없다 — 대신 헤더 뒤에서 `$@` 를 세운다."""
    return "set -- " + " ".join(shlex.quote(a) for a in args)


# ── 유휴 반납 감시자 주입 ─────────────────────────────────────────────────────

def header_end_index(lines: list[str]) -> int:
    """sbatch 헤더가 끝나는 줄 번호 = **첫 비주석·비공백 줄**의 인덱스.

    🔴 왜 필요한가. sbatch 는 첫 비주석·비공백 줄을 만나는 순간 `#SBATCH` 읽기를 멈춘다.
    감시자 기동 줄은 주석이 아니라 **명령**이라, 스크립트 모드에서 지금처럼 shebang
    바로 뒤에 끼우면 그 아래 사용자의 `#SBATCH` 가 통째로 무시된다(--time·--gres 가
    조용히 사라진다). 그래서 디렉티브 주입이 다 끝난 **최종 스크립트**에서 헤더 끝을
    다시 찾아 그 앞에 넣는다. 명령 모드도 같은 함수를 쓴다(헤더 뒤, 명령 앞).

    주석만 있는 스크립트면 `len(lines)`(= 끝에 붙인다).
    """
    i = 1 if (lines and lines[0].startswith("#!")) else 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped and not stripped.startswith("#"):
            break
        i += 1
    return i


def idle_block(spec: SubmitSpec, job_name: str | None = None) -> str:
    """감시자 기동 두 줄(주석 1 + 명령 1). `spec.idle_reclaim` 이 None 이면 호출하지 않는다.

    - `setsid nohup ... &` — 잡 본체와 무관하게 백그라운드로 띄운다. 잡이 끝나면
      slurmstepd 가 cgroup 째로 정리하므로 별도 종료 처리는 두지 않는다.
    - `2>/dev/null` 만 버린다. **stdout 은 그대로 둔다** — 경고 한 줄이 잡의 `--output`
      파일에 남아야 사용자가 왜 반납됐는지 안다(/dev/null 로 보내면 아무도 못 본다).
    - 값은 전부 `shlex.quote` — 잡 이름·경로에 공백이나 따옴표가 들어와도 인자가 쪼개지지 않는다.
    """
    ir = spec.idle_reclaim
    assert ir is not None
    name = job_name or spec.job_name or ""
    args = [
        "--job", '"$SLURM_JOB_ID"',
        # 배열 태스크면 감시자가 `scancel <배열잡>_<태스크>` 로 **자기 태스크만** 취소한다
        # (`idle_watch.WatchConfig.cancel_target`). 배열이 아니면 둘 다 빈 문자열이다.
        "--array-job", '"${SLURM_ARRAY_JOB_ID:-}"',
        "--array-task", '"${SLURM_ARRAY_TASK_ID:-}"',
        "--call-id", shlex.quote(spec.call_id or ""),
        "--user", shlex.quote(spec.user or ""),
        "--job-name", shlex.quote(name),
        "--minutes", str(ir.minutes),
        "--util-thr", f"{ir.util_thr:g}",
        "--cpu-thr", f"{ir.cpu_thr_s:g}",
        "--every", str(ir.check_every_s),
        "--grace", str(ir.grace_s),
        "--action", shlex.quote(ir.action),
        "--log", shlex.quote(spec.log_path or ""),
    ]
    if spec.shared_path:
        args += ["--shared", shlex.quote(spec.shared_path)]
    # 경로는 상수라 따옴표만 두른다(`shlex.quote` 는 `$HOME` 확장까지 막아 버린다).
    watchdog = f'"$HOME/{WATCHDOG_REL}"'
    return (
        f"# slurm-mcp idle-reclaim: {ir.minutes}분 유휴(GPU≤{ir.util_thr:g}% ∧ CPU 정지) "
        f"→ {ir.action}. 끄려면 submit_job(idle_reclaim=False)\n"
        f"setsid nohup {WATCHDOG_PYTHON} {watchdog} " + " ".join(args) + " 2>/dev/null &"
    )


def ensure_watchdog(home: str) -> Path | None:
    """패키지 안의 `idle_watch.py` 를 `~/.slurm-mcp/bin/` 에 최신본으로 둔다. 경로 또는 None.

    - **내용 해시로 비교**해 같으면 건드리지 않는다(매 제출마다 홈에 쓰지 않는다).
    - 다르면 임시 파일 + `os.replace` 로 **원자적 교체** — 잡이 돌고 있는 중에 반쯤 쓰인
      파일을 읽는 일이 없어야 한다(홈은 NFS 공유라 다른 노드가 동시에 읽고 있다).
    - 실패하면 예외를 올리지 않고 None + 경고. 감시자 설치 실패가 **제출을 막으면 안 된다**
      (호출측이 주입을 생략하고 그 사실을 payload 경고로 알린다).
    """
    src = Path(__file__).parent / "idle_watch.py"
    dst = Path(home) / WATCHDOG_REL
    try:
        data = src.read_bytes()
        want = hashlib.sha256(data).hexdigest()
        if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest() == want:
            return dst
        dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
        return dst
    except OSError:
        _log.warning("유휴 반납 감시자를 설치하지 못했습니다: %s → %s", src, dst, exc_info=True)
        return None


def render(spec: SubmitSpec, home: str) -> RenderResult:
    """SubmitSpec → 최종 sbatch 스크립트 + 주입된 디렉티브 + 경고/거부."""
    warnings: list[str] = []
    violations: list[Violation] = []
    directives: dict[str, str] = {}

    job_name = spec.job_name or "claude-job"

    def note_time(val: str | None) -> str:
        if not val:
            warnings.append(f"--time 미지정 → 무경계 잡 방지 위해 기본값 {DEFAULT_TIME} 주입")
            return DEFAULT_TIME
        return val

    def check_output_path(path: str) -> None:
        d = _strip_fmt(path)
        if not _under(d, home):
            if _under(d, "/data") or d.startswith("/data"):
                violations.append(Violation(
                    "warn", f"--output 경로가 무백업 /data({d})를 가리킴. "
                            f"의도한 게 맞는지 확인(백업 없음). dry_run으로 검토 권장."))
            else:
                violations.append(Violation(
                    "warn", f"--output 경로가 홈({home}) 밖({d})을 가리킴. 접근/권한 확인 필요."))

    if spec.script:
        # Claude 작성 스크립트를 사용자 신원으로 통과 — 누락된 안전 디렉티브만 주입.
        lines = spec.script.splitlines()
        if not lines or not lines[0].startswith("#!"):
            lines.insert(0, "#!/bin/bash")
        inject: list[str] = []
        if not _has_directive(spec.script, "--job-name") and not _has_directive(spec.script, "-J"):
            if spec.job_name:
                inject.append(f"#SBATCH --job-name={spec.job_name}")
                directives["job_name"] = spec.job_name
        else:
            m = re.search(r"^#SBATCH\s+(?:--job-name[=\s]+|-J\s*)(\S+)", spec.script, re.MULTILINE)
            if m:
                directives["job_name"] = m.group(1)
        if not _has_directive(spec.script, "--time") and not _has_directive(spec.script, "-t"):
            t = note_time(None)
            inject.append(f"#SBATCH --time={t}")
            directives["time"] = t
        if not _has_directive(spec.script, "--output") and not _has_directive(spec.script, "-o"):
            out = _default_output(home, job_name)
            inject.append(f"#SBATCH --output={out}")
            directives["output"] = out
            check_output_path(out)
        else:
            m = re.search(r"^#SBATCH\s+(?:--output=|-o\s+)(\S+)", spec.script, re.MULTILINE)
            if m:
                directives["output"] = m.group(1)
                check_output_path(m.group(1))
        if not _has_directive(spec.script, "--chdir") and not _has_directive(spec.script, "-D"):
            inject.append(f"#SBATCH --chdir={home}")
            directives["chdir"] = home
        else:
            # 스크립트가 직접 적은 --chdir 는 값 검사가 아예 없었다(2026-09-08 실측).
            # command 모드(아래)와 같은 기준으로 경고를 남긴다.
            m = re.search(r"^#SBATCH\s+(?:--chdir=|-D\s+)(\S+)", spec.script, re.MULTILINE)
            if m:
                directives["chdir"] = m.group(1)
                if not _under(m.group(1), home) and not m.group(1).startswith("/tmp"):
                    violations.append(Violation(
                        "warn", f"--chdir 가 홈 밖({m.group(1)})입니다. 접근 가능한지 확인하세요."))
        # --partition: 배치 결정을 존중(스크립트에 없으면 주입, 있으면 값 비교)
        if not _has_directive(spec.script, "--partition") and not _has_directive(spec.script, "-p"):
            if spec.partition:
                inject.append(f"#SBATCH --partition={spec.partition}")
                directives["partition"] = spec.partition
        else:
            m = re.search(r"^#SBATCH\s+(?:--partition=|-p\s+)(\S+)", spec.script, re.MULTILINE)
            if m:
                directives["partition"] = m.group(1)   # 실제 유효값=스크립트 값
                if spec.partition and m.group(1) != spec.partition:
                    warnings.append(
                        f"스크립트의 --partition={m.group(1)}가 배치 결정({spec.partition})과 "
                        f"다릅니다 — 스크립트 값이 우선됩니다")
        # --gres: 배치 결정을 존중(gres는 short form 없음)
        if not _has_directive(spec.script, "--gres"):
            if spec.gpus and spec.gpus > 0:
                inject.append(f"#SBATCH --gres=gpu:{int(spec.gpus)}")
                directives["gres"] = f"gpu:{int(spec.gpus)}"
        else:
            m = re.search(r"^#SBATCH\s+--gres=(\S+)", spec.script, re.MULTILINE)
            if m:
                directives["gres"] = m.group(1)        # 실제 유효값=스크립트 값
                if spec.gpus and spec.gpus > 0:
                    cnt = _gres_gpu_count(m.group(1))
                    if cnt is None:
                        warnings.append(
                            f"스크립트의 --gres={m.group(1)} 표기에서 GPU 수를 확인할 수 "
                            f"없습니다 — 배치 결정({int(spec.gpus)} GPU)이 반영됐는지 직접 확인하세요")
                    elif cnt != int(spec.gpus):
                        warnings.append(
                            f"스크립트의 --gres={m.group(1)}(GPU {cnt}개)가 배치 결정"
                            f"({int(spec.gpus)}개)과 다릅니다 — 스크립트 값이 우선됩니다")
        # --nodes: 멀티GPU는 단일 노드에 배치해야 하므로 누락 시 1로 고정
        if not _has_directive(spec.script, "--nodes") and not _has_directive(spec.script, "-N"):
            inject.append("#SBATCH --nodes=1")
            directives["nodes"] = "1"
        # --dependency / --array: 스크립트에 이미 있으면 같은 값은 한 번만, 다른 값은 거부.
        # (partition·gres 처럼 「스크립트 우선」으로 두지 않는다 — 의존성·배열이 조용히 다른
        #  값으로 나가면 잡이 엉뚱한 순서로 돌거나 태스크 수가 바뀐다. 둘 중 무엇이 맞는지
        #  서버가 정할 수 없으니 호출자에게 되묻는다.)
        for key, long_opt, short_opt, want in (
                ("dependency", "--dependency", "-d", spec.dependency),
                ("array", "--array", "-a", spec.array)):
            # 짧은 형식은 붙여 쓸 수 있어(`-a0-3`) `_has_directive` 의 \b 로는 못 잡는다 — 값 정규식도 본다.
            m = re.search(rf"^#SBATCH\s+(?:{re.escape(long_opt)}[=\s]+|{re.escape(short_opt)}[=\s]*)(\S+)",
                          spec.script, re.MULTILINE)
            if not m and not _has_directive(spec.script, long_opt) \
                    and not _has_directive(spec.script, short_opt):
                if want:
                    inject.append(f"#SBATCH {long_opt}={want}")
                    directives[key] = want
                continue
            have = m.group(1) if m else None
            if have is not None:
                directives[key] = have
            if want and have != want:
                violations.append(Violation(
                    "reject", f"스크립트의 {long_opt}={have}와 {key}={want} 파라미터가 다릅니다 — "
                              f"둘 중 하나만 남기세요(같은 값이면 한 번만 적용됩니다)."))
        if spec.script_path and not _has_directive(spec.script, "--chdir") \
                and not _has_directive(spec.script, "-D"):
            warnings.append(
                f"script_path({spec.script_path})의 상대경로는 파일 위치가 아니라 주입된 "
                f"--chdir={home} 기준으로 풀립니다. 파일 폴더에서 돌리려면 스크립트에 "
                f"#SBATCH --chdir=<경로> 를 적으세요.")
        # shebang 다음 줄에 삽입
        body = "\n".join(lines[1:])
        script = lines[0] + "\n" + "\n".join(inject) + ("\n" if inject else "") + body + "\n"
    else:
        if not spec.command:
            violations.append(Violation("reject", "command 또는 script 중 하나는 필수입니다."))
            return RenderResult("", directives, warnings, violations)
        t = note_time(spec.time)
        out = spec.output or _default_output(home, job_name)
        chdir = spec.chdir or home
        directives.update(time=t, output=out, chdir=chdir, job_name=job_name)
        check_output_path(out)
        if spec.chdir and not _under(spec.chdir, home) and not spec.chdir.startswith("/tmp"):
            violations.append(Violation(
                "warn", f"--chdir 가 홈 밖({spec.chdir})입니다. 접근 가능한지 확인하세요."))
        sb = ["#!/bin/bash",
              f"#SBATCH --job-name={job_name}",
              f"#SBATCH --time={t}",
              f"#SBATCH --output={out}",
              f"#SBATCH --chdir={chdir}",
              "#SBATCH --nodes=1"]   # 단일 노드 고정(멀티GPU는 한 노드에 있어야 함)
        directives["nodes"] = "1"
        if spec.partition:
            sb.append(f"#SBATCH --partition={spec.partition}")
            directives["partition"] = spec.partition
        if spec.gpus and spec.gpus > 0:
            sb.append(f"#SBATCH --gres=gpu:{int(spec.gpus)}")
            directives["gres"] = f"gpu:{int(spec.gpus)}"
        if spec.cpus:
            sb.append(f"#SBATCH --cpus-per-task={int(spec.cpus)}")
        if spec.mem:
            sb.append(f"#SBATCH --mem={spec.mem}")
        if spec.dependency:
            sb.append(f"#SBATCH --dependency={spec.dependency}")
            directives["dependency"] = spec.dependency
        if spec.array:
            sb.append(f"#SBATCH --array={spec.array}")
            directives["array"] = spec.array
        script = "\n".join(sb) + "\n\n" + spec.command.rstrip() + "\n"

    # 스크립트 위치 인자 — 헤더(마지막으로 **유효한** `#SBATCH`) 바로 뒤에 `set --` 한 줄.
    # 🔴 헤더 앞이나 중간에 두면 그 아래 `#SBATCH` 가 전부 무시된다(`header_end_index` 참고).
    # 감시자 줄보다 먼저 넣는다 — 감시자는 아래에서 다시 헤더 끝(= 이 줄 앞)에 들어간다.
    if spec.script_args:
        lines = script.splitlines()
        at = header_end_index(lines)
        lines.insert(at, args_line(spec.script_args))
        script = "\n".join(lines) + "\n"
        directives["script_args"] = str(len(spec.script_args))
        dead = [ln for ln in lines[at + 1:] if re.match(r"^#SBATCH\b", ln)]
        if dead:
            warnings.append(
                f"첫 명령 뒤에 있는 #SBATCH {len(dead)}줄은 sbatch 가 읽지 않습니다"
                f"(예: {dead[0].strip()}) — 헤더로 올리세요.")

    # 유휴 반납 감시자 주입 — 디렉티브가 다 들어간 **최종 스크립트**에서 헤더 끝을 찾는다.
    # (스크립트 모드는 shebang 바로 뒤에 디렉티브를 끼우므로, 여기서 다시 계산해야
    #  사용자가 직접 적은 `#SBATCH` 가 명령 줄 뒤로 밀려 무시되는 일이 없다.)
    if spec.idle_reclaim is not None:
        lines = script.splitlines()
        at = header_end_index(lines)
        lines[at:at] = idle_block(spec, directives.get("job_name") or spec.job_name).splitlines()
        script = "\n".join(lines) + "\n"
        directives["idle_reclaim"] = f"{spec.idle_reclaim.action}:{spec.idle_reclaim.minutes}m"

    # blast-radius 스캔(스크립트 전체 대상) — 주입한 감시자 줄도 이 스캔을 지난다.
    # 원문과 따옴표를 뗀 사본을 둘 다 본다(0.4.3, `shell_unquoted`).
    scan = (script, shell_unquoted(script))
    for pat, msg in _DESTRUCTIVE:
        if any(pat.search(t) for t in scan):
            violations.append(Violation("reject", f"파괴적 명령 패턴 감지: {msg}"))
    if any(_PROLOG_RM.search(t) for t in scan):
        violations.append(Violation("reject", "prolog/epilog 훅에서 rm 사용(잡 훅 파괴 위험)"))
    if any(_CVD_SET.search(t) for t in scan):
        violations.append(Violation(
            "reject",
            "CUDA_VISIBLE_DEVICES 를 직접 설정하고 있습니다. Slurm 이 GRES 로 배정한 값을 "
            "그대로 쓰세요 — 덮어쓰면 정책이 모르는 카드(이 사이트에서는 상주 서빙 카드)에 "
            "올라가 남의 작업을 죽일 수 있습니다. 특정 GPU 를 원하면 gpu= 로 타입을 지정하세요."))

    return RenderResult(script, directives, warnings, violations)


def resource_summary(rr: RenderResult) -> dict:
    d = rr.directives
    return {
        "partition": d.get("partition", "(default)"),
        "gres": d.get("gres", "none"),
        "nodes": d.get("nodes", "(unset)"),
        "time": d.get("time", "(unset)"),
        "output": d.get("output", "(unset)"),
        "chdir": d.get("chdir", "(unset)"),
        # 감시자가 붙었는지를 dry_run 검토 화면에서 바로 보이게 한다("cancel:60m" 형태).
        "idle_reclaim": d.get("idle_reclaim", "off"),
        "dependency": d.get("dependency", "none"),
        "array": d.get("array", "none"),
    }
