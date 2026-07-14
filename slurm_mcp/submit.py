"""sbatch 스크립트 조립 + blast-radius 데니리스트 검증.

설계 원칙(리뷰 수렴): '능력 화이트리스트'(연구잡 유연성을 깎음)가 아니라
'blast-radius 데니리스트'(되돌릴 수 없는 손실 경로만 겨냥). 프로세스가 사용자
euid로 돌므로 이건 보안 경계가 아니라 **footgun 방지**다 — 사용자는 셸로 무엇이든
할 수 있다. 목적은 '프롬프트 인젝션에 조종된 에이전트가 무백업 /data·공유홈에
자동으로 파괴적 잡을 던지는' 사고(confused deputy)를 막는 것.

무백업 자산(리뷰 근거): /data(node-a RAID0 3.3TB, 백업 없음),
/home=/export/home(control NFS 공유마운트 — 여기서의 rm이 실사고로 라이브 배포를
지운 적 있음).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

DEFAULT_TIME = os.environ.get("SLURM_MCP_DEFAULT_TIME", "02:00:00")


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
]

# prolog/epilog에 rm 이 들어가는 위험(잡 훅에서 파괴)
_PROLOG_RM = re.compile(r"#SBATCH\s+--(?:prolog|epilog)=[^\n]*\brm\b", re.IGNORECASE)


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


def _default_output(home: str, job_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", job_name or "job")
    return os.path.join(home, f"slurm-{safe}-%j.out")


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
              f"#SBATCH --chdir={chdir}"]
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
        script = "\n".join(sb) + "\n\n" + spec.command.rstrip() + "\n"

    # blast-radius 스캔(스크립트 전체 대상)
    for pat, msg in _DESTRUCTIVE:
        if pat.search(script):
            violations.append(Violation("reject", f"파괴적 명령 패턴 감지: {msg}"))
    if _PROLOG_RM.search(script):
        violations.append(Violation("reject", "prolog/epilog 훅에서 rm 사용(잡 훅 파괴 위험)"))

    return RenderResult(script, directives, warnings, violations)


def resource_summary(rr: RenderResult) -> dict:
    d = rr.directives
    return {
        "partition": d.get("partition", "(default)"),
        "gres": d.get("gres", "none"),
        "time": d.get("time", "(unset)"),
        "output": d.get("output", "(unset)"),
        "chdir": d.get("chdir", "(unset)"),
    }
