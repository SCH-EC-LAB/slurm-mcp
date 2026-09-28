#!/usr/bin/env bash
# slurm-mcp 공용 venv 설치·제자리 갱신 — control 에서 **관리자 계정**으로 실행한다(root 아님).
#
# 왜 공용 venv 인가. 계정마다 홈에 venv 를 두면 판이 계정 수만큼 흩어지고, 누가 언제 갱신했는지
# 아무도 모른다. control 에 venv 하나(/opt/slurm-mcp/venv)를 두고 모든 계정이 같은 명령으로
# 등록하면 판은 하나뿐이다:
#   claude mcp add slurm -- ssh <계정>@control -- /opt/slurm-mcp/venv/bin/python -m slurm_mcp
# 서버는 여전히 **각 사용자 신원**으로 돈다(그 계정의 ssh 가 띄운다) — 함께 쓰는 것은 코드뿐이고
# 잡·판정 로그·장부는 전부 각자 홈에 남는다.
#
# 왜 제자리(in-place) 갱신인가. 새 venv 를 만들어 바꿔 끼우면 돌고 있는 세션은 옛 디렉토리를
# 계속 보며 아무것도 모른다. **같은 패키지 디렉토리**의 파일을 바꿔야 돌던 세션의 버전 불일치
# 확인(slurm_mcp/staleness.py)이 「디스크 판이 바뀌었다 — 재시작하라」를 모든 응답에 싣는다.
#
# 사용:
#   scripts/install_shared_venv.sh --wheel dist/slurm_mcp_server-0.4.0-py3-none-any.whl \
#       [--prefix /opt/slurm-mcp/venv] [--python /usr/bin/python3.10] [--constraints c.txt]
#
#   --wheel        설치할 wheel(필수). 판정 기준: 설치 뒤 __version__·dist-info 버전·소스 지문이
#                  전부 이 wheel 과 같아야 한다.
#   --prefix       venv 경로(기본 /opt/slurm-mcp/venv). 없으면 만든다. 부모에 쓸 수 없으면 sudo
#                  한 줄을 알려 주고 멈춘다(exit 3) — 이 스크립트는 sudo 를 부르지 않는다.
#   --python       venv 를 만들 파이썬(기본 /usr/bin/python3.10). 기존 venv 와 판이 다르면 멈춘다.
#   --constraints  pip constraints 파일(의존성 판 고정, 선택).
#
# 종료 코드: 0 성공 · 1 설치·검증 실패(끝 상태가 기대와 다름) · 2 사용법 오류 · 3 sudo 한 번이 필요
set -euo pipefail
umask 022

PREFIX=/opt/slurm-mcp/venv
PYTHON=/usr/bin/python3.10
WHEEL=
CONSTRAINTS=

say() { printf '%s\n' "$*"; }
die() { local code=$1; shift; printf '오류: %s\n' "$*" >&2; exit "$code"; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)        [ $# -ge 2 ] || die 2 "--prefix 에 값이 없습니다"; PREFIX=$2; shift 2 ;;
        --prefix=*)      PREFIX=${1#*=}; shift ;;
        --wheel)         [ $# -ge 2 ] || die 2 "--wheel 에 값이 없습니다"; WHEEL=$2; shift 2 ;;
        --wheel=*)       WHEEL=${1#*=}; shift ;;
        --python)        [ $# -ge 2 ] || die 2 "--python 에 값이 없습니다"; PYTHON=$2; shift 2 ;;
        --python=*)      PYTHON=${1#*=}; shift ;;
        --constraints)   [ $# -ge 2 ] || die 2 "--constraints 에 값이 없습니다"; CONSTRAINTS=$2; shift 2 ;;
        --constraints=*) CONSTRAINTS=${1#*=}; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               die 2 "알 수 없는 인자: $1 (--help 참고)" ;;
    esac
done

# ── 0) 입력 ─────────────────────────────────────────────────────────────────
[ -n "$WHEEL" ] || die 2 "--wheel <경로> 가 필요합니다(--help 참고)"
case "$WHEEL" in *.whl) ;; *) die 2 "wheel(.whl) 이 아닙니다: $WHEEL" ;; esac
[ -f "$WHEEL" ] || die 2 "wheel 파일이 없습니다: $WHEEL"
WHEEL="$(cd "$(dirname "$WHEEL")" && pwd)/$(basename "$WHEEL")"
[ -x "$PYTHON" ] || die 2 "파이썬이 없거나 실행할 수 없습니다: $PYTHON"
if [ -n "$CONSTRAINTS" ]; then
    [ -f "$CONSTRAINTS" ] || die 2 "constraints 파일이 없습니다: $CONSTRAINTS"
    CONSTRAINTS="$(cd "$(dirname "$CONSTRAINTS")" && pwd)/$(basename "$CONSTRAINTS")"
fi
case "$PREFIX" in /*) ;; *) die 2 "--prefix 는 절대경로여야 합니다: $PREFIX" ;; esac
PREFIX=${PREFIX%/}
[ -n "$PREFIX" ] || die 2 "--prefix 가 / 입니다"
# root 로 만들면 그 뒤 갱신마다 sudo 가 필요해진다 — 소유자(관리자 계정)가 곧 갱신 권한이다.
[ "$(id -u)" -ne 0 ] || die 2 "root 로 돌리지 마세요 — venv 를 소유할 관리자 계정으로 실행합니다"
ME=$(id -un)
GRP=$(id -gn)

# wheel 판: 파일 이름이 아니라 METADATA 의 Version(이름은 바뀔 수 있다).
WHEEL_VERSION=$("$PYTHON" -I - "$WHEEL" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    names = z.namelist()
    if "slurm_mcp/__init__.py" not in names:
        sys.exit("wheel 안에 slurm_mcp/__init__.py 가 없습니다 — slurm-mcp wheel 이 아닙니다")
    meta = [n for n in names if n.endswith(".dist-info/METADATA") and n.count("/") == 1]
    if len(meta) != 1:
        sys.exit("wheel 의 METADATA 를 찾지 못했습니다")
    for line in z.read(meta[0]).decode("utf-8").splitlines():
        if line.startswith("Version:"):
            print(line.split(":", 1)[1].strip())
            break
    else:
        sys.exit("METADATA 에 Version 이 없습니다")
PY
) || die 1 "wheel 을 읽지 못했습니다: $WHEEL"
[ -n "$WHEEL_VERSION" ] || die 1 "wheel 버전을 읽지 못했습니다: $WHEEL"

# ── 1) 쓸 수 있는 자리인가(sudo 는 부르지 않는다 — 필요한 한 줄만 알려 준다) ───────────
need_sudo() {
    printf '\n이 계정(%s)으로는 %s 에 쓸 수 없습니다.\ncontrol 에서 한 번만 실행하세요(이후 갱신은 sudo 없이 됩니다):\n  %s\n' \
        "$ME" "$1" "$2" >&2
    exit 3
}
owner_of() {
    "$PYTHON" -I -c 'import os, pwd, sys
st = os.stat(sys.argv[1])
try:
    print(pwd.getpwuid(st.st_uid).pw_name)
except KeyError:
    print(st.st_uid)' "$1"
}
PARENT=$(dirname "$PREFIX")
if [ -e "$PREFIX" ] || [ -L "$PREFIX" ]; then
    { [ -d "$PREFIX" ] && [ ! -L "$PREFIX" ]; } || die 2 "$PREFIX 가 디렉토리가 아닙니다"
    # 🔴 venv 도 빈 디렉토리도 아니면 여기서 멈춘다 — 그런 곳(--prefix /opt 같은 실수)에
    #    chown -R 을 권하면 그 한 줄이 시스템 디렉토리를 넘겨 버린다.
    if [ ! -f "$PREFIX/pyvenv.cfg" ] && [ -n "$(ls -A "$PREFIX")" ]; then
        die 2 "$PREFIX 는 venv 가 아닌데 비어 있지도 않습니다 — venv 자리를 --prefix 로 주세요(예: $PREFIX/venv)"
    fi
    if [ ! -O "$PREFIX" ] || [ ! -w "$PREFIX" ] || [ -n "$(find "$PREFIX" ! -user "$ME" -print -quit)" ]; then
        need_sudo "$PREFIX(소유자 $(owner_of "$PREFIX"), 또는 안에 다른 계정 소유 파일)" \
            "sudo chown -R $ME:$GRP $PREFIX"
    fi
else
    # 가장 가까운 기존 조상에 쓸 수 있으면 직접 만든다(홈 아래 등). 아니면 sudo 한 줄.
    anc=$PARENT
    while [ ! -d "$anc" ]; do anc=$(dirname "$anc"); done
    if [ -w "$anc" ] && [ -x "$anc" ]; then
        mkdir -p "$PARENT"
    elif [ ! -d "$PARENT" ]; then
        need_sudo "$PARENT" "sudo install -d -o $ME -g $GRP -m 755 $PARENT"
    else
        # 이미 있는 남의 디렉토리(/usr/local 등)는 소유자를 바꾸지 않는다 — venv 자리만 넘겨받는다.
        need_sudo "$PARENT" "sudo install -d -o $ME -g $GRP -m 755 $PREFIX"
    fi
fi

# ── 2) venv(없으면 만든다 — 있으면 그대로 두고 제자리 갱신) ─────────────────────────
VPY="$PREFIX/bin/python"
if [ ! -x "$VPY" ]; then
    say "venv 만들기: $PREFIX ($PYTHON)"
    "$PYTHON" -m venv "$PREFIX" \
        || die 1 "venv 를 만들지 못했습니다(ensurepip 가 없으면: sudo apt install python3.10-venv)"
fi
WANT_PY=$("$PYTHON" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')
HAVE_PY=$("$VPY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])') \
    || die 1 "venv 파이썬을 실행하지 못했습니다: $VPY"
[ "$WANT_PY" = "$HAVE_PY" ] \
    || die 1 "기존 venv 는 python $HAVE_PY 로 만들어졌습니다(--python 은 $WANT_PY). 판을 바꾸려면 venv 를 지우고 다시 만드세요(이 스크립트는 지우지 않습니다)"

# ── 3) 설치: 의존성(constraints 준수) → 패키지 자체는 같은 자리에 강제 재설치 ─────────────
# -I: PYTHONPATH·사용자 site 를 무시한다(설치·검증이 다른 곳의 slurm_mcp 를 보지 않게).
PIP=("$VPY" -I -m pip --disable-pip-version-check --no-input)
CONS=()
if [ -n "$CONSTRAINTS" ]; then CONS=(--constraint "$CONSTRAINTS"); fi
say "의존성 설치(constraints: ${CONSTRAINTS:-없음})"
"${PIP[@]}" install ${CONS[@]+"${CONS[@]}"} "$WHEEL" || die 1 "의존성 설치 실패"
# 같은 판을 다시 빌드한 wheel 이어도 파일을 새로 쓴다 — 돌던 세션의 staleness 가 보는 곳이 여기다.
say "패키지 제자리 교체: $(basename "$WHEEL")"
"${PIP[@]}" install --force-reinstall --no-deps "$WHEEL" || die 1 "패키지 교체 실패"

# ── 4) 다른 계정이 읽고 실행할 수 있게 ─────────────────────────────────────────
chmod -R a+rX "$PREFIX" || die 1 "권한 조정 실패: $PREFIX"

# ── 5) 끝 상태 검증 — 어긋나면 0 이 아닌 코드로 끝낸다 ─────────────────────────────
REPORT=$("$VPY" -I - "$WHEEL" "$WHEEL_VERSION" "$PREFIX" <<'PY'
import os, sys, zipfile
from importlib import metadata
from pathlib import Path

wheel, want, prefix = sys.argv[1], sys.argv[2], os.path.realpath(sys.argv[3])
import slurm_mcp
from slurm_mcp import staleness

pkg = Path(slurm_mcp.__file__).resolve().parent
fp = staleness.fingerprint(pkg) or {}
with zipfile.ZipFile(wheel) as z:
    pairs = [(n.split("/", 1)[1], z.read(n)) for n in z.namelist()
             if n.startswith("slurm_mcp/") and n.count("/") == 1 and n.endswith(".py")]
got = {"version": slurm_mcp.__version__, "dist_version": metadata.version("slurm-mcp-server"),
       "src_sha": fp.get("src_sha"), "wheel_src_sha": staleness.src_sha(pairs), "pkg_dir": str(pkg)}
problems = []
if got["version"] != want:
    problems.append(f"__version__ {got['version']} != wheel {want}")
if got["dist_version"] != want:
    problems.append(f"dist-info {got['dist_version']} != wheel {want}")
if got["src_sha"] != got["wheel_src_sha"]:
    problems.append(f"설치된 소스 지문 {got['src_sha']} != wheel 지문 {got['wheel_src_sha']}")
if not str(pkg).startswith(prefix + os.sep):
    problems.append(f"venv 밖의 slurm_mcp 를 import 했습니다: {pkg}")
for k, v in got.items():
    print(f"{k}={v}")
for p in problems:
    print(f"problem={p}")
sys.exit(1 if problems else 0)
PY
) || { printf '%s\n' "$REPORT" >&2; die 1 "설치 결과가 wheel 과 다릅니다(위 problem= 줄)"; }

field() { printf '%s\n' "$REPORT" | sed -n "s/^$1=//p"; }
GOT_VERSION=$(field version)
GOT_SHA=$(field src_sha)
[ "$GOT_VERSION" = "$WHEEL_VERSION" ] || die 1 "설치된 판 $GOT_VERSION != wheel $WHEEL_VERSION"
[ -n "$GOT_SHA" ] || die 1 "설치된 패키지의 소스 지문을 뜨지 못했습니다"

# (| head 로 자르지 않는다 — pipefail 아래에서 head 가 먼저 끝나면 find 가 SIGPIPE 로 죽고 안내 없이 끝난다)
UNREADABLE=$(find "$PREFIX" \( -type f ! -perm -o=r \) -o \( -type d ! -perm -o=rx \))
[ -z "$UNREADABLE" ] \
    || die 1 "다른 계정이 읽을 수 없는 항목이 남았습니다: $(printf '%s\n' "$UNREADABLE" | sed -n '1,5p')"
d=$PREFIX
while [ "$d" != "/" ]; do
    [ -n "$(find "$d" -maxdepth 0 -perm -o=x)" ] \
        || die 1 "다른 계정이 $d 를 지나갈 수 없습니다(o+x 필요) — 설치는 됐지만 이 계정만 쓸 수 있습니다"
    d=$(dirname "$d")
done

say ""
say "공용 venv 준비 완료: $PREFIX (python $HAVE_PY)"
say "  version : $GOT_VERSION (wheel $WHEEL_VERSION, dist-info $(field dist_version))"
say "  src_sha : $GOT_SHA (wheel 과 같음)"
say "  package : $(field pkg_dir)"
say "계정마다 한 번 등록:"
say "  claude mcp add slurm -- ssh <계정>@control -- $VPY -m slurm_mcp"
say "돌고 있던 세션은 재시작해야 새 판을 씁니다(그 전까지 모든 응답 notices 에 stale_server 가 실린다)."
