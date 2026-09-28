"""인터프리터 부재 확인 — 잡이 첫 줄에서 죽을 인터프리터 경로를 제출 전에 알린다.

**실사고(2026-09-23).** 사용자 venv 의 `bin/python` 이 `/usr/bin/python3.10` 을 가리키는 심볼릭
링크였다. gpu-local-02 에는 `/usr/bin/python3.12` 만 있어서 잡이 첫 줄에서 죽었는데, 스크립트에
`set -e` 가 없어 「완료」를 찍고 끝났다 — Slurm 에는 0초짜리 COMPLETED 로 남았다.

**control 이 스스로 보는 곳과 노드에 묻는 곳.** `/home`(control 의 NFS)과 `/data` 는 세 호스트에서
같은 경로로 같은 내용이 보인다(실측). 서버는 control 에서 호출 사용자로 돌므로 공유 접두사 아래의
링크는 직접 한 단계씩 따라간다. 링크가 공유 접두사 **밖**(`/usr/bin/python3.10` 처럼 노드마다 다른
곳)으로 나가는 순간 거기서 멈추고, 그 경로가 각 노드에 있는지는 노드의 probe(gpu-monitor 가 노드마다
띄우는 작은 HTTP)에 묻는다.

- 공유 경로에서 끝났는데 없다 → **모든 노드에서** 없다(`shared_missing`).
- probe 가 `not_found` → 그 노드에서 없다(`missing`).
- probe 무응답·`host_view=false`(probe 가 호스트 파일시스템을 못 본다)·허용 밖 → **모름**(`unknown`).
  모름은 절대 「없다」로 말하지 않고 경고도 내지 않는다(요약에만 남긴다).

공유 접두사 **자체**(`/home`, `/data`)는 따라가지 않는다 — 「모든 호스트에서 같은 경로」라는 계약의
단위가 접두사이고, control 에서 그 디렉토리가 어떻게 붙어 있는지(심링크·bind·NFS)는 노드에서의
의미와 무관하다(따라가면 control 에만 있는 경로로 새어 노드에 「없다」는 거짓 경고가 난다).

이 확인은 **제출을 막지 않는다.** 경고를 응답에 싣고 판정 로그 `placement` 이벤트에 `interp_check`
요약을 남길 뿐이다. 노드는 병렬로 묻고 전체 대기를 타임아웃 한 번 남짓으로 묶는다.

**어느 노드에 묻나.** 두뇌 경로는 가용 현황 스냅샷에서 고른다(서버 몫). 이스케이프 경로(`partition=`)는
스냅샷이 없어 `partition_nodes()` 가 `sinfo -h -N -p <파티션> -o %N` 로 그 파티션(들)의 노드를 얻는다 —
노드에 물을 경로가 있을 때만 한 번, 60초 캐시.

probe 계약: `GET <probe>/interpreters?path=<abs>&path=<abs>...`(한 번에 최대 16개, 선택적
`Authorization: Bearer <token>`) → `{"ok": true, "host_view": bool, "node": str,
"interpreters": [{"path", "real", "executable"}...], "checks": [{"path"(보낸 그대로), "normalized",
"exists", "executable", "real", "reason": "ok"|"not_found"|"not_executable"|"outside_allowed"|
"no_host_view"|"loop"}]}`.

env:
- `SLURM_MCP_INTERP_CHECK=0` — 끈다(HTTP 도 안 나간다).
- `SLURM_MCP_PROBE_AGENTS="node=url,..."` — 명시하지 않은 노드는 `http://<node>:7779`.
- `SLURM_MCP_PROBE_TOKEN` — 있으면 Bearer 로 보낸다.
- `SLURM_MCP_PROBE_TIMEOUT` — 요청 타임아웃(초, 기본 1.5).
- `SLURM_MCP_SHARED_PREFIXES` — 모든 노드에서 같은 경로로 보이는 접두사(기본 `/home/,/data/`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
import time
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.request import Request, urlopen

from .slurmcmd import run

_log = logging.getLogger(__name__)

SWITCH_ENV = "SLURM_MCP_INTERP_CHECK"
AGENTS_ENV = "SLURM_MCP_PROBE_AGENTS"
TOKEN_ENV = "SLURM_MCP_PROBE_TOKEN"
TIMEOUT_ENV = "SLURM_MCP_PROBE_TIMEOUT"
PREFIXES_ENV = "SLURM_MCP_SHARED_PREFIXES"

DEFAULT_PORT = 7779
DEFAULT_TIMEOUT_S = 1.5
DEFAULT_PREFIXES = ("/home/", "/data/")
#: probe 결과 캐시 수명 — (url, 경로)별. 노드의 인터프리터는 몇 분 사이에 바뀌지 않는다.
CACHE_TTL_S = 300.0
#: 응답하지 않은 probe 를 다시 묻기까지(초). 제출마다 타임아웃을 또 기다리지 않게 한다.
DOWN_TTL_S = 60.0
MAX_CANDIDATES = 8
MAX_PATHS_PER_REQUEST = 16
MAX_NODES = 4
MAX_HOPS = 40
MAX_BODY = 1 << 20
#: 이스케이프 경로의 파티션 → 노드 결과 캐시(초). 파티션 구성은 몇 분 사이에 바뀌지 않는다.
PARTITION_TTL_S = 60.0
#: 그 sinfo 의 타임아웃(초) — slurm 명령 기본(30초)보다 짧게. 확인 하나 때문에 제출이 오래 멈추면 안 된다.
PARTITION_TIMEOUT_S = 5.0

#: shebang 인터프리터 중 확인하지 않는 셸 — 렌더러가 모든 스크립트에 `#!/bin/bash` 를 넣으므로
#: 이걸 물으면 제출마다 probe 왕복만 늘고 얻는 게 없다.
_SHELLS = frozenset({"/bin/sh", "/bin/bash", "/bin/dash", "/bin/zsh",
                     "/usr/bin/sh", "/usr/bin/bash", "/usr/bin/dash", "/usr/bin/zsh"})
_PY_SUFFIX = re.compile(r"/bin/python(?:3(?:\.\d+)?)?$")
_ACTIVATE = "/bin/activate"
#: 셸 한 줄을 낱말로 — 공백과 `; & | ( ) < >` 백틱에서 끊는다(따옴표는 낱말 안에 남겨 뒤에서 지운다).
_TOKEN = re.compile(r"[^\s;&|()<>`]+")
#: `VAR=값`·`--opt=값` 대입의 값 쪽.
_ASSIGN = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*|--?[A-Za-z0-9][\w-]*)=(.*)$")


def enabled() -> bool:
    """`SLURM_MCP_INTERP_CHECK=0` 이면 False(기본 켜짐)."""
    return os.environ.get(SWITCH_ENV, "").strip() != "0"


def probe_timeout() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    try:
        val = float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        return DEFAULT_TIMEOUT_S
    return val if val > 0 else DEFAULT_TIMEOUT_S


def prefixes_from_env() -> tuple[str, ...]:
    """공유 접두사(끝 `/` 로 정규화). 비었으면 기본값."""
    raw = os.environ.get(PREFIXES_ENV, "")
    out = []
    for p in raw.split(","):
        p = p.strip()
        if p.startswith("/"):
            out.append(p.rstrip("/") + "/")
    return tuple(out) or DEFAULT_PREFIXES


def probe_map(nodes) -> dict[str, str]:
    """노드명 → probe URL. `availability.agent_map` 과 같은 규칙(`node=url` 콤마 목록, 나머지는 유도)."""
    explicit: dict[str, str] = {}
    for pair in os.environ.get(AGENTS_ENV, "").split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        node, _, url = pair.partition("=")
        node, url = node.strip(), url.strip().rstrip("/")
        if node and url:
            explicit[node] = url
    return {n: explicit.get(n, f"http://{n}:{DEFAULT_PORT}") for n in nodes}


# ── 후보 추출(순수) ──────────────────────────────────────────────────────────

def _expand_home(tok: str, home: str) -> str | None:
    h = (home or "").rstrip("/")
    for pre in ("~/", "$HOME/", "${HOME}/"):
        if tok.startswith(pre):
            return f"{h}/{tok[len(pre):]}" if h else None
    return tok


def _path_token(tok: str, home: str) -> str | None:
    """낱말 하나 → 절대경로(홈 확장 후) 또는 None. 다른 `$변수` 가 남으면 None(값을 모른다)."""
    tok = tok.replace('"', "").replace("'", "")
    m = _ASSIGN.match(tok)
    if m:
        tok = m.group(1)
    tok = _expand_home(tok, home) or ""
    if not tok.startswith("/") or "$" in tok:
        return None
    return tok


def extract_candidates(script: str, home: str) -> list[str]:
    """스크립트에서 확인할 인터프리터 경로(순수). 등장 순서, 중복 없이, 최대 8개.

    - shebang 의 절대경로 인터프리터(`/usr/bin/env …`·맨 이름·셸은 뺀다).
    - 절대 / `~/` / `$HOME/` / `${HOME}/` 경로 중 `/bin/python`·`/bin/python3`·`/bin/python3.N`
      으로 끝나는 낱말(따옴표를 벗기고, `VAR=경로` 대입도 본다).
    - `source`·`.` 뒤의 `<접두사>/bin/activate` → `<접두사>/bin/python`.
    주석 줄(`#SBATCH` 포함)은 보지 않는다.
    """
    out: list[str] = []

    def add(p):
        if p and p not in out and len(out) < MAX_CANDIDATES:
            out.append(p)

    lines = (script or "").splitlines()
    body = lines
    if lines and lines[0].startswith("#!"):
        body = lines[1:]
        words = lines[0][2:].split()
        interp = words[0] if words else ""
        if (interp.startswith("/") and "$" not in interp and os.path.basename(interp) != "env"
                and interp not in _SHELLS):
            add(interp)
    for ln in body:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = _TOKEN.findall(s)
        for i, tok in enumerate(toks):
            if tok in ("source", ".") and i + 1 < len(toks):
                nxt = _path_token(toks[i + 1], home)
                if nxt and nxt.endswith(_ACTIVATE):
                    add(nxt[: -len(_ACTIVATE)] + "/bin/python")
                continue
            p = _path_token(tok, home)
            if p and _PY_SUFFIX.search(p):
                add(p)
    return out


# ── control 쪽 해석 ───────────────────────────────────────────────────────────

def _shared_root(path: str, prefixes) -> str | None:
    """path 가 속한 공유 접두사의 루트(`/home` 처럼 끝 `/` 없이) 또는 None."""
    for pre in prefixes:
        root = pre.rstrip("/")
        if not root:                                     # "/" 전체를 공유로 둔 사이트
            return "/" if path.startswith("/") else None
        if path == root or path.startswith(root + "/"):
            return root
    return None


def _step(cur: str, root: str) -> tuple[str, str]:
    """cur 를 root 아래에서 앞 성분부터 lstat 한다 → (종류, 값).

    종류: `hop`(첫 링크를 한 번 따라간 새 경로, 또는 `..` 로 접두사 위로 나간 경로) ·
    `ok`/`not_executable`(끝까지 링크 없이 풀린 실경로) · `missing`/`unreadable`(막힌 성분).
    `..` 는 이미 확인한 실디렉토리 기준으로 푼다(물리 해석 — 앞 성분에 링크가 있었다면 먼저 따라갔다).
    """
    rest = cur[len(root):] if root != "/" else cur
    parts = [c for c in rest.split("/") if c not in ("", ".")]
    resolved = root
    st = None
    for i, comp in enumerate(parts):
        if comp == "..":
            if resolved == root:
                # 공유 접두사 위로 올라간다 — 여기서부터는 노드마다 다를 수 있다.
                up = os.path.dirname(root.rstrip("/")) if root != "/" else ""
                return "hop", up.rstrip("/") + "/" + "/".join(parts[i + 1:])
            resolved = os.path.dirname(resolved)
            st = None
            continue
        cand = resolved.rstrip("/") + "/" + comp
        try:
            st = os.lstat(cand)
        except (FileNotFoundError, NotADirectoryError):
            return "missing", cand
        except OSError:                                  # PermissionError(남의 0700 홈)·ESTALE 등
            return "unreadable", cand
        if stat.S_ISLNK(st.st_mode):
            try:
                target = os.readlink(cand)
            except OSError:
                return "unreadable", cand
            base = target if target.startswith("/") else resolved.rstrip("/") + "/" + target
            tail = parts[i + 1:]
            return "hop", "/".join([base.rstrip("/")] + tail) if tail else base
        if i < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
            return "missing", cand                       # 중간 성분이 디렉토리가 아니다(ENOTDIR)
        resolved = cand
    try:
        if st is None:
            st = os.stat(resolved)
    except OSError:
        return "unreadable", resolved
    if stat.S_ISREG(st.st_mode) and os.access(resolved, os.X_OK):
        return "ok", resolved
    return "not_executable", resolved


def resolve_on_control(path: str, shared_prefixes=None) -> dict:
    """공유 접두사 안에서 링크를 한 단계씩 따라간다 → {path, status, hops, …}.

    status:
    - `node_local` — 공유 접두사 밖으로 나갔다. `node_path` 를 노드에 물어야 한다.
    - `shared_ok` — 공유 경로에서 실행 파일로 끝났다(`real`).
    - `missing` — 공유 경로에서 끝났는데 없다(`where` = 없는 성분). **모든 노드에서** 없다.
    - `not_executable` — 있지만 일반 실행 파일이 아니다(`real`).
    - `unreadable` — 권한 등으로 control 에서 못 본다(`where`). 모름으로 다룬다.
    - `loop` — 링크가 40단계를 넘는다.
    hops = 지나간 경로 목록(처음이 입력 그대로).
    """
    prefixes = tuple(shared_prefixes) if shared_prefixes is not None else prefixes_from_env()
    hops = [path]
    cur = path
    links = 0
    while True:
        root = _shared_root(cur, prefixes)
        if root is None:
            return {"path": path, "status": "node_local", "node_path": cur, "hops": hops}
        kind, val = _step(cur, root)
        if kind == "hop":
            links += 1
            if links > MAX_HOPS:
                return {"path": path, "status": "loop", "hops": hops}
            cur = val
            hops.append(cur)
            continue
        if kind == "ok":
            return {"path": path, "status": "shared_ok", "real": val, "hops": hops}
        if kind == "not_executable":
            return {"path": path, "status": "not_executable", "real": val, "hops": hops}
        return {"path": path, "status": kind, "where": val, "hops": hops}


# ── 노드 probe ────────────────────────────────────────────────────────────────

_CACHE: dict[tuple[str, str], tuple[float, dict]] = {}   # (url, 경로) → (만료, check)
_INTERPS: dict[str, tuple[float, list]] = {}              # url → (만료, interpreters)
_DOWN: dict[str, tuple[float, str]] = {}                  # url → (만료, 사유)
_PARTITIONS: dict[tuple, tuple[float, list]] = {}         # (파티션…) → (만료, 노드)
_LOCK = threading.Lock()


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _INTERPS.clear()
        _DOWN.clear()
        _PARTITIONS.clear()


def partition_nodes(partition, *, runner=None, now: float | None = None) -> tuple[list[str], str | None]:
    """이스케이프 경로에서 잡이 뜰 수 있는 노드 = 그 파티션(들)의 노드 → (노드 목록, 비었을 때 사유).

    `partition` 은 sbatch 처럼 콤마로 여럿일 수 있다 — 합집합, 중복 없이. `sinfo -h -N -p <…> -o %N`
    한 번(짧은 타임아웃)이고 **성공한 결과만** 60초 캐시한다. `runner` 는 `slurmcmd.run` 과 같은 모양
    (서버가 자기 `run` 을 넘긴다 — 서버 테스트의 가짜가 그대로 먹게). 예외를 올리지 않는다.
    사유: `sinfo_failed`(바이너리 없음·타임아웃·rc≠0) · `no_partition_nodes`(성공했는데 노드가 없다 —
    없는 파티션 이름 등) · `no_partition`(빈 값).
    """
    parts: list[str] = []
    for p in str(partition or "").split(","):
        p = p.strip()
        if p and p not in parts:
            parts.append(p)
    if not parts:
        return [], "no_partition"
    key = tuple(sorted(parts))
    now = time.monotonic() if now is None else float(now)
    with _LOCK:
        hit = _PARTITIONS.get(key)
    if hit and hit[0] > now:
        return list(hit[1]), (None if hit[1] else "no_partition_nodes")
    try:
        r = (runner or run)("sinfo", ["-h", "-N", "-p", ",".join(parts), "-o", "%N"],
                            timeout=PARTITION_TIMEOUT_S)
    except Exception:  # noqa: BLE001 — SlurmUnavailable(없음·타임아웃) 포함
        return [], "sinfo_failed"
    if not getattr(r, "ok", False):
        return [], "sinfo_failed"
    nodes: list[str] = []
    for ln in (r.stdout or "").splitlines():            # -N 이라 한 줄에 노드 하나(파티션마다 반복)
        n = ln.strip()
        if n and n not in nodes:
            nodes.append(n)
    with _LOCK:
        _PARTITIONS[key] = (now + PARTITION_TTL_S, nodes)
    return list(nodes), (None if nodes else "no_partition_nodes")


def _fetch(url: str, paths, token: str | None, timeout: float) -> tuple[dict | None, str | None]:
    """probe 한 번 → (응답, None) 또는 (None, 사유). 예외를 올리지 않는다."""
    q = urllib.parse.urlencode([("path", p) for p in paths])
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(f"{url}/interpreters?{q}", headers=headers), timeout=timeout) as resp:
            data = json.loads(resp.read(MAX_BODY).decode("utf-8"))
    except urllib.error.HTTPError as e:
        return None, f"http_{e.code}"
    except TimeoutError:
        return None, "timeout"
    except urllib.error.URLError as e:
        return None, "timeout" if isinstance(e.reason, TimeoutError) else "unreachable"
    except OSError:
        return None, "unreachable"
    except ValueError:
        return None, "bad_response"
    except Exception:  # noqa: BLE001
        return None, "error"
    if not isinstance(data, dict) or data.get("ok") is not True:
        return None, "probe_error"
    return data, None


def _probe_node(url: str, paths, now: float, token, timeout) -> tuple[dict, list, str | None]:
    """한 노드에 경로들을 묻는다(캐시 우선) → ({경로: check}, interpreters, 실패 사유 또는 None)."""
    with _LOCK:
        down = _DOWN.get(url)
        if down and down[0] > now:
            return {}, [], down[1]
        got = {}
        for p in paths:
            hit = _CACHE.get((url, p))
            if hit and hit[0] > now:
                got[p] = hit[1]
        cached = _INTERPS.get(url)
        interps = cached[1] if cached and cached[0] > now else []
    need = [p for p in paths if p not in got][:MAX_PATHS_PER_REQUEST]
    if not need:
        return got, interps, None
    data, why = _fetch(url, need, token, timeout)
    if data is None:
        with _LOCK:
            _DOWN[url] = (now + DOWN_TTL_S, why or "error")
        return got, interps, why
    host_view = data.get("host_view") is True
    by_path = {c["path"]: c for c in (data.get("checks") or [])
               if isinstance(c, dict) and isinstance(c.get("path"), str)}
    interps = [i for i in (data.get("interpreters") or []) if isinstance(i, dict)] if host_view else []
    with _LOCK:
        for p in need:
            c = dict(by_path.get(p) or {"path": p, "exists": None, "reason": "no_check"})
            if not host_view:
                # 🔴 호스트를 못 보는 probe 의 not_found 는 「없다」가 아니다 — 전부 모름으로 바꾼다.
                c = {"path": p, "exists": None, "executable": None, "real": None,
                     "reason": "no_host_view"}
            got[p] = c
            _CACHE[(url, p)] = (now + CACHE_TTL_S, c)
        _INTERPS[url] = (now + CACHE_TTL_S, interps)
    return got, interps, None


def _probe_all(urls: dict[str, str], paths, now: float) -> dict[str, tuple]:
    """노드들을 병렬로 묻는다. 전체 대기는 타임아웃 + 1초로 묶는다(DNS 가 멈춰도 제출이 안 멈춘다).
    시간 안에 못 끝낸 노드는 결과에서 빠진다(호출측이 timeout 으로 본다)."""
    token = os.environ.get(TOKEN_ENV, "").strip() or None
    timeout = probe_timeout()
    out: dict[str, tuple] = {}
    ex = ThreadPoolExecutor(max_workers=max(1, min(len(urls), MAX_NODES)))
    try:
        futs = {ex.submit(_probe_node, url, paths, now, token, timeout): node
                for node, url in urls.items()}
        done, _ = wait(futs, timeout=timeout + 1.0)
        for f in done:
            try:
                out[futs[f]] = f.result()
            except Exception:  # noqa: BLE001
                out[futs[f]] = ({}, [], "error")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


def _verdict(check: dict) -> tuple[str, str | None]:
    """probe check 하나 → (ok|missing|not_executable|loop|unknown, 모름 사유)."""
    reason = check.get("reason")
    exists = check.get("exists")
    if reason == "not_found" and exists is False:
        return "missing", None
    if reason == "not_executable" and exists is True:
        return "not_executable", None
    if reason == "loop":
        return "loop", None
    if reason == "ok" and exists is True and check.get("executable") is True:
        return "ok", None
    return "unknown", str(reason or "no_check")


def _version_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def interpreter_names(interps) -> list[str]:
    """probe `interpreters` → 실행 가능한 것의 이름(실경로 기준, 중복 없이, 버전 순)."""
    names = {os.path.basename(str(i.get("real") or i.get("path") or ""))
             for i in (interps or []) if isinstance(i, dict) and i.get("executable") is True}
    return sorted((n for n in names if n), key=_version_key)


# ── 한 스크립트 확인 ──────────────────────────────────────────────────────────

#: 경고 끝말. 「첫 줄」이 아니라 「그 줄」이다 — 인터프리터를 부르는 곳이 스크립트 중간일 수 있다.
_DIES = ("그 줄에서 잡이 바로 죽습니다(set -e 가 없으면 뒤 명령이 이어져 Slurm 에는 곧바로 "
         "COMPLETED 로 남을 수 있습니다)")


def _chain(res: dict) -> str:
    hops = res.get("hops") or [res.get("path")]
    return " → ".join(str(h) for h in hops)


def check_script(script: str, home: str, target_nodes, *, skip_reason: str | None = None,
                 now: float | None = None) -> dict:
    """스크립트의 인터프리터를 control·대상 노드에서 확인한다 → {"warnings": [...], "summary": {...}}.

    summary(이벤트용): `candidates`·`nodes`(물어본 노드)·`node_local`(노드에 물어야 했던 경로)·
    `shared_missing`·`shared_not_executable`·`missing`({노드: [경로]})·`not_executable`({노드: [경로]})·
    `unknown`({노드|"control": 사유})·`skipped`(노드 확인을 건너뛴 사유). 꺼져 있으면 summary 는 None.
    **예외를 올리지 않는다** — 실패하면 경고 없이 `skipped="error"`.

    `target_nodes` 는 노드 목록이거나 `() -> (노드 목록, 비었을 때 사유)` 함수다. 함수면 **노드에 물을
    경로가 있을 때만** 부른다(이스케이프 경로의 sinfo 를 인터프리터가 없는 제출에서는 아예 안 쓰려고).
    """
    if not enabled():
        return {"warnings": [], "summary": None}
    lazy = callable(target_nodes)
    nodes = [] if lazy else [n for n in (target_nodes or []) if n][:MAX_NODES]
    summary: dict = {"candidates": [], "nodes": nodes, "node_local": [], "shared_missing": [],
                     "shared_not_executable": [], "missing": {}, "not_executable": {},
                     "unknown": {}, "skipped": None}
    warnings: list[str] = []
    try:
        now = time.monotonic() if now is None else float(now)
        cands = extract_candidates(script, home)
        summary["candidates"] = cands
        prefixes = prefixes_from_env()
        by_node_path: dict[str, list[dict]] = {}
        for c in cands:
            res = resolve_on_control(c, prefixes)
            st = res["status"]
            if st == "missing":
                summary["shared_missing"].append(c)
                warnings.append(f"인터프리터 {_chain(res)}: {res.get('where')} 가 없습니다. 공유 경로"
                                f"(모든 노드에서 같은 곳)라 어느 노드에 배치돼도 {_DIES}.")
            elif st in ("not_executable", "loop"):
                summary["shared_not_executable"].append(c)
                what = "링크가 순환합니다" if st == "loop" else f"실행할 수 있는 파일이 아닙니다({res.get('real')})"
                warnings.append(f"인터프리터 {_chain(res)}: {what} — 어느 노드에서도 {_DIES}.")
            elif st == "unreadable":
                summary["unknown"]["control"] = "unreadable"
            elif st == "node_local":
                by_node_path.setdefault(res["node_path"], []).append(res)
        summary["node_local"] = list(by_node_path)
        if not by_node_path:
            return {"warnings": warnings, "summary": summary}
        if lazy:
            got, why = target_nodes()
            nodes = [n for n in (got or []) if n][:MAX_NODES]
            summary["nodes"] = nodes
            skip_reason = why or skip_reason
        if not nodes:
            summary["skipped"] = skip_reason or "no_target_nodes"
            return {"warnings": warnings, "summary": summary}
        paths = list(by_node_path)[:MAX_PATHS_PER_REQUEST]
        results = _probe_all(probe_map(nodes), paths, now)
        shared_desc = "·".join(p.rstrip("/") or "/" for p in prefixes)
        for node in nodes:
            checks, interps, why = results.get(node) or ({}, [], "timeout")
            reasons = set()
            if why:
                reasons.add(why)
            names = interpreter_names(interps)
            for np in paths:
                check = checks.get(np)
                if check is None:
                    reasons.add(why or "no_check")
                    continue
                verdict, unk = _verdict(check)
                if verdict == "unknown":
                    reasons.add(unk)
                    continue
                if verdict == "ok":
                    continue
                for res in by_node_path[np]:
                    if verdict == "missing":
                        summary["missing"].setdefault(node, []).append(res["path"])
                        have = f" — {node} 에는 {', '.join(names)} 만 있습니다" if names else ""
                        warnings.append(
                            f"인터프리터 {_chain(res)}: {node} 에 없습니다{have}. 이 노드에 배치되면 "
                            f"{_DIES}. 모든 노드에 있는 인터프리터(또는 {shared_desc} 아래 "
                            "인터프리터)로 venv 를 다시 만들거나 다른 GPU 를 지정하세요.")
                    else:
                        summary["not_executable"].setdefault(node, []).append(res["path"])
                        what = "링크가 순환합니다" if verdict == "loop" else "실행할 수 없습니다"
                        warnings.append(f"인터프리터 {_chain(res)}: {node} 에서 {what} — 이 노드에 "
                                        f"배치되면 {_DIES}.")
            if reasons:
                summary["unknown"][node] = ",".join(sorted(reasons))
    except Exception:  # noqa: BLE001 — 확인이 제출을 막으면 안 된다
        _log.warning("인터프리터 확인 실패(경고 없이 계속)", exc_info=True)
        summary["skipped"] = "error"
    return {"warnings": warnings, "summary": summary}


def _names(value) -> list[str]:
    """노드 이름만(정렬). 경로처럼 보이는 것(`/` 포함)은 어떤 경우에도 내보내지 않는다."""
    return sorted(n for n in (value or ()) if isinstance(n, str) and "/" not in n)


def share_summary(summary) -> dict | None:
    """공유 사본에 싣는 `interp_summary` — 경로 없이 개수·노드 이름·건너뛴 사유(열거값)만(순수).

    원본 요약(`check_script` 의 summary)에는 사용자가 친 venv 경로와 따라간 링크 경로가 들어 있어
    남의 계정이 읽는 공유본에 못 싣는다. 사이트가 「몇 건이, 어느 노드에서 걸렸나」는 셀 수 있게 이것만
    싣는다. 확인이 꺼져 있으면(summary None) None.
    """
    if not isinstance(summary, dict):
        return None
    skipped = summary.get("skipped")
    return {
        "n_candidates": len(summary.get("candidates") or ()),
        "n_node_local": len(summary.get("node_local") or ()),
        "n_shared_missing": len(summary.get("shared_missing") or ()),
        "n_shared_not_executable": len(summary.get("shared_not_executable") or ()),
        "missing_nodes": _names(summary.get("missing")),
        "not_executable_nodes": _names(summary.get("not_executable")),
        "unknown_nodes": _names(summary.get("unknown")),
        "skipped": skipped if isinstance(skipped, str) and "/" not in skipped else None,
    }
