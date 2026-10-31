# slurm-mcp

> **📌 이 작업본 = v2 Phase 1 (스마트 GPU 배정/failover).** "원하는 GPU 지정 → 사용
> 중이면 자동 failover → 호출자 신원(euid)으로 Slurm 제출"까지 구현했다(로컬 검증 통과,
> **클러스터 실검증 전**). 원래의 v1("Slurm 경유 제출"만; 큐 대기 중심)은 태그
> `slurm-mcp-v1`로 보존한다. v1 대비 델타: `get_nodes` → `gpu_availability`(SSH 직접점유
> 교차확인), `submit_job`이 partition/gpus 직접지정 대신 gpu+failover 두뇌로 배정.

연구실 GPU 클러스터용 **per-user stdio Slurm MCP 서버**. Claude(CLI)가 GPU 노드에
SSH로 직접 들어가 점유하는 대신, **Slurm 경유(sbatch/squeue/scancel)로 잡을 제출·조회·취소**
하게 한다. 프로세스가 **호출 사용자의 Unix 신원 그대로** 실행되므로 잡이 그 사용자
소유로 기록된다(특권 0 — root/sudo/JWT 불필요).

> 라이브 Slack bot(gpu-monitor)과 **독립**된 별도 도구다. 테스트 후 붙인다.
> 설계 근거·전체 맥락은 `CLAUDE.md` 참조.

## 도구

| 도구 | 종류 | 설명 |
|---|---|---|
| `get_queue(user?, partition?, mine?)` | 읽기 | 대기·실행 중 잡 큐 |
| `gpu_availability(scope?)` | 읽기 | GPU 타입별/노드별 실제 free 현황(Slurm GresUsed × :7777 agent 교차확인). `scope="all"`(기본, 전체)·`"asan"`(l40 제외 아산 로컬만) |
| `get_job_status(job_id)` | 읽기 | 상태(실행중=squeue, 완료=sacct/scontrol 폴백) |
| `get_job_log(job_id, stream?, tail_lines?)` | 읽기 | 본인 잡 stdout/stderr 마지막 N줄(실패 진단) |
| `submit_job(command\|script\|script_path, gpu, gpus, …, dependency?, array?, script_args?, allow_failover?, failover_scope?, queue_if_full?, partition?, dry_run?)` | 파괴적 | Slurm 제출(배치 두뇌). `dry_run=True`로 먼저 스크립트+배치 결정 검토 |
| `cancel_job(job_id)` | 파괴적 | 본인 소유 잡 취소 |

`submit_job` 인터페이스: `gpu`(a6000/pro6000/l40/any) + `gpus` + `allow_failover`(기본 True)
+ `failover_scope`(기본 `asan`) + `queue_if_full`(기본 False). `partition=`을 명시하면
배치 두뇌를 **우회**하는 고급(v1) 경로다(이때만 `gpus=0` CPU-only 허용).

`gpu=` 표기는 정책 기준으로 정규화한다(0.4.2). 대소문자·띄어쓰기·`-`·`_`·`NVIDIA`/`RTX` 접두사를 무시하고,
GRES 이름·파티션 이름도 그 타입으로 받는다 — `A6000`·`RTX PRO 6000`·`rtxpro6000` 이 각각 a6000·pro6000 이다.
`local`(=`any_partition`)·`all` 은 `any` 와 같고 **후보를 넓히지 않는다**(L40 까지는 `failover_scope="all"`).
두 타입에 걸리는 표기는 추측하지 않고 거부한다. 판정 로그의 `requested_gpu` 는 정규화된 이름, 원래 표기는
`gpu_alias` 다(2026-09-28 실측: 랩원이 두뇌를 거치지 않는 `partition="local"` 을 1,265번 썼고
`gpu="rtxpro6000"` 이 13번 들어왔다).

원시 `sbatch` 없이 쓸 수 있는 확장 파라미터(두뇌·`partition=` 두 경로 모두 지원):

- `dependency` → `#SBATCH --dependency=<값>`. `after`/`afterok`/`afternotok`/`afterany`/`aftercorr`/
  `afterburstbuffer` 는 `:<jobid>`(배열 인덱스 `_N`, `after` 지연 `+분` 허용)가 하나 이상, `singleton` 은
  id 없이. 항은 전부 `,`(모두 충족) 또는 전부 `?`(하나라도)로 잇는다 — 섞으면 거부.
- `array` → `#SBATCH --array=<값>`(`0-9`, `1,3,5`, `0-99:2`, `0-31%4`). 태스크 수 상한 1000개
  (`submit.MAX_ARRAY_TASKS`). 유휴 반납 감시자는 배열에서도 **자기 태스크만** 취소한다
  (`scancel <배열잡>_<태스크>`).
- `script_path` → 서버가 호출자 권한으로 파일을 읽어 `script=` 와 똑같이 다룬다(256 KiB·UTF-8 일반
  파일만, `command`·`script` 와 함께 쓸 수 없음). `--chdir` 는 지금처럼 홈이 주입되므로 파일 기준
  상대경로가 필요하면 스크립트에 `#SBATCH --chdir=` 를 적는다(경고로 알려 준다).
- `script_args` → 스크립트 위치 인자(`$1`, `$@`). stdin 으로 제출하므로 헤더(마지막 유효 `#SBATCH`)
  바로 뒤에 `set -- <인자…>` 한 줄로 들어간다. `script`/`script_path` 전용, 최대 64개·각 4096자,
  NUL·줄바꿈 금지. 이 줄도 위험 패턴 검사를 그대로 거친다.

스크립트에 `--dependency`/`--array`(`-d`/`-a`)가 이미 있고 파라미터 값이 다르면 거부, 같으면 한 번만
적용한다. 판정 로그 `placement`·`submitted` 이벤트에 `dependency`·`array`·`script_path`·`n_script_args`
가 남는다(공유 사본에는 나가지 않는다).

submit/cancel은 `destructiveHint` + `requiresUserInteraction`(Claude Code에서 매 호출
승인 유도). Claude Code는 이 선언을 사용자 allow-list보다 앞세우므로 allow-list로는 창이 안 없어진다.
끄려면 MCP 서버 설정의 `env`에 `SLURM_MCP_CONFIRM=0`을 넣고 세션을 다시 띄운다(0.4.7, 두 선언을 뺀다).
dry_run·TOCTOU 재승인·파괴 패턴 거부·제한기·판정 로그는 그대로다. submit은 `--time` 미지정 시 기본값을 주입하고, 공유/시스템 경로 `rm -rf`
등 파괴적 패턴은 거부한다(footgun 방지 — 보안 경계는 아님).

## 배치 두뇌 동작

**target-first-with-failover.** `gpu`로 원하는 GPU를 지정하면, 그 타입에 여유가 있으면
그대로(`target`), 사용 중이면 정해진 순서(**A6000 → PRO6000 → L40**)로 `failover`한다.
단 **L40(node-remote, 서울 WAN)** 은 /data 미마운트 + 실측 ≈11MB/s라 기본
`failover_scope="asan"`에서 자동 failover 후보에서 빠진다 — `scope="all"`을 명시하거나
`gpu="l40"`로 직접 지정할 때만 대상이 된다. L40에 배치될 잡이 `/data`를 참조하면 거부한다.

**지정한 타입의 노드가 전부 drain·down이면 failover하지 않는다(0.4.6).** failover는 「사용 중」일
때의 대안이라, 관리상 빠진 노드를 지정하면 다른 GPU로 옮기지도 큐에 걸지도 않고 `error`와
`placement.decision="target_down"`으로 돌려준다. 다른 GPU를 써도 되면 `gpu="any"`나 그 타입을 지정한다.

**전 후보가 사용 중이면 제출하지 않고** `{all_full: True, error, occupancy, hint}`로 현황을
돌려준다 — 큐 대기는 사용자가 `queue_if_full=True`로 명시할 때만(PENDING 제출). 요청
GPU 수가 단일 노드 물리 한계를 넘으면 `infeasible`로 거부한다(영구 PENDING 방지).

**SSH 직접점유 교차확인(fail-closed 기본).** 가용 판정은 Slurm의 `GresUsed`뿐 아니라 각
GPU 노드의 nvidia-smi agent(`:7777`)를 함께 본다 — 누군가 Slurm을 우회해 SSH로 GPU를
점유하면(cgroup 밖이라 Slurm은 모름) agent가 잡아내 그 노드를 배정에서 제외한다.
agent가 응답하지 않거나 nvml이 실패하면 **안전을 택해 free=0**(fail-closed)으로 본다.
`SLURM_MCP_ALLOW_SLURM_ONLY=1`로 Slurm 정보만으로 완화 가능(단 SSH 점유 미확인 위험).

## 판정 로그 (`~/.slurm-mcp/decisions.jsonl`)

가용성 판정은 원래 호출자 응답으로만 나가고 사라졌다. 이제 **판정 1건당 JSONL 한 줄**을
`~/.slurm-mcp/decisions.jsonl`에 덧붙인다(`gpu_availability` 조회와 `submit_job` 배치가
모두 이 경로를 지난다). 목적은 정량지표 ③의 부수 지표 — **"우회 점유(SSH squatter) 때문에
배치가 차단/강등된 횟수"** 를 사후에 셀 수 있게 하려는 것이다(설계
`../docs/design/quant-metrics.md` §4-③(c)). 연속 감시가 아니라 **게이트 발동 기록**이라
탐지 건수의 정본은 아니고, 봇 트랙과의 교차검증 재료다.

```json
{"ts": "2026-07-31T05:45:49.478352+00:00", "event": "availability", "nodes": [{"node": "node-a", "gpu_type": "a6000", "total": 1, "slurm_free": 1, "free": 0, "state": "idle", "confidence": "both", "ssh_occupied": true}], "warnings": ["node-a: SSH squatter 의심(agent busy=1 > slurm used=0) — 노드 전체를 배치 후보에서 제외, free=0."], "squatter_detected": true}
```

기록은 **fail-silent**다 — 디스크·퍼미션·NFS 문제로 못 써도 가용성 판정과 반환값은
그대로다. 파일은 개인 홈(NFS 공유) 아래 디렉토리 700 / 파일 600으로 만들어지므로
**borg 백업에 자동 편승**한다(별도 수집 경로 불필요). 끄려면 `SLURM_MCP_DECISIONS=0`.

**TOCTOU 재승인.** `dry_run=True`로 확인한 배치 결정을 세션 프로세스에 캐시한다.
이후 `dry_run=False` 실제 제출 시 (다른 사용자 활동 등으로) 배치 결정이 달라졌으면
제출을 막고 `{placement_changed: True, approved, current}`로 재승인을 유도한다.

## 유휴 반납 (idle reclaim)

**GPU 를 잡아둔 채 아무것도 돌리지 않는 잡**을 알아서 경고하거나 반납한다. Slurm 은
「자원을 배정했다」는 알아도 「쓰고 있나」는 모르기 때문에, 제출 시 잡 스크립트에 감시자
(`slurm_mcp/idle_watch.py`)를 한 줄 주입해 **잡 안에서** 보게 한다.

**유휴의 정의 — 세 조건이 동시에 `minutes` 분 연속일 때만.**

1. 그 잡의 프로세스가 올라간 GPU 의 `utilization.gpu` 가 전 표본에서 `util_thr`(기본 5%) 이하.
   잡의 GPU 프로세스가 **아예 없으면** 이 조건은 참이다(카드를 잡아만 둔 경우).
2. 잡 cgroup 의 `cpu.stat usage_usec` 델타가 `cpu_thr_s`(기본 2초/표본) 이하.
   **감시자 자신의 CPU 소비는 빼고 센다**(안 빼면 감시자가 자기 발소리를 활동으로 읽는다).
3. 표본 `ceil(minutes*60/check_every_s)` 개가 연속. 한 번이라도 활동이면 카운터는 0.

값을 못 읽은 표본(nvidia-smi 실패 등)은 **유휴로 세지도, 연속을 지우지도 않는다** — 남의
잡을 죽이는 기능이라 불확실은 늘 「살려둔다」 쪽으로 기운다. 연속 5회 실패하면 감시를 끄고
`idle_watch_disabled` 를 남긴다. GPU 프로세스는 **잡 cgroup 소속 PID 만** 센다(같은 노드에
상주하는 남의 서빙 프로세스를 내 잡의 활동으로 읽지 않기 위해).

정책 파일(`/etc/slurm-mcp/policy.json` 또는 `~/.config/slurm-mcp/policy.json`):

```json
{
  "idle_reclaim": {
    "enabled": true,
    "action": "warn",
    "minutes": 60,
    "util_thr": 5,
    "cpu_thr_s": 2.0,
    "check_every_s": 60,
    "grace_s": 120,
    "exclude_job_name_prefixes": ["abx-"]
  }
}
```

- **기본은 꺼져 있다.** 남의 잡을 죽이는 기능이라 사이트가 명시적으로 켜야 한다. 값이
  잘못되면 조용히 기본값으로 떨어지지 않는다 — **`idle_reclaim` 만 비활성**으로 두고
  사유를 모든 제출 응답의 `warnings` 에 실어 보낸다(GPU 타입·파티션 등 정책의 나머지는
  정상 로드된다. 예전엔 파일을 통째로 건너뛰어 오타 하나로 모든 `gpu=` 이름이 거부됐다).
- **`warn` → `cancel` 순서로 올린다.** `warn` 은 잡 stdout 에 경고 한 줄(재경고 없음)과
  `idle_warn` 이벤트만 남기고 감시는 계속한다. 오탐이 없다는 걸 확인한 뒤 `cancel` 로 바꾼다.
  `cancel` 은 `idle_cancel` 이벤트를 **먼저** 남기고(죽은 뒤에는 못 남긴다), 잡 cgroup 의
  `user` 하위 PID(배치 셸 `slurm_script` 와 감시자 자신은 제외)에 `SIGTERM` → `grace_s`
  대기 → `scancel <job>`(기본 SIGKILL) 순으로 반납한다.
  `scancel --signal=TERM` 을 쓰지 않는 이유: 기본값으로는 **배치 스텝(셸과 그 자식 = 실제
  학습 프로세스)에 신호가 가지 않고**(`man scancel`), `--full` 은 감시자까지 죽여 유예 뒤
  `scancel` 을 못 부르게 만든다. 감시자는 그래서 **반납에 들어가는 순간부터** SIGTERM·
  SIGINT·SIGHUP 을 무시한다(그 전에는 무시하지 않는다 — 시작 시점에 걸면 정상적으로 끝나는
  잡까지 `KillWait` 만큼 COMPLETING 에 묶인다).
- **이 잡만 빼려면** `submit_job(..., idle_reclaim=False)`. 정책이 꺼져 있는데
  `idle_reclaim=True` 로 부르면 주입 없이 경고만 돌려준다.
- `exclude_job_name_prefixes` 에 걸리는 잡은 감시하지 않는다(기본 `abx-` = 측정 실험 잡).

**범위: MCP 로 제출한 잡만.** 손으로 친 `sbatch`·SSH 로 띄운 프로세스는 대상이 아니다 —
이건 스케줄러 강제가 아니라 이 도구가 만든 잡에 얹는 예의다. 감시자는
`~/.slurm-mcp/bin/idle_watch.py` 로 복사되며(홈이 NFS 공유라 노드에서 같은 경로로 보인다),
내용 해시가 같으면 다시 쓰지 않는다. 잡이 끝나면 slurmstepd 가 감시자를 함께 정리한다.
감시자는 **`/usr/bin/python3` 로 띄운다** — 잡은 제출자 환경을 상속하므로(`--export=ALL`)
맨 `python3` 는 conda/venv 파이썬으로 잡힐 수 있다. stdlib 만 쓰므로 시스템 파이썬이면 충분하다.

이벤트 3종(`idle_warn`·`idle_cancel`·`idle_watch_disabled`)은 판정 로그에 같은 스키마로
쌓이고, `get_job_status` 는 그 잡의 것을 `idle_events` 로 돌려준다. 아직 못 본 이벤트는
다음 도구 호출 응답에 `notices` 로 한 번 실려 온다(잡 로그를 안 열어도 반납 사실을 알게).

## 제출 한도 (세션 폭주 차단기)

한 서버 프로세스 = 한 에이전트 세션이고, 그 안에서 **60초 창의 성공 제출**이
`max_submits_per_min` 건에 닿으면 다음 제출을 거부한다.

**기본값은 12** — 추측이 아니라 판정 로그 실측이다(2026-09-23). 사용자별 「정상 사용의
60초 최대 성공 제출 수」는 7·6·5·4 였고(도구 저자 본인만 16까지 올라갔다 — 그런 사용
패턴이면 정책으로 올리라는 뜻이다), 기본값이 6이던 동안 하이퍼파라미터 스윕을 정상
속도로 내던 사용자가 60초 안에 8건을 내다 7·8번째를 잃었다. 12는 관측된 정상 최대(7)의
약 2배이면서, 폭주 사고(스크립트가 5초에 895건 시도, 889건 차단)는 여전히 12건 뒤부터
전부 막는다.

정책 파일(`/etc/slurm-mcp/policy.json` 또는 `~/.config/slurm-mcp/policy.json`):

```json
{
  "limits": {"max_submits_per_min": 12}
}
```

**우선순위**(앞의 것이 이긴다):

| 순위 | 출처 | 비고 |
|---|---|---|
| 1 | 환경변수 `SLURM_MCP_MAX_SUBMITS_PER_MIN` | **비어 있지 않으면 이긴다(`0` 포함)** |
| 2 | 정책 파일 `limits.max_submits_per_min` | 사이트 또는 개인. 개인 파일이 있으면 사이트 파일은 안 읽힌다 |
| 3 | 코드 기본값 | 12 |

`0` 은 전면 차단이다 — 평가 하네스가 「실제 제출이 원리적으로 일어나지 않게」 거는 킬
스위치라, 정책 파일이 이걸 덮어쓸 수 없어야 한다(그래서 env 가 항상 이긴다). 정책 파일은
**첫 제출 때 한 번만** 읽고, 한 번 정해진 한도는 그 세션 동안 바뀌지 않는다.
잘못된 `limits` 블록은 `idle_reclaim` 과 같은 처리를 받는다 — 한도만 기본값으로 돌아가고
정책의 나머지(GPU 타입·파티션)는 정상 로드된다.

차단되면 `submit_job` 응답에 `error_kind="rate_limited"` 와 `retry_after_s`(가장 오래된
창 안 제출이 창 밖으로 나가기까지 남은 초, 올림)가 실리고 오류 문구도 「N초 뒤 다시
시도」라고 말한다. 다른 실패는 `error_kind="sbatch_error"`(sbatch 가 거부) ·
`"slurm_unavailable"`(submit host 아님)로 구분된다.

**이 분류는 공유 판정 로그에도 남는다.** 자유 문장인 `error` 는 사용자가 친 경로가 섞일 수
있어 공유본에서 계속 빼지만, 열거값 `error_kind` 와 정수 `retry_after_s` 는 샐 것이 없다.
예전에는 공유 로그에 `submit_failed` 만 남아 「차단인가 sbatch 오류인가」를 사후에 이벤트
시각으로 추정해야 했다.

## 로컬 개발·테스트 (클러스터 불필요)

```bash
cd slurm-mcp
python3 -m venv .venv
./.venv/bin/pip install -e . pytest ruff
./.venv/bin/python -m pytest -q          # 파서·배치·가용성·데니리스트 유닛
./.venv/bin/ruff check slurm_mcp tests
```

## 공용 설치(권장)

계정마다 홈에 venv 를 두면 판이 계정 수만큼 흩어지고, 누가 언제 갱신했는지 아무도 모른다. control 에
**공용 venv 하나**(`/opt/slurm-mcp/venv`, 소유자 = 관리자 계정)를 두고 모든 계정이 같은 명령으로
등록한다. 서버는 여전히 **각자의 신원**으로 돈다(그 계정의 ssh 가 띄운다) — 함께 쓰는 것은 코드뿐이고,
판정 로그·장부는 각자 홈에 남는다.

등록(계정마다 한 번, `-t`/`-tt` 금지):
```bash
claude mcp add slurm -- ssh <계정>@control -- /opt/slurm-mcp/venv/bin/python -m slurm_mcp
```

설치·갱신(control, **관리자 계정** — root 로 돌리면 스크립트가 거부한다):
```bash
# 처음 한 번만(sudo 는 이 한 줄뿐 — 스크립트가 필요하면 이 명령을 출력하고 exit 3 으로 멈춘다)
sudo install -d -o <관리자> -g <관리자> -m 755 /opt/slurm-mcp
# 판을 올린 커밋에서 wheel 을 만들고 설치한다(이후 갱신도 같은 두 줄)
python3 -m pip wheel --no-deps -w dist .
scripts/install_shared_venv.sh --wheel dist/slurm_mcp_server-<판>-py3-none-any.whl [--constraints constraints.txt]
```

갱신은 **제자리**다 — venv 는 그대로 두고 같은 자리의 패키지 파일만 바꾼다(`pip install
--force-reinstall --no-deps`, 의존성은 `--constraints` 를 지켜 따로 설치). 새 venv 로 바꿔 끼우면 돌던
세션이 옛 디렉토리를 보며 아무것도 모르기 때문이다. 제자리로 바꾸면 이미 돌고 있던 세션의 **모든 도구
응답** `notices` 에 `stale_server`(「디스크에서 <새 판>으로 갱신됐지만 이 세션은 <옛 판>」)가 실리고,
Claude Code 세션을 재시작하면 새 판이 적용된다.

스크립트는 끝 상태를 검증하고 어긋나면 0 이 아닌 코드로 끝난다 — 설치된 `__version__`·dist-info 판·
소스 지문(`src_sha`, `*.py` 이름순 sha256 앞 16자리)이 wheel 과 같은지, 트리와 그 위 디렉토리를 다른
계정이 읽고 지나갈 수 있는지(1 = 검증 실패·설치 실패, 2 = 사용법, 3 = sudo 한 줄 필요). 기존 venv 가
`--python`(기본 `/usr/bin/python3.10`)과 다른 판으로 만들어졌으면 멈춘다 — 지우고 다시 만드는 건
사람이 한다.

## 배포 (control 노드 = 유일 submit host)

control은 slurmctld·NFS 홈 서버이고 native `squeue/sbatch`가 있는 유일한 곳이다.
**컨테이너 금지**(과거 nvidia 예약·root_squash로 실패) → 호스트 네이티브로.

```bash
# control에 배포(사용자 홈, sudo 불필요)
python3 -m venv ~/.local/slurm-mcp-venv
~/.local/slurm-mcp-venv/bin/pip install -e /path/to/slurm-mcp   # 코딩 전 pip show fastmcp로 버전 확인
# 실행 확인(stdio 서버가 뜨는지)
~/.local/slurm-mcp-venv/bin/python -m slurm_mcp   # Ctrl-C로 종료
```

## Claude CLI 등록

교수 Claude를 **control에서** 돌리는 경우(로컬 stdio, 신원 자동·가장 깨끗):
```bash
claude mcp add slurm -- ~/.local/slurm-mcp-venv/bin/python -m slurm_mcp
```

교수 Claude를 **노트북에서** 돌리는 경우(clean-pipe ssh, `-t`/`-tt` 절대 금지):
```bash
claude mcp add slurm -- ssh 본인계정@control-호스트명 -- \
  ~/.local/slurm-mcp-venv/bin/python -m slurm_mcp
```
> IP 대신 **호스트명** 사용(control IP 유동). `-t`/`-tt`는 PTY가 stdio JSON-RPC를 오염시켜 금지.

## 검증 (최종 사용자 경로)

배포 후 실제 클러스터에서:
1. `gpu_availability`가 실제 free 현황을 반환(라이브 running 잡·agent 응답으로 필드·교차확인 확인).
2. `submit_job(gpu="a6000", dry_run=True, …)` → 스크립트·배치 결정 검토 → `dry_run=False` 제출 → `squeue`에 **본인 계정**으로 뜨는지.
3. A6000을 일부러 점유해 두고 다시 제출 → `failover`(PRO6000)로 배정되는지 / 전부 점유 시 `all_full`로 제출 안 하는지.
4. `get_job_status` / `get_job_log`로 상태·로그 확인.
5. `cancel_job`이 본인 잡만 취소하는지(타인 잡 거부 1회).
6. **엔지니어링 DoD**: "A6000 지정 → (점유)failover → 실행 → 상태 → 로그 → 취소" 1사이클(전 과정 터미널 무개입). 라이브 running 잡으로 `parse_squeue(%b)`+`parse_sinfo_gres(GresUsed)` 재검증.

## 환경 변수

| 변수 | 기본 | 용도 |
|---|---|---|
| `SLURM_MCP_DEFAULT_TIME` | `02:00:00` | `--time` 미지정 시 주입값 |
| `SLURM_MCP_MAX_SUBMITS_PER_MIN` | `12`(정책 파일 `limits.max_submits_per_min` 로도 설정) | 단일 세션 폭주 차단기. 값이 있으면 정책 파일을 이긴다(`0`=전면 차단) |
| `SLURM_MCP_BIN_DIR` | (auto) | slurm 바이너리 경로(비표준 설치) |
| `SLURM_MCP_CMD_TIMEOUT` | `30` | slurm 명령 타임아웃(초) |
| `SLURM_MCP_GPU_AGENTS` | (미설정) | `node=URL` 콤마 목록(예 `node-a=http://node-a:7777,…`). 미설정 노드는 `http://<node>:7777` 유도. 라이브 봇 `.env`/`GPU_AGENTS`는 참조 안 함 |
| `SLURM_MCP_AGENT_IDLE_VRAM_PCT` | `5` | agent GPU를 idle로 볼 VRAM 사용률 임계(%). 이상이면 busy 취급 |
| `SLURM_MCP_AGENT_TIMEOUT` | `1.5` | agent `:7777` HTTP 타임아웃(초) |
| `SLURM_MCP_ALLOW_SLURM_ONLY` | (미설정=fail-closed) | `1`이면 agent 무응답/nvml 실패 노드를 Slurm 정보만으로 판정(SSH 점유 교차확인 포기) |
| `SLURM_MCP_CONFIRM` | (미설정=켜짐) | `0`이면 submit/cancel의 `requiresUserInteraction`·`destructiveHint` 선언을 뺀다(매 호출 승인창 끔). 기동 때 읽는다 |
| `SLURM_MCP_DECISIONS` | (미설정=켜짐) | `0`이면 판정 로그(`decisions.jsonl`) 기록 끔 |
| `SLURM_MCP_DECISIONS_DIR` | `~/.slurm-mcp` | 판정 로그 디렉토리 재정의(주로 테스트용) |
| `SLURM_MCP_INFLIGHT` | (미설정=켜짐) | `0`이면 자기 제출 기억(in-flight 장부) 끔 — 연달아 낸 잡이 아직 가용 현황에 안 보여도 보정하지 않는다 |
| `SLURM_MCP_INFLIGHT_PATH` | `~/.cache/slurm-mcp/inflight.jsonl` | 장부 경로. 같은 계정의 여러 세션이 flock 으로 함께 쓴다 |
| `SLURM_MCP_INFLIGHT_TTL_S` | `180` | 장부 항목 수명(초). 이보다 오래된 제출은 보정에 쓰지 않는다 |
| `SLURM_MCP_STALE_CHECK_S` | `60` | 디스크의 패키지가 이 세션의 기동 판과 달라졌는지 다시 보는 간격(초). 달라졌으면 재시작 전까지 모든 응답 `notices` 에 `stale_server` |
| `SLURM_MCP_INTERP_CHECK` | (미설정=켜짐) | `0`이면 인터프리터 부재 확인 끔(probe HTTP 도 안 나간다). 켜져 있으면 스크립트의 venv·python 경로를 control(공유 경로)과 노드 probe 로 확인해 **경고만** 싣는다(제출은 막지 않는다) |
| `SLURM_MCP_PROBE_AGENTS` | (미설정) | 인터프리터 probe `node=URL` 콤마 목록. 미설정 노드는 `http://<node>:7779` 유도 |
| `SLURM_MCP_PROBE_TOKEN` | (미설정) | 있으면 probe 요청에 `Authorization: Bearer <값>` |
| `SLURM_MCP_PROBE_TIMEOUT` | `1.5` | probe HTTP 타임아웃(초). 노드는 병렬로 묻고, 무응답 probe 는 60초간 다시 묻지 않는다(결과 캐시 300초) |
| `SLURM_MCP_SHARED_PREFIXES` | `/home/,/data/` | 모든 노드에서 같은 경로로 보이는 접두사. 이 안의 링크는 control 이 직접 따라가고, 밖으로 나가는 경로만 노드 probe 에 묻는다 |
