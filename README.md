# slurm-mcp

> **📌 v1 (동결 스냅샷).** 이 패키지는 "Claude가 Slurm 경유로 잡을 제출"하는 방향의 **v1**이다
> (코드 완성·로컬 검증 통과, 클러스터 미검증). 원 동기는 "큐 대기"(A6000 동시사용 시절).
> 이후 교수 피드백으로 **목적이 바뀐 v2**(큐 대기 폐기 → 스마트 GPU 배정/failover + Slack 가시성)를
> 별도로 설계·비교 중이며, v1은 이 태그(`slurm-mcp-v1`)로 보존한다. 최종 방향은 v1/v2 비교 후 확정.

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
| `get_nodes(partition?)` | 읽기 | 파티션/노드 가용·GPU(gres) |
| `get_job_status(job_id)` | 읽기 | 상태(실행중=squeue, 완료=sacct/scontrol 폴백) |
| `get_job_log(job_id, stream?, tail_lines?)` | 읽기 | 본인 잡 stdout/stderr 마지막 N줄(실패 진단) |
| `submit_job(command\|script, partition, gpus, time, …, dry_run?)` | 파괴적 | Slurm 제출. `dry_run=True`로 먼저 스크립트 검토 |
| `cancel_job(job_id)` | 파괴적 | 본인 소유 잡 취소 |

submit/cancel은 `destructiveHint` + `requiresUserInteraction`(Claude Code에서 매 호출
승인 유도). submit은 `--time` 미지정 시 기본값을 주입하고, 공유/시스템 경로 `rm -rf`
등 파괴적 패턴은 거부한다(footgun 방지 — 보안 경계는 아님).

## 로컬 개발·테스트 (클러스터 불필요)

```bash
cd slurm-mcp
python3 -m venv .venv
./.venv/bin/pip install -e . pytest
./.venv/bin/python -m pytest -q          # 파서·데니리스트 19개 테스트
```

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
1. `get_queue`가 실제 큐를 반환(라이브 running 잡으로 필드 확인).
2. `submit_job(dry_run=True, …)` → 스크립트 검토 → `dry_run=False` 제출 → `squeue`에 **본인 계정**으로 뜨는지.
3. `get_job_status` / `get_job_log`로 상태·로그 확인.
4. `cancel_job`이 본인 잡만 취소하는지.
5. **엔지니어링 DoD**: 일부러 실패하는 잡 → `get_job_log`로 원인 확인 → 수정 → 재제출 → 성공(전 과정 터미널 무개입).

## 환경 변수

| 변수 | 기본 | 용도 |
|---|---|---|
| `SLURM_MCP_DEFAULT_TIME` | `02:00:00` | `--time` 미지정 시 주입값 |
| `SLURM_MCP_MAX_SUBMITS_PER_MIN` | `6` | 단일 세션 폭주 차단기 |
| `SLURM_MCP_BIN_DIR` | (auto) | slurm 바이너리 경로(비표준 설치) |
| `SLURM_MCP_CMD_TIMEOUT` | `30` | slurm 명령 타임아웃(초) |
