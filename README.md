# slurm-mcp-server

**Let an AI agent submit jobs to your Slurm cluster _as you_ — no privileged daemon, no service token, no key to leak.**

`slurm-mcp-server` is a [Model Context Protocol](https://modelcontextprotocol.io) server that
exposes a Slurm cluster to an agent (Claude Code, or any MCP client) through six tools:
inspect the queue, see which GPUs are actually free, submit a batch job, check its status,
read its log, cancel it.

It runs **per user over stdio**. The process executes with the calling user's own Unix
identity, so `sbatch` records the job under that user — accounting, fairshare and ownership
are correct by construction. There is no central service account to impersonate and no
master token to steal.

> Korean version of this document: [README.ko.md](README.ko.md).

## Why this exists

On a shared GPU cluster, agents are good at the wrong thing: given SSH access, an agent will
happily log into a GPU node and start `python train.py` directly. The job never reaches the
scheduler, so the queue, the accounting database and every dashboard built on them stop
reflecting reality. Worse, a second user's scheduled job lands on hardware the scheduler
believes is idle.

This server closes that gap by making "submit through Slurm" the path of least resistance for
the agent — and by refusing to place work on a node that is occupied outside the scheduler.

## What makes it different

**Identity without privilege.** The obvious design is a REST gateway (`slurmrestd`) holding a
master JWT and impersonating users. That token is root-equivalent for the cluster. Running
per-user stdio instead removes the credential entirely: there is nothing to leak, because the
kernel already knows who you are.

**Occupancy is cross-checked, and the check fails closed.** Slurm's `GresUsed` only knows about
jobs Slurm scheduled. A process someone started over SSH is invisible to it. This server also
queries a lightweight node agent for real GPU utilisation and treats
`agent busy > slurm allocated` as an occupied node — excluding it from placement rather than
scheduling a job that would collide. If the agent does not answer, the node is excluded
(override with `SLURM_MCP_ALLOW_SLURM_ONLY=1`).

**Blast-radius limits, not a capability whitelist.** Since the process has exactly the user's
own permissions, a strict allowlist would add no security while making research workloads
painful. Instead the server rejects a small set of irreversible actions (recursive deletes on
shared or system paths, fork bombs, raw device writes), injects a default `--time` so no job
runs unbounded, and warns when output is written outside the home directory.

## Install

```bash
pip install slurm-mcp-server
```

Requires Python 3.10+ and the Slurm client binaries (`sinfo`, `squeue`, `sbatch`, `scancel`,
`scontrol`) on `PATH`. Install it on a submit host — the node where you would normally run
`sbatch`.

Register it with your MCP client. Locally:

```bash
claude mcp add slurm -- slurm-mcp
```

Or from a workstation, running the server on the cluster over a clean pipe:

```bash
claude mcp add slurm -- ssh you@submit-host -- slurm-mcp
```

> ⚠️ Do **not** use `ssh -t`/`-tt`. A PTY corrupts the JSON-RPC stream this server speaks over
> stdio. The connection must stay a clean pipe — that is also what keeps your identity intact.

### Shared install (recommended for a group)

One venv per home directory means as many versions as accounts, and nobody knows who upgraded
what. Keep a single venv on the submit host instead, owned by a maintainer account, and register it
the same way for everyone:

```bash
claude mcp add slurm -- ssh <account>@submit-host -- /opt/slurm-mcp/venv/bin/python -m slurm_mcp
```

The server still runs as each user — their own ssh session starts it; only the code is shared.

```bash
# once, as root (the only sudo; the script prints this line and exits 3 when it is needed)
sudo install -d -o <maintainer> -g <maintainer> -m 755 /opt/slurm-mcp
# install or upgrade, as the maintainer (the script refuses to run as root)
python3 -m pip wheel --no-deps -w dist .
scripts/install_shared_venv.sh --wheel dist/slurm_mcp_server-<version>-py3-none-any.whl [--constraints c.txt]
```

Upgrades happen **in place** (`pip install --force-reinstall --no-deps` into the same venv, with
dependencies installed separately under `--constraints`), so sessions that are already running notice:
every tool response they return carries a `stale_server` entry in `notices` until the user restarts
the session. The script verifies the end state and exits non-zero on any mismatch — the installed
`__version__`, the dist-info version and the source fingerprint must equal the wheel's, and the tree
and its parent directories must be readable by other accounts (1 = mismatch or failed install,
2 = usage, 3 = needs the one-time sudo).

## Configure (optional)

With no configuration the server discovers GPU types, partitions and GRES names from `sinfo`.
That is enough for most clusters.

A site with local quirks can describe them in a policy file. The first file that exists
wins: `$SLURM_MCP_POLICY`, then `~/.config/slurm-mcp/policy.json`, then
`/etc/slurm-mcp/policy.json` — a personal file means the site file is not read at all, so
copy into it whatever you still want from the site defaults.

```json
{
  "gpu_types": [
    {"name": "a6000",   "partition": "a6000",   "gres_type": "a6000"},
    {"name": "pro6000", "partition": "pro6000", "gres_type": "rtxpro6000"},
    {"name": "l40",     "partition": "l40",     "gres_type": "l40",
     "tags": ["wan", "no-shared-data"]}
  ],
  "any_partition": "local",
  "default_scope": "local-only",
  "scopes": {"local-only": ["a6000", "pro6000"]},
  "guards": [
    {"when_tag": "no-shared-data",
     "deny_paths": ["/data"],
     "message": "this node has no /data mount"}
  ]
}
```

- **`gres_type`** is the alias Slurm actually reports. Ours differs from the user-facing name
  (`pro6000` is `rtxpro6000` in GRES); if that mapping is missing, failover fails *silently*.
- **Order of `gpu_types` is the failover order.** Discovery never guesses it — declare it if
  you care.
- **`tags` drive policy**, not names. A `guard` blocks jobs that reference a path on any node
  carrying its tag — useful when a remote node lacks a shared filesystem and the job would
  otherwise fail late, after being scheduled.
- **`scopes`** name subsets of types (e.g. exclude a WAN-attached node from automatic
  failover). `all` is always available.
- **`gpu=` spellings are normalized against the policy** (0.4.2): case, spaces/`-`/`_`, and
  `NVIDIA`/`RTX` prefixes are ignored, and a type's `gres_type` or `partition` also resolves to it —
  `A6000`, `RTX PRO 6000` and `rtxpro6000` all mean `pro6000`/`a6000` here. `all` and the
  `any_partition` (`local`) mean `any`; they do **not** widen the candidate set (use
  `failover_scope="all"` for that). A spelling that matches two types is rejected, not guessed.
  Decision logs keep the resolved name in `requested_gpu` and the original spelling in `gpu_alias`.
- **A requested type whose nodes are all drained/down does not fail over** (0.4.6). Failover is
  for *busy* GPUs; an administratively removed node is reported as an `error` with
  `placement.decision="target_down"` instead of silently landing elsewhere or queueing forever.
  Pass `gpu="any"` (or another type) if a different GPU is fine. `all_full` responses now also
  carry an `error` string.

## Tools

| Tool | Kind | What it does |
|---|---|---|
| `get_queue` | read | Current queue, optionally filtered to your jobs |
| `gpu_availability` | read | Free GPUs per type, cross-checked against node agents |
| `get_job_status` | read | State of one job |
| `get_job_log` | read | Tail of your own job's log (ownership enforced) |
| `submit_job` | write | Render an `sbatch` script and submit it as you |
| `cancel_job` | write | Cancel your own job (ownership verified via `scontrol`) |

The two write tools declare `destructiveHint` and `anthropic/requiresUserInteraction`, so Claude
Code asks before every call, and a user allow-list does not suppress it. Set
`SLURM_MCP_CONFIRM=0` in the server's `env` and restart the session to drop both declarations
(0.4.7). Dry runs, TOCTOU re-approval, the destructive-pattern guard, the rate limit and the
decision log are unaffected.

`submit_job` picks the placement: it tries the GPU type you asked for, falls back through the
policy order if that type is busy, and — when everything is full — tells you instead of
queueing, unless you pass `queue_if_full=true`. `dry_run=true` returns the rendered script
without submitting; the follow-up call re-validates availability, so a job is never submitted
against a stale view.

`submit_job` also covers the `sbatch` features people used to drop to the shell for (both the
placement path and the `partition=` escape path accept them):

- `dependency` → `#SBATCH --dependency=<value>`. `after`, `afterok`, `afternotok`, `afterany`,
  `aftercorr` and `afterburstbuffer` need at least one `:<jobid>` (array index `_N` and `+minutes`
  allowed); `singleton` takes none. Join terms with all `,` (all must hold) or all `?` (any);
  mixing is rejected.
- `array` → `#SBATCH --array=<value>` (`0-9`, `1,3,5`, `0-99:2`, `0-31%4`), at most 1000 tasks
  (`submit.MAX_ARRAY_TASKS`). The idle-reclaim watchdog cancels only its own task
  (`scancel <array>_<task>`), never the whole array.
- `script_path` → the server reads the file as you (normal permissions apply) and treats it exactly
  like `script=`. Regular UTF-8 files up to 256 KiB; cannot be combined with `command` or `script`.
  `--chdir` is still injected as your home, so add `#SBATCH --chdir=` to the script if it relies on
  paths relative to its own folder (a warning says so).
- `script_args` → positional arguments (`$1`, `$@`). Because the script goes to `sbatch` on stdin,
  they become one `set -- <args…>` line right after the last effective `#SBATCH` line. Only with
  `script`/`script_path`; up to 64 args of 4096 chars, no NUL or newline. The line goes through the
  same danger checks as the rest of the script.

If the script already has `--dependency`/`--array` (`-d`/`-a`) and the parameter disagrees, the call
is rejected; the same value is applied once. The `placement` and `submitted` decision-log events record
`dependency`, `array`, `script_path` and `n_script_args` (not copied to the shared log).

## Idle reclaim (optional)

A job that holds a GPU without using it is invisible to Slurm: the scheduler knows the
resource was *allocated*, not whether anything runs on it. When a site turns this on,
`submit_job` injects a watchdog (`idle_watch.py`, stdlib only) into the job script so the
check happens **inside the job**, where its own cgroup is knowable.

A sample counts as idle only when all three hold, for `minutes` in a row:

1. every GPU the job's processes sit on reports `utilization.gpu` at or below `util_thr`
   (no GPU process of its own also counts — that is a job squatting on a card);
2. the job cgroup's `cpu.stat usage_usec` delta, **minus the watchdog's own CPU**, is at or
   below `cpu_thr_s`;
3. `ceil(minutes*60/check_every_s)` consecutive samples — any activity resets the counter.

Samples it could not read (nvidia-smi failure, unreadable `cpu.stat`) neither count as idle
nor reset the streak; five consecutive failures disable the watchdog and log why. Only PIDs
in the job's own cgroup are counted, so a resident serving process belonging to someone else
on the same node is never mistaken for the job's work.

```json
{"idle_reclaim": {"enabled": true, "action": "warn", "minutes": 60,
                  "util_thr": 5, "cpu_thr_s": 2.0, "check_every_s": 60, "grace_s": 120,
                  "exclude_job_name_prefixes": ["abx-"]}}
```

Off by default — it cancels other people's jobs, so a site opts in deliberately. A malformed
block does not silently revert to defaults, and it does not take the rest of the policy down
either: `idle_reclaim` alone is disabled and the reason is attached to every `submit_job`
response under `warnings`, while GPU types and partitions load normally.

Start with `action: "warn"` (one line on the job's stdout, one `idle_warn` event, watching
continues); move to `"cancel"` once you trust it. Cancel records `idle_cancel` **before** it
acts, then sends `SIGTERM` to the PIDs in the job cgroup's `user` subtree (skipping the batch
shell `slurm_script` and the watchdog itself), waits `grace_s`, and finally runs
`scancel <job>` (SIGKILL). It does not use `scancel --signal=TERM`: by default that signal
never reaches the batch step — the shell and the training process under it (`man scancel`) —
and `--full` would kill the watchdog before the grace period ends. The watchdog therefore
ignores SIGTERM/SIGINT/SIGHUP — but only from the moment it starts reclaiming, never while it
is merely watching (installing that at startup would hold every normally finishing job in
COMPLETING for `KillWait`). Opt a single job out with `submit_job(..., idle_reclaim=false)`.

Scope: jobs submitted through this server. Hand-rolled `sbatch` and SSH sessions are not
touched — this is politeness added to the jobs this tool creates, not enforcement. The
watchdog is launched with `/usr/bin/python3` (jobs inherit the submitter's environment, so a
bare `python3` could resolve to a conda/venv interpreter); it needs nothing but the stdlib.

## Submit rate limit

One server process is one agent session, and `submit_job` refuses more than
`max_submits_per_min` successful submissions in any 60-second window inside it. The default
is **12**, measured rather than guessed: across users, the busiest legitimate minute in our
decision log was 7 submissions (a hyper-parameter sweep), while a runaway script managed 895
attempts in 5 seconds. Twelve is about twice that legitimate peak, and the runaway is still
stopped after 12. One power user peaked at 16 — a site with that pattern raises the number
below rather than going unlimited.

```json
{"limits": {"max_submits_per_min": 12}}
```

Precedence, first one wins: `SLURM_MCP_MAX_SUBMITS_PER_MIN` when it is set to a non-empty
value (**including `0`**), then the policy file, then the built-in default. `0` blocks every
submission — that is the kill switch an evaluation harness uses to make real submission
impossible, so a policy file must not be able to raise it. The policy file is read once,
lazily, on the first submission of the process; the limit does not change mid-session.

When the limiter trips, `submit_job` returns `error_kind: "rate_limited"` plus
`retry_after_s` — whole seconds until the oldest submission leaves the window — and the error
message says the same. Other failures are labelled `error_kind: "sbatch_error"` (sbatch itself
refused) or `"slurm_unavailable"` (not a submit host). The label, never the free-text message,
is what reaches the shared decision log, so a site can count how often the limiter fired
without publishing anyone's paths.

## Limits (read before you trust it)

- **This is ergonomics, auditability and footgun prevention — not enforcement.** As long as
  users have SSH access to compute nodes, the guardrails here can be bypassed. Real enforcement
  is `pam_slurm_adopt`, `job_submit/lua` and QOS, all outside this project.
- **Rate limits are per process, best effort.** Two sessions are two processes; there is no
  shared state to bound total usage. Per-user quotas belong in Slurm QOS. The knob and its
  default live in [Submit rate limit](#submit-rate-limit).
- **MCP approval annotations are UX hints,** not a security boundary — the spec says so, and
  headless clients auto-deny rather than prompt.
- **Multi-type GPU nodes are not supported** (one GRES type per node is assumed).

## Development

```bash
python -m venv .venv && ./.venv/bin/pip install -e ".[dev]" pytest
./.venv/bin/python -m pytest -q
```

Tests need neither a cluster nor a network: parser fixtures are captured from real `sinfo` and
`squeue` output. Only the server-layer test imports `fastmcp`; it is skipped when absent.

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
