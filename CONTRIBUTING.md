# Contributing

Thanks for taking a look. This project is small and maintained by a research lab, so the
process is deliberately light.

## Getting help / reporting problems

- **Something is broken, or a Slurm output format doesn't parse** → open an issue with the raw
  command output (`sinfo -O ...`, `squeue -o ...`) and your Slurm version. Parser bugs are the
  most common failure mode and are usually a two-line fix once we can see the literal text.
- **Question about behaviour** → open an issue; there is no separate forum.
- **Security-relevant finding** → please open a private security advisory on GitHub rather than
  a public issue.

## Development setup

```bash
python -m venv .venv
./.venv/bin/pip install -e . pytest
./.venv/bin/python -m pytest -q
```

Tests require no cluster and no network. Fixtures are literal captures of real Slurm output.
Only `tests/test_server_policy.py` needs `fastmcp`; it skips if that isn't installed.

## What we look for in a change

- **Site-specific values do not belong in the source.** GPU names, partitions, GRES aliases,
  path guards and scopes are configuration (`config.Policy`), discovered from `sinfo` or read
  from a policy file. A patch that hardcodes your cluster's names will be asked to move them.
- **A test that would have caught the bug.** Parser changes need a fixture with the real text.
- **Fail closed on placement.** When occupancy is uncertain, exclude the node — do not schedule
  and hope.
- **Docstrings explain _why_.** Several decisions here look odd until you know the failure that
  caused them; keep that context in the code.

## Commit and PR

One logical change per PR, with the reasoning in the description. Please run `pytest` before
pushing; CI runs the same suite on Python 3.10–3.13 plus a full-history secret scan.
