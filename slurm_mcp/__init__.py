"""연구실 GPU 클러스터용 Slurm MCP 서버 (per-user stdio).

호출 사용자의 Unix 신원 그대로 실행되어 sbatch/squeue/scancel을 부른다.
특권 0 — root/sudo/JWT/slurmrestd 불필요. Claude(CLI)가 SSH 직접점유 대신
Slurm 경유로 GPU 잡을 제출·조회·취소하게 하는 것이 목적이다.
"""

__version__ = "0.3.0"
