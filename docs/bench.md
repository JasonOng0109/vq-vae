# Evaluation speed (task D1, branch chore/100x)

Generated from command output. Do not edit the numbers by hand.

## Baseline (old code, git 8a451ad)

Unit: `scripts/run_experiments.py --dataset planted --seed 0 --device cpu`, alone in this worktree. Another agent also used the CPU at the same time (load average 6 to 15), and short probes of this task ran in parallel. The time is therefore an upper bound for a quiet machine.

```
$ /usr/bin/time -p uv run python scripts/run_experiments.py --dataset planted --seed 0 --device cpu --out <tmp>
V1-requant 227.0 s
V2-bypass 230.7 s
V3-post 222.2 s
AE 163.7 s
wrote /private/tmp/claude-501/s/871957708142/scratchpad/bench/base_planted0.json 853.3 s
real 875.43
user 1851.36
sys 1133.10
```

The baseline JSON is equal to the committed results/exp_planted_seed0.json (max difference 0, metadata fields ignored).
