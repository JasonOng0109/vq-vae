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

## New code, CPU (default), full unit

Output of the command, copied from the terminal (run at 03:03-03:10; another agent used the CPU, load average about 10).

```
$ uv run python scripts/bench_eval.py --dataset planted --seed 0 --old-json <baseline json> --old-seconds 875.43 --new-args "--jobs 4"
bench_eval: dataset planted, seed 0, n_images all, new device cpu --jobs 4, old: reused <baseline json>
old time  875.4 s
new time  433.5 s
factor    2.02x
max |old - new| over numeric leaves: 0 at None
non-numeric or structural mismatches: 0
max |committed - new|: 0 at None; mismatches: 0
```

## MPS option: not used

On 30 images (old = the CPU result of the new code, which equals the old code on these 30 images):

```
$ uv run python scripts/bench_eval.py --dataset planted --seed 0 --n-images 30 --device mps --old-json <cpu json> --old-seconds 151.2
old time  151.2 s
new time  91.2 s
factor    1.66x
max |old - new| over numeric leaves: 0.00176 at ('variants', 'V2-bypass', 'H5', 'd_centroid', 'ratio', 'ci', 1)
non-numeric or structural mismatches: 0
```

The MPS decoder differs from the CPU decoder by about 1e-6 per pixel; bisection decisions then change and results move by more than 1e-5. The full MPS run took more than 15 minutes while the CPU was loaded, and it was stopped. CPU stays the default.

## scripts/reproduce.sh (fast path, JOBS=4): partial

Started 03:11, stopped at 03:43 at the end of the time box (load average 16 to 21 from other agents). Two of six jobs finished:

```
AE 789.2 s
wrote results/exp_pneumonia_seed0.json 789.4 s
V1-requant 835.2 s
V2-bypass 824.5 s
V3-post 821.8 s
AE 826.1 s
wrote results/exp_planted_seed0.json 864.6 s
```

Both files are equal to the committed files (max difference 0; only git hash and seconds change). Under this load, the planted job took as long as the baseline did under its own load: the factor depends strongly on the other load on the CPU. The real-data job has one variant, so --jobs gives no gain there.
