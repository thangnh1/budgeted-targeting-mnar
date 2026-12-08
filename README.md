# Certifying budgeted targeting when tracking loss depends on the outcome

Code for the paper *Certifying Budgeted Targeting When Tracking Loss Depends on the Outcome* (Nguyen Huy Thang).

The method decides whether a budget-$b$ targeting rule learned from a randomized experiment is guaranteed to beat random allocation of the same budget when the outcome is recorded only for tracked units and tracking may depend on the outcome. Departures from missing-at-random are bounded by an odds ratio $\Gamma$.

## Layout

```
src/
  bounds.py      sharp odds-ratio bounds, max-min score s_b, orthogonal score
  calibrate.py   budget calibration with DKW slack, tie keys
  certify.py     simultaneous lower bounds (Gaussian multiplier max-t)
  learners.py    LightGBM nuisances (a_t, c_t), cross-fitting
  pipeline.py    one replication of the full procedure on a simulation design
  dgp.py         simulation designs (cert / trap / flat, flip, four-segment)
  oracle.py      population V_b(Gamma) and Gamma*(b) for a known design
  cost.py        cost-of-honesty experiments (Theorem 3)
  oregon.py      Oregon Health Insurance Experiment benchmark
experiments/
  run.py                 resumable runner for the simulation blocks in configs/
  aggregate_b1.py        safety metrics (Section 6.2)
  power_table_b1.py      power table (Table 1)
  compare_b8.py          coverage audit (Table 2)
  run_cost.py            cost of honesty (Section 6.3)
  run_oregon.py          Oregon benchmark (Section 7)
  aggregate_b7.py        Oregon summary
  oregon_fullsample.py   full-sample worst-case advantage estimates (Table 4)
  oregon_halfsplit.py    intervals for a rule learned on one half, evaluated on the other
  oregon_condor.py       conditional response-outcome odds ratios
  oregon_randomized.py   tie-key gap and learned randomized max-min rules
  local_power.py         power under local alternatives (Section 6)
  power_decomp.py        oracle vs learned power near the frontier (Section 6)
  diag_seg.py            four-segment diagnostic (Section 6.4)
```

## Setup

Python 3.9 or later.

```
pip install -r requirements.txt
python -m pytest tests
```

## Reproducing the results

Simulations (Section 6). Each block writes `results/<block>/part-*.jsonl` and can be stopped and resumed.

```
python experiments/run.py --block B1_full --workers 8    # main grid, 14,400 replications
python experiments/aggregate_b1.py B1_full
python experiments/power_table_b1.py
python experiments/local_power.py
python experiments/power_decomp.py      # after B1_full
python experiments/run.py --block B5 --workers 8          # deletion checks
python experiments/run.py --block B6 --workers 8          # s_b vs lower-bound ranking
python experiments/run.py --block B8_coverage --workers 8
python experiments/run.py --block B8_truth --workers 8    # coverage audit, targets on 1e6 points
python experiments/compare_b8.py
python experiments/run_cost.py
```

The main grid takes a few days on an 8-core laptop; B8_truth takes about 10 hours with 6 workers.

Oregon benchmark (Section 7). Download the public-use files from the NBER
(<https://www.nber.org/research/data/oregon-health-insurance-experiment-data>) and unpack them so that the Stata files are in

```
data/raw/oregon_dl/OHIE_Public_Use_Files/OHIE_Data/oregonhie_*_vars.dta
```

Then

```
python experiments/run_oregon.py --seeds 200
python experiments/run_oregon.py --seeds 200 --strat draw --out B7_draw   # lottery draw as a covariate
python experiments/run_oregon.py --seeds 200 --b 0.3 --B 10000 --out B7_single_b
python experiments/aggregate_b7.py results/B7/runs.jsonl
for s in $(seq 0 49); do python experiments/oregon_fullsample.py --seed $s; done
for s in $(seq 0 19); do python experiments/oregon_fullsample.py --seed $s --learner logit; done
python experiments/oregon_halfsplit.py --splits 5
python experiments/oregon_condor.py
python experiments/oregon_randomized.py --splits 5
```

The data are not included in this repository. Please follow the NBER terms of use and cite Finkelstein et al. (2012) and Taubman et al. (2014) when using them.

## License

MIT
