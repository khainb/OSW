# Experiments

`bash experiments/run_all.sh <letters>` runs experiments and writes `<folder>/results/<name>.json` and a log. An
interrupted run continues from its file when it is started again, except B, which starts from the beginning. `bash experiments/run_all.sh figures` draws all figures and tables of the
paper into `experiments/output`.

| | Experiment | Script | In the paper |
|---|---|---|---|
| - | Two pairs in the plane | `examples/examples_orth.py` | Figure 1 |
| D | Gradient flows in R^2, six pairs, seed 0 | `flow/flow2d.py` | Figures 2, 3, 4, 12-14, Tables 1, 5, 6 |
| G | Gradient flows between the Bunny and the Armadillo, seed 0 | `flow/flow3d.py`, `flow/render.py` | Figures 4, 5, 12, 15, Tables 1, 5, 6 |
| H | Color transfer, two pairs of images, seed 0 | `flow/flow3d.py` | Figures 4, 6, 12, 16, Tables 1, 5, 6 |
| S1, S2 | The flows of D, G and H from seeds 1 and 2 (losses with a random part) | same | same |
| C | Sample complexity | `sample_complexity/rates.py` | Figures 7, 8 |
| A | Tightness, rank agreement and time on 50 pairs, d = 10 and 50 | `simulation/tightness.py` | Tables 2, 3 |
| E | Running time up to n = 100,000 | `timing/run_time.py` | Figure 10 |
| B | Number of projections | `simulation/num_projections.py` | Figure 9 |
| F | Tightness against time, 10 pairs | `simulation/budget.py` | Figure 11 |
| I | Dataset distances (OTDD) on MNIST and CIFAR-10 | `otdd/run_otdd.py` | Table 4 |

Shared files: `common.py` (device, learning-rate scales, exact reference), `pairs.py` (every pair of measures), `flow/run.py`
(the loop of the flows), `flow/seeds.py` (mean, range and median over the seeds), `figures.py` and `tables.py` (from the
result files).

- **Times.** A, F, G, D, H and E record running times next to exact optimal transport: run them alone on an idle machine.
  A, E and F start with a warm-up run; the time per step of a flow is an average over its steps, start-up included.
- **Smaller runs.** Most scripts take the sample size, or its maximum, as an optional argument, and `otdd/run_otdd.py` takes the
  number of pairs, e.g.
  `python -I experiments/simulation/tightness.py 10 out.json 1000 5` for 5 pairs with 1000 samples.
- **Names in the files of the flows.** `oswd` and `osw` are OSW with d and d(d+1)/2 linear projections, `nl` is OSW with
  distance-to-point functions, `obsnet` and `nlnet` are networks with one and with several outputs, `obs` is the observable
  Wasserstein distance.
