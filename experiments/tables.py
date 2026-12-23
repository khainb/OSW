"""The LaTeX tables of the experiments, from the result files (experiments that have not been run are skipped).
Usage: python experiments/tables.py <out_dir> [results_root=experiments]      writes <out_dir>/tab_<name>.tex:
    flow_main (Table 1), tightness (2), types (3), otdd (4), flow_main_range (5), flow_app (6)
Best value of a column in bold, times excepted (the Wasserstein distance is the reference).  At most four digits after the point.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau
from figures import load, seeds, FLOW, MAIN, APPENDIX, HERE

TEX = dict(SW=r"$\SW_2^2$", EBSW=r"EBSW$_2^2$", dSW=r"$d\cdot\SW_2^2$", maxSW=r"$\maxSW_2^2$", maxdSW=r"max-$d$-$\SW_2^2$",
           Obs=r"Observable ($K=5$)", oOSW=r"o-$\OSW_2^2$", OSW_d=r"$\OSW_{2,d}^2$", OSW_2d=r"$\OSW_{2,2d}^2$", OSW_md=r"$\OSW_{2,\md}^2$",
           OSWdist=r"$\left(\OSW^{\mathrm{dist}}_{\Lip,L}\right)^2$ ($K=5$)", OSWnet1=r"$\left(\OSW^{\mathrm{net}}_{\Lip,1}\right)^2$",
           OSWnet=r"$\left(\OSW^{\mathrm{net}}_{\Lip,L}\right)^2$", W2=r"$W_2^2$")
UP, DOWN = r"$\uparrow$", r"$\downarrow$"


def f(x, k=4): return "%.*f" % (k, x)


def bold(rows, col, best, skip=()):
    """rows: {name: [(value, text), ...]}; marks the best shown value of one column."""
    v = {m: float("%.4f" % r[col][0]) for m, r in rows.items() if r[col] and m not in skip}
    if not v: return
    b = best(v.values())
    for m in v:
        if v[m] == b: rows[m][col] = (rows[m][col][0], r"\textbf{%s}" % rows[m][col][1])


def write(out, name, cols, head, rows, caption, label, group=None):
    t = [r"\begin{table}[t]", r"\centering", r"\caption{%s}" % caption, r"\label{%s}" % label, r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{%s}" % cols, r"\toprule"]
    if group: t.append(group)
    t += [" & ".join(head) + r" \\", r"\midrule"]
    t += [TEX.get(m, m) + " & " + " & ".join(c[1] if c else "--" for c in r) + r" \\" for m, r in rows.items()]
    t += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (Path(out) / ("tab_%s.tex" % name)).write_text("\n".join(t), encoding="utf-8"); print("ok", name)


def tightness(root, out):
    Rs = [(d, load(root, "simulation/results/tightness_d%d.json" % d)) for d in (10, 50)]; Rs = [(d, R) for d, R in Rs if R]
    if not Rs: return
    rows = {m: [] for m in TEX if any(m in R[0]["values"] for _, R in Rs)}; rows["W2"] = []
    for _, R in Rs:
        W = np.array([q["W2"] for q in R])
        for m in rows:
            if m == "W2": rows[m] += [(1, "1"), (1, "1"), (0, f(np.mean([q["time_W2"] for q in R]), 2))]; continue
            if m not in R[0]["values"]: rows[m] += [None] * 3; continue
            v = np.array([q["values"][m] for q in R]); r = v / W; tau = kendalltau(v, W)[0]; t = np.mean([q["time"][m] for q in R])
            rows[m] += [(np.median(r), f(np.median(r))), (tau, f(tau)), (t, f(t, 2))]
    for i in range(len(Rs)):
        bold(rows, 3 * i, max, ("W2",)); bold(rows, 3 * i + 1, max, ("W2",))
    write(out, "tightness", "l" + "ccc" * len(Rs), ["Quantity"] + ["Median ratio " + UP, r"Kendall $\tau$ " + UP, "Time (s) " + DOWN] * len(Rs), rows,
          r"Ratio to $W_2^2(\mu,\nu)$, rank agreement with $W_2^2(\mu,\nu)$, and time on pairs of measures with $n=%d$ samples." % Rs[0][1][0]["n"], "tab:tightness",
          " & " + " & ".join(r"\multicolumn{3}{c}{$d=%d$}" % d for d, _ in Rs) + r" \\")


KINDS = [("Shift", ("shift",)), ("Scaling", ("iso", "aniso")), ("Rotation", ("rot",)), (r"Student's $t$", ("t_vs_gauss",)), ("Mixtures", ("gmm_move", "gmm_reweight"))]


def types(root, out):
    """Median ratio to W_2^2 for every type of pair."""
    Rs = [(d, load(root, "simulation/results/tightness_d%d.json" % d)) for d in (10, 50)]; Rs = [(d, R) for d, R in Rs if R]
    if not Rs: return
    rows = {m: [] for m in TEX if any(m in R[0]["values"] for _, R in Rs)}
    for _, R in Rs:
        for _, ks in KINDS:
            for m in rows:
                v = [q["values"][m] / q["W2"] for q in R if q["kind"] in ks and m in q["values"]]; rows[m].append((np.median(v), f(np.median(v))) if v else None)
    for c in range(len(KINDS) * len(Rs)): bold(rows, c, max)
    write(out, "types", "l" + "c" * (len(KINDS) * len(Rs)), ["Quantity"] + [t for t, _ in KINDS] * len(Rs), rows, r"Median ratio to $W_2^2(\mu,\nu)$ " + UP + " for each type of pairs.",
          "tab:types", " & " + " & ".join(r"\multicolumn{%d}{c}{$d=%d$}" % (len(KINDS), d) for d, _ in Rs) + r" \\")


def otdd(root, out):
    Rs = [(t, load(root, "otdd/results/%s.json" % s)) for s, t in (("mnist", "MNIST"), ("cifar10_pca784", "CIFAR-10"))]; Rs = [(t, R) for t, R in Rs if R]
    if not Rs: return
    rows = {m: [] for m in TEX if m in Rs[0][1][0]["values"]}
    for _, R in Rs:
        W = np.array([q["OTDD"] for q in R])
        for m in rows:
            v = np.array([q["values"][m] for q in R]); tau = kendalltau(v, W)[0]; rows[m] += [(np.median(v / W), f(np.median(v / W)) if np.median(v / W) >= 5e-5 else "$<0.0001$"), (tau, f(tau))]
    for c in range(2 * len(Rs)): bold(rows, c, max)
    q = Rs[0][1][0]; L = q["L"]["OSW_2d"] if "L" in q else q["d"] + min(q["d"], 200)      # 200: linear.K_OPT
    rows = {(r"$\OSW_{2,%d}^2$" % L if m == "OSW_2d" else m): r for m, r in rows.items()}   # d > K_OPT: not 2d (see osw/suite.py)
    write(out, "otdd", "l" + "cc" * len(Rs), ["Quantity"] + ["Median ratio " + UP, r"Kendall $\tau$ " + UP] * len(Rs), rows,
          r"Ratio to the squared optimal transport dataset distance and rank agreement with it.", "tab:otdd", " & " + " & ".join(r"\multicolumn{2}{c}{%s}" % t for t, _ in Rs) + r" \\")


def flows(root, out, cases, name, text, ranges=True):
    """Distance to the Wasserstein flow averaged over the steps: mean over the seeds, range in brackets; time of seed 0."""
    F = [(t, str(Path(root) / "flow/results" / c)) for t, c in cases]; F = [(t, seeds.load(p)) for t, p in F if Path(p + ".json").exists()]
    if not F: return
    rows = {FLOW[m]: [] for m in FLOW if all(m in by for _, (_, by) in F)}
    for _, (R, by) in F:
        for m, k in FLOW.items():
            if k not in rows: continue
            v = [np.mean(q["traj"]) for q in by[m].values()]
            rows[k].append((np.mean(v), f(np.mean(v)) + (" [%s, %s]" % (f(min(v)), f(max(v))) if len(v) > 1 and ranges else "")))
    for c in range(len(F)): bold(rows, c, min)
    for m, k in FLOW.items():
        if k in rows: t = np.mean([by[m][0]["time_per_step"] for _, (_, by) in F]); rows[k].append((t, f(t, 2)))
    rows["W2"] = [None] * len(F) + [(0, f(np.mean([R["time_ot"] for _, (R, _) in F]), 2))]
    write(out, name, "l" + "c" * (len(F) + 1), ["Loss"] + [t for t, _ in F] + ["Time per step (s)"], rows, text, "tab:" + name.replace("_", "-"))


if __name__ == "__main__":
    out = Path(sys.argv[1]); root = sys.argv[2] if len(sys.argv) > 2 else HERE; out.mkdir(parents=True, exist_ok=True)
    tightness(root, out); types(root, out); otdd(root, out);
    flows(root, out, MAIN, "flow_main", r"Average distance to the Wasserstein flow " + DOWN + r" and time per step.", False)
    flows(root, out, MAIN, "flow_main_range", r"Mean and range over the seeds of the average distance to the Wasserstein flow " + DOWN + r" for the flows of~\cref{tab:flow-main}.")
    flows(root, out, APPENDIX, "flow_app", r"Average distance to the Wasserstein flow " + DOWN + r" and time per step for the other five flows (mean and range over the seeds).")
