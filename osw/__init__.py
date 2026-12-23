"""osw: Optimal Sliced Wasserstein and the sliced baselines of the paper (torch, float64).

    suite       evaluate(X, Y): every distance of the paper on one pair of samples, with its time
    flow        FlowLoss: every distance as the loss of a gradient flow, with the same solvers
    sliced      one-dimensional costs by sorting, weights of energy-based SW, Gaussian frame
    linear      max-SW, o-OSW and OSW with linear projections: one projected gradient ascent
    nonlinear   OSW with 1-Lipschitz projection functions and the observable Wasserstein distance
    distance    the distance-to-point projection functions
    network     the 1-Lipschitz networks
    otdd        optimal transport dataset distance and its Euclidean embedding
    exact       exact W_2^2 (POT), the reference only
"""
