"""Shared-slack toy: does the paper's manual inner-optimizer routing degrade
under many-to-many constraint-variable coupling?

m equality constraints share p slack dofs:  h_j = (A s)_j - phi_j(y),
A [m,p] sparse (2 nonzeros/row). m <= p: slacks alone can satisfy all
constraints (paper's one-to-one regime). m > p: slack subsystem is
over-determined, y must help -- but paper routing never sends these gradients
to the trunk.

Conditions match the paper's mode-collapse ablation: zero training tolerance,
L1 violation loss, eval at 2% of phi range, diversity (DPP) on y, pooled
adaptive ALM, plus 2 inequalities on y. Appendix G runs use --y-dim 64
--s-hidden 128 (see README.md and submit_*.sh for the full settings).

Usage:
    python toy.py --method inner --m 4 --p 8 --seed 0
    python toy.py --certify --m 4 --p 8        # is the problem itself feasible?
"""

import argparse
import json
import os

import torch
import torch.nn as nn

torch.set_num_threads(1)

Y_DIM = 8
PHI_SCALE = 0.8
PHI_GAIN = 6.0   # default; --phi-gain overrides (2 = easy base)
N_INEQ = 2
INEQ_B = 0.3
EVAL_TOL_ABS = 0.02 * PHI_SCALE   # paper: eval feasibility at 2% of phi range
EVAL_EPS = 1e-4
BATCH = 256
LR = 1e-3
LR_FINAL_FRAC = 0.05
LAMBDA_PERF = 0.1
LAMBDA_DPP = 0.05
SIGMA = 0.3
ALM_GAMMA = 5e-3
ALM_WARMUP = 500
ALM_C_CAP = 5.0
ALM_ALPHA = 0.9
HIST_EVERY = 200


# ---------------------------------------------------------------- problem

def build_kink(m, gain, gen, depth=4, width=64):
    """Frozen deep random ReLU net R^Y_DIM -> R^m: piecewise-linear with many
    kinks (count grows with depth x gain), the non-smooth analogue of the
    UAV geometry pipeline. Pointwise trivial for the slack, hard to TRACK."""
    dims = [Y_DIM] + [width] * depth + [m]
    layers = []
    for i in range(len(dims) - 1):
        lin = nn.Linear(dims[i], dims[i + 1])
        with torch.no_grad():
            lin.weight.copy_(torch.empty_like(lin.weight)
                             .normal_(0, gain / dims[i] ** 0.5, generator=gen))
            lin.bias.copy_(torch.empty_like(lin.bias).normal_(0, 0.1, generator=gen))
        for prm in lin.parameters():
            prm.requires_grad_(False)
        layers.append(lin)
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def build_problem(m, p, identity_a=False, kink_gain=3.0, problem_seed=0,
                  s_hidden=32):
    """Frozen problem, deterministic per problem_seed: subsystem S, phi params
    W,B, ineq vectors V, coupling matrix A [m,p] with 2 nonzeros per row (or
    identity when identity_a, requires m==p), and the kink target (net,
    mean, std) standardized over the reachable y-distribution.

    problem_seed redraws the whole instance, used only to replace a rung
    whose seed-0 draw certifies pathological (e.g. m=8,p=6)."""
    gen = torch.Generator().manual_seed(problem_seed)

    S = nn.Sequential(nn.Linear(Y_DIM, s_hidden), nn.Tanh(),
                      nn.Linear(s_hidden, Y_DIM), nn.Tanh())
    for prm in S.parameters():
        with torch.no_grad():
            prm.copy_(torch.empty_like(prm).uniform_(-0.5, 0.5, generator=gen))
        prm.requires_grad_(False)

    def unit_rows(n):
        Wm = torch.randn(n, Y_DIM, generator=gen)
        return Wm / Wm.norm(dim=1, keepdim=True)

    W = unit_rows(m)
    B = torch.empty(m).normal_(0.0, 0.3, generator=gen)
    V = unit_rows(N_INEQ)

    # A: 2 nonzeros per row, unit rows; redraw until rank is maximal
    # (min(m,p)) so m<=p really is slack-solvable.
    k = min(2, p)
    for _ in range(100):
        A = torch.zeros(m, p)
        for j in range(m):
            cols = torch.randperm(p, generator=gen)[:k]
            A[j, cols] = torch.randn(k, generator=gen)
        A = A / A.norm(dim=1, keepdim=True)
        if torch.linalg.matrix_rank(A) == min(m, p):
            break
    # kink target drawn last: earlier draws identical to previous runs
    K = build_kink(m, kink_gain, gen)
    with torch.no_grad():
        y_ref = S(torch.tanh(torch.randn(4096, Y_DIM, generator=gen)))
        k_ref = K(y_ref)
        kink = (K, k_ref.mean(dim=0), k_ref.std(dim=0) + 1e-8)
    if identity_a:
        assert m == p, "identity A requires m == p"
        A = torch.eye(m)
    return S, W, B, V, A, kink


def phi(y, W, B, kink=None, amp=0.0, phi_gain=PHI_GAIN):
    """Base phi plus optional non-smooth kink term (standardized frozen ReLU
    net): pointwise trivial for the slack (s = phi(y) always exists), but
    hard to TRACK across a wide y-spread -> persistent residuals -> collapse
    pressure on the trunk."""
    out = PHI_SCALE * torch.tanh(phi_gain * (y @ W.T) + B)
    if amp > 0.0:
        K, km, ks = kink
        out = out + amp * (K(y) - km) / ks
    return out


def constraints(s, y, W, B, V, A, kink=None, amp=0.0, phi_gain=PHI_GAIN):
    """h [B,m] signed equality residuals, g [B,n_ineq] signed ineq values."""
    h = s @ A.T - phi(y, W, B, kink, amp, phi_gain)
    g = y @ V.T - INEQ_B
    return h, g


def feasible_fraction(h, g):
    """Paper criterion at eval tol: relu(|h|-tol)<=eps and relu(g)<=eps."""
    ok_h = (torch.relu(h.abs() - EVAL_TOL_ABS) <= EVAL_EPS).all(dim=1)
    ok_g = (torch.relu(g) <= EVAL_EPS).all(dim=1)
    return (ok_h & ok_g).float().mean().item()


# ---------------------------------------------------------------- model

class Model(nn.Module):
    def __init__(self, p, slack_hidden=128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                   nn.Linear(64, 64), nn.ReLU())
        self.latent_head = nn.Linear(64, Y_DIM)
        self.slack_head = nn.Sequential(nn.Linear(64, slack_hidden), nn.ReLU(),
                                        nn.Linear(slack_hidden, slack_hidden), nn.ReLU(),
                                        nn.Linear(slack_hidden, p))

    def forward(self, zeta):
        f = self.trunk(zeta)
        z = torch.tanh(self.latent_head(f))
        s = self.slack_head(f)
        return z, s

    def groups(self):
        return {"trunk": list(self.trunk.parameters()) + list(self.latent_head.parameters()),
                "slack": list(self.slack_head.parameters())}


# ---------------------------------------------------------------- ALM (verbatim)

class ALMState:
    def __init__(self, n_total):
        self.v = torch.zeros(n_total)
        self.mu = torch.zeros(n_total)
        self.lam = torch.zeros(n_total)

    def update(self, C_detached, step):
        c = C_detached.mean(dim=0)
        c = ALM_C_CAP * torch.tanh(c / ALM_C_CAP)
        self.v = ALM_ALPHA * self.v + (1.0 - ALM_ALPHA) * c.pow(2)
        sw = min(1.0, step / ALM_WARMUP)
        self.mu = self.mu + (ALM_GAMMA * sw * c.abs() / (self.v.sqrt() + 1e-8)).clamp(min=0)
        self.lam = (self.lam + self.mu * c).clamp(min=0)
        return self.lam


# ---------------------------------------------------------------- diversity

def dpp_loss(y):
    n = y.shape[0]
    d2 = ((y.unsqueeze(1) - y.unsqueeze(0)) ** 2).sum(dim=2)
    L = torch.exp(-d2 / (2.0 * SIGMA ** 2)) + 1e-4 * torch.eye(n)
    return -torch.linalg.slogdet(L).logabsdet / n


def pair_distance(y):
    d = torch.cdist(y, y)
    n = y.shape[0]
    return (d.sum() / (n * (n - 1))).item()


# ---------------------------------------------------------------- training

def accumulate_grad(term, params):
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    for prm, grd in zip(params, grads):
        if grd is None:
            continue
        prm.grad = grd.detach().clone() if prm.grad is None else prm.grad + grd.detach()


def evaluate(model, S, W, B, V, A, kink=None, amp=0.0, phi_gain=PHI_GAIN, n_eval=2048):
    gen = torch.Generator().manual_seed(12345)
    with torch.no_grad():
        z, s = model(torch.randn(n_eval, 2, generator=gen))
        y = S(z)
        h, g = constraints(s, y, W, B, V, A, kink, amp, phi_gain)
        return {"feasibility": feasible_fraction(h, g),
                "pair_dist_y": pair_distance(y),
                "dpp_loss_y": dpp_loss(y).item(),
                "objective": (y @ torch.full((Y_DIM,), 0.5)).mean().item(),
                "mean_abs_h": h.abs().mean(dim=0).tolist(),
                "max_abs_h": h.abs().max(dim=0).values.mean().item()}


def train(method, m, p, seed, steps, lambda_dpp=LAMBDA_DPP, identity_a=False,
          amp=0.0, phi_gain=PHI_GAIN, slack_hidden=128, slack_lr=None,
          problem_seed=0, s_hidden=32):
    torch.manual_seed(seed)
    S, W, B, V, A, kink = build_problem(m, p, identity_a, problem_seed=problem_seed,
                                        s_hidden=s_hidden)
    model = Model(p, slack_hidden=slack_hidden)
    n_total = m + N_INEQ
    alm = ALMState(n_total)
    c_vec = torch.full((Y_DIM,), 0.5)

    if method == "baseline":
        opts = [torch.optim.AdamW(model.parameters(), lr=LR)]
    else:
        grp = model.groups()
        opts = [torch.optim.AdamW(grp["trunk"], lr=LR),
                torch.optim.AdamW(grp["slack"], lr=slack_lr if slack_lr else LR)]
    lr_gamma = LR_FINAL_FRAC ** (1.0 / steps)
    scheds = [torch.optim.lr_scheduler.ExponentialLR(o, gamma=lr_gamma) for o in opts]

    history = {"step": [], "feasibility": [], "pair_dist_y": []}

    for step in range(steps):
        z, s = model(torch.randn(BATCH, 2))
        y = S(z)
        h, g = constraints(s, y, W, B, V, A, kink, amp, phi_gain)
        # zero training tolerance, L1 violation
        C = torch.cat([h.abs(), torch.relu(g)], dim=1)
        lam = alm.update(C.detach(), step)
        loss_per = C.mean(dim=0)                       # L1, per constraint
        loss_main = LAMBDA_PERF * (y @ c_vec).mean() + lambda_dpp * dpp_loss(y)

        if method == "baseline":
            loss = loss_main + (lam * loss_per).sum()
            opts[0].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        else:  # inner, paper routing
            grp = model.groups()
            for prm in model.parameters():
                prm.grad = None
            # trunk: objective + diversity + inequalities. slack head: equalities only.
            loss_trunk = loss_main + (lam[m:] * loss_per[m:]).sum()
            loss_slack = (lam[:m] * loss_per[:m]).sum()
            accumulate_grad(loss_trunk, grp["trunk"])
            accumulate_grad(loss_slack, grp["slack"])
            torch.nn.utils.clip_grad_norm_(grp["trunk"], 1.0)
            torch.nn.utils.clip_grad_norm_(grp["slack"], 1.0)
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()

        if step % HIST_EVERY == 0:
            with torch.no_grad():
                history["step"].append(step)
                history["feasibility"].append(feasible_fraction(h, g))
                history["pair_dist_y"].append(pair_distance(y))

    final = evaluate(model, S, W, B, V, A, kink, amp, phi_gain)
    return final, history


# ---------------------------------------------------------------- certification

def certify(m, p, identity_a=False, amp=0.0, phi_gain=PHI_GAIN,
            problem_seed=0, s_hidden=32, n_points=256, steps=3000):
    """Directly optimize free (z, s) per sample: is the problem itself
    feasible? Reports residual quantiles; kills 'both methods die because the
    problem is infeasible' ambiguity."""
    torch.manual_seed(0)
    S, W, B, V, A, kink = build_problem(m, p, identity_a, problem_seed=problem_seed,
                                        s_hidden=s_hidden)
    z = torch.randn(n_points, Y_DIM, requires_grad=True)
    s = torch.randn(n_points, p, requires_grad=True)
    opt = torch.optim.Adam([z, s], lr=0.05)
    for _ in range(steps):
        y = S(torch.tanh(z))
        h, g = constraints(s, y, W, B, V, A, kink, amp, phi_gain)
        loss = (h ** 2).sum(dim=1).mean() + (torch.relu(g) ** 2).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        y = S(torch.tanh(z))
        h, g = constraints(s, y, W, B, V, A, kink, amp, phi_gain)
        worst = torch.maximum(h.abs().max(dim=1).values, torch.relu(g).max(dim=1).values)
        q = torch.quantile(worst, torch.tensor([0.5, 0.9, 1.0]))
        return {"m": m, "p": p, "feasible_frac": feasible_fraction(h, g),
                "worst_resid_q50": q[0].item(), "q90": q[1].item(), "q100": q[2].item()}


# ---------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "inner"])
    ap.add_argument("--m", type=int, required=True, help="number of slack equalities")
    ap.add_argument("--p", type=int, default=4, help="number of shared slack dofs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--certify", action="store_true")
    ap.add_argument("--lambda-dpp", type=float, default=LAMBDA_DPP)
    ap.add_argument("--identity-a", action="store_true",
                    help="dedicated slacks: A = identity (requires m == p)")
    ap.add_argument("--amp", type=float, default=0.0,
                    help="amplitude of the non-smooth kink phi term (std units; "
                         "residual floor ~ amp * 0.11 per the static pretest)")
    ap.add_argument("--phi-gain", type=float, default=PHI_GAIN,
                    help="tanh gain of the smooth base phi (2 = easy base)")
    ap.add_argument("--slack-hidden", type=int, default=128)
    ap.add_argument("--slack-lr", type=float, default=None,
                    help="inner only: slack-head optimizer lr (default LR)")
    ap.add_argument("--problem-seed", type=int, default=0,
                    help="redraw the whole frozen problem instance (rung repair)")
    ap.add_argument("--s-hidden", type=int, default=32,
                    help="hidden width of frozen S (caps effective y-manifold dim)")
    ap.add_argument("--y-dim", type=int, default=8,
                    help="latent dimension (new frozen problem; origin must be re-validated)")
    ap.add_argument("--tag", default="", help="appended to result filename")
    args = ap.parse_args()

    global Y_DIM
    Y_DIM = args.y_dim

    if args.certify:
        out = certify(args.m, args.p, args.identity_a, args.amp, args.phi_gain,
                      problem_seed=args.problem_seed, s_hidden=args.s_hidden)
        print(json.dumps(out, indent=2))
        return

    assert args.method, "--method required unless --certify"
    final, history = train(args.method, args.m, args.p, args.seed, args.steps,
                           lambda_dpp=args.lambda_dpp, identity_a=args.identity_a,
                           amp=args.amp, phi_gain=args.phi_gain,
                           slack_hidden=args.slack_hidden, slack_lr=args.slack_lr,
                           problem_seed=args.problem_seed, s_hidden=args.s_hidden)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out_dir,
                        f"{args.method}_m{args.m}_p{args.p}_seed{args.seed}{tag}.json")
    with open(path, "w") as fh:
        json.dump({"config": vars(args), "final": final, "history": history}, fh)
    print(f"wrote {path}")
    print(json.dumps({k: v for k, v in final.items() if k != "mean_abs_h"}, indent=2))


if __name__ == "__main__":
    main()
