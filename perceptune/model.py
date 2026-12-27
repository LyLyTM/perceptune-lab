"""Exact (Fraction) simulation of perception-guided graphics program search.

Inspired by PercepTune (Chen et al., arXiv:2612.40376): search over program
structures and parameters along a latency-quality Pareto frontier, prioritize
regions with large expected improvement, and learn a perceptual quality metric
from limited human feedback.  Only the abstract was read; nothing here
reproduces the paper's system or user study.  Every parameter below is
self-formalized and stated in code.

Model
-----
6 program structures x 8 parameter settings = 48 programs.  Each program has
an exact latency and three quality features (sharpness, temporal stability,
alias-free).  Feature f of structure i at parameter j is

    ceiling[i][f] * (1/10 + 9/10 * rate[i]*j / (1 + rate[i]*j))

so parameters saturate toward a per-structure ceiling.  True perceptual
quality is a hidden weighted sum of features; a proxy metric (PSNR-like)
over-weights sharpness.  Search strategies are compared by the exact
hypervolume of the frontier they return under the *true* metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, factorial

F = Fraction

# name, base latency, latency slope per parameter step,
# feature ceilings (sharpness, stability, alias-free), saturation rate,
# one-off compile cost of first evaluating the structure
STRUCTURES = [
    ("A raster-lite", F(2), F(1, 2), (F(9, 10), F(3, 5), F(1, 2)), F(1, 2), F(1)),
    ("B sharp-heavy", F(3), F(3, 4), (F(1), F(1, 2), F(3, 5)), F(2, 3), F(2)),
    ("C temporal-stable", F(4), F(1, 4), (F(4, 5), F(9, 10), F(7, 10)), F(1, 3), F(2)),
    ("D balanced-hi", F(8), F(1, 2), (F(19, 20), F(4, 5), F(9, 10)), F(1, 2), F(4)),
    ("E fast-saturate", F(4), F(1), (F(17, 20), F(7, 10), F(2, 5)), F(2, 3), F(1)),
    ("F reference-slow", F(10), F(1, 3), (F(1), F(1), F(1)), F(1, 3), F(6)),
]
N_PARAMS = 8
TRUE_W = (F(1, 2), F(1, 3), F(1, 6))
PROXY_W = (F(4, 5), F(1, 10), F(1, 10))
REF_LAT = F(20)
REF_Q = F(0)


_QUALITY_CACHE = {}


@dataclass(frozen=True)
class Program:
    structure: int
    param: int
    latency: Fraction
    features: tuple

    @property
    def name(self) -> str:
        return f"{STRUCTURES[self.structure][0].split()[0]}{self.param}"

    def quality(self, weights) -> Fraction:
        key = (self.structure, self.param, weights)
        if key not in _QUALITY_CACHE:
            _QUALITY_CACHE[key] = sum(
                w * x for w, x in zip(weights, self.features)
            )
        return _QUALITY_CACHE[key]


def _build_programs():
    progs = []
    for i, (_name, base, slope, ceilings, rate, _compile) in enumerate(STRUCTURES):
        for j in range(N_PARAMS):
            t = F(j)
            factor = F(1, 10) + F(9, 10) * (rate * t) / (1 + rate * t)
            progs.append(
                Program(i, j, base + slope * j, tuple(c * factor for c in ceilings))
            )
    return tuple(progs)


PROGRAMS = _build_programs()
BY_NAME = {p.name: p for p in PROGRAMS}


def frontier(programs, weights=TRUE_W):
    """Pareto frontier: minimize latency, maximize quality(weights)."""
    pts = sorted(programs, key=lambda p: (p.latency, -p.quality(weights)))
    keep = []
    best_q = None
    i = 0
    while i < len(pts):
        j = i
        while j < len(pts) and pts[j].latency == pts[i].latency:
            j += 1
        group = pts[i:j]
        group_max = group[0].quality(weights)
        if best_q is None or group_max > best_q:
            keep.extend(p for p in group if p.quality(weights) == group_max)
            best_q = group_max
        i = j
    return keep


_HV_CACHE = {}


def hypervolume(programs, weights=TRUE_W, ref_lat=REF_LAT, ref_q=REF_Q):
    """Exact dominated hypervolume w.r.t. (ref_lat, ref_q).

    Region: latency in [p.latency, ref_lat], quality in [ref_q, q(p)] for
    some selected p.  Computed as a staircase over the frontier.
    """
    key = (tuple(sorted(p.name for p in programs)), weights, ref_lat, ref_q)
    if key in _HV_CACHE:
        return _HV_CACHE[key]
    fr = [p for p in frontier(programs, weights) if p.latency < ref_lat]
    area = F(0)
    for k, p in enumerate(fr):
        next_lat = fr[k + 1].latency if k + 1 < len(fr) else ref_lat
        area += (next_lat - p.latency) * (p.quality(weights) - ref_q)
    _HV_CACHE[key] = area
    return area


ORACLE_HV = hypervolume(PROGRAMS, TRUE_W)


def greedy_hv(budget, weights=TRUE_W, bonus=F(0), pool=PROGRAMS, preselected=()):
    """Greedily add the program maximizing hypervolume(weights) gain.

    ``bonus`` is added to the score of a program whose structure has not
    been evaluated yet (an exploration / expected-improvement prior).
    """
    selected = list(preselected)
    rest = [p for p in pool if p not in selected]
    while len(selected) < budget and rest:
        seen = {p.structure for p in selected}
        base = hypervolume(selected, weights)
        best = max(
            rest,
            key=lambda p: (
                hypervolume(selected + [p], weights) - base
                + (bonus if p.structure not in seen else F(0)),
                -p.latency,
                -p.structure,
                -p.param,
            ),
        )
        selected.append(best)
        rest.remove(best)
    return selected


def random_expected_hv(k, weights=TRUE_W):
    """Exact expected true hypervolume of k programs drawn uniformly.

    Linearity over elementary grid cells: a cell is covered iff at least
    one drawn program dominates it.
    """
    n = len(PROGRAMS)
    lats = sorted({p.latency for p in PROGRAMS})
    quals = sorted({p.quality(weights) for p in PROGRAMS})
    bounds = lats + [REF_LAT]
    total = F(0)
    for a, lat in enumerate(lats):
        width = bounds[a + 1] - lat
        for b in range(len(quals) - 1):
            m = sum(
                1
                for p in PROGRAMS
                if p.latency <= lat and p.quality(weights) >= quals[b + 1]
            )
            if m:
                miss = F(comb(n - m, k), comb(n, k)) if n - m >= k else F(0)
                total += width * (quals[b + 1] - quals[b]) * (1 - miss)
    return total


def decoupled(budget, probe_param, top_m, weights=TRUE_W):
    """Structure-first decoupling: probe every structure at one parameter,
    keep the top_m structures by probed quality, then greedy-fill the
    remaining budget inside them.  Probes count against the budget."""
    probes = [p for p in PROGRAMS if p.param == probe_param]
    ranked = sorted(probes, key=lambda p: (-p.quality(weights), p.structure))
    keep = {p.structure for p in ranked[:top_m]}
    pool = [p for p in PROGRAMS if p.structure in keep]
    return greedy_hv(budget, weights, pool=pool, preselected=probes)


def round_robin(budget, weights=TRUE_W):
    """Cycle through structures; each visit takes that structure's best
    marginal-hypervolume parameter."""
    selected = []
    rest = list(PROGRAMS)
    order = list(range(len(STRUCTURES)))
    while len(selected) < budget and rest:
        for s in order:
            if len(selected) >= budget:
                break
            cand = [p for p in rest if p.structure == s]
            if not cand:
                continue
            base = hypervolume(selected, weights)
            best = max(
                cand,
                key=lambda p: (hypervolume(selected + [p], weights) - base, -p.latency),
            )
            selected.append(best)
            rest.remove(best)
    return selected


def kendall_tau(weights_a, weights_b):
    """Kendall tau between the two quality rankings of all 48 programs."""
    concordant = discordant = 0
    for p, q in combinations(PROGRAMS, 2):
        da = p.quality(weights_a) - q.quality(weights_a)
        db = p.quality(weights_b) - q.quality(weights_b)
        if da == 0 or db == 0:
            continue
        if (da > 0) == (db > 0):
            concordant += 1
        else:
            discordant += 1
    return F(concordant - discordant, concordant + discordant), concordant, discordant


def structure_subset_hv(subset):
    return hypervolume([p for p in PROGRAMS if p.structure in subset], TRUE_W)


def shapley_structures():
    """Exact Shapley value of each structure for oracle hypervolume."""
    n = len(STRUCTURES)
    values = []
    for i in range(n):
        total = F(0)
        others = [j for j in range(n) if j != i]
        for r in range(n):
            for subset in combinations(others, r):
                s = set(subset)
                # Shapley weight: r! (n-r-1)! / n!
                weight = F(factorial(r) * factorial(n - r - 1), factorial(n))
                total += weight * (structure_subset_hv(s | {i}) - structure_subset_hv(s))
        values.append(total)
    return values


def weight_grid(step_denominator):
    """All weight triples on the simplex with the given denominator."""
    d = step_denominator
    return [
        (F(a, d), F(b, d), F(d - a - b, d))
        for a in range(d + 1)
        for b in range(d + 1 - a)
    ]


def proxy_regret_census(step_denominator=10):
    """For each candidate true weight on a grid: true-HV regret of returning
    the proxy frontier instead of the true frontier."""
    proxy_frontier = frontier(PROGRAMS, PROXY_W)
    rows = []
    for w in weight_grid(step_denominator):
        oracle = hypervolume(PROGRAMS, w)
        got = hypervolume(proxy_frontier, w)
        rows.append((w, oracle - got, oracle))
    return rows


# --- learning the metric from pairwise human feedback ---------------------

# Candidate perceptual weights: simplex grid with denominator 6 (28 points,
# includes the true weights (3/6, 2/6, 1/6)).
CANDIDATE_W = weight_grid(6)

# Cross-structure near-frontier pairs where candidates disagree.  Within a
# structure every candidate agrees (higher parameter dominates all features),
# so such pairs carry no information about the weights.
FEEDBACK_PAIRS = [
    ("B7", "D7"),
    ("B6", "D6"),
    ("A7", "C7"),
    ("B7", "C7"),
    ("D7", "F7"),
    ("B5", "D5"),
    ("A7", "B4"),
    ("C7", "D5"),
    ("B6", "F6"),
    ("A6", "C6"),
    ("D6", "F7"),
    ("B4", "C7"),
]


def _pair_winner(pair, weights):
    p, q = BY_NAME[pair[0]], BY_NAME[pair[1]]
    return 0 if p.quality(weights) >= q.quality(weights) else 1


def feedback_expected_hv(n_pairs, flip, mode="map"):
    """Exact expected true HV after n_pairs noisy pairwise comparisons.

    The human picks the truly better program with probability 1-flip.
    All 2^n outcome sequences are enumerated exactly.  mode='map' returns
    the frontier under the posterior-mode candidate weights (ties broken
    toward the proxy); mode='posterior' returns the frontier maximizing
    posterior-expected hypervolume over candidate weights.
    """
    pairs = FEEDBACK_PAIRS[:n_pairs]
    true_winners = [_pair_winner(pair, TRUE_W) for pair in pairs]
    cand_winners = [[_pair_winner(pair, w) for pair in pairs] for w in CANDIDATE_W]
    # Precompute true HV of each candidate's frontier.
    cand_frontiers = [frontier(PROGRAMS, w) for w in CANDIDATE_W]
    cand_frontier_hv = [hypervolume(fr, TRUE_W) for fr in cand_frontiers]
    # hv_matrix[i][j]: HV of candidate i's frontier scored under candidate j.
    hv_matrix = [
        [hypervolume(fr, w) for w in CANDIDATE_W] for fr in cand_frontiers
    ]
    total = F(0)
    for mask in range(1 << n_pairs):
        outcomes = [(mask >> k) & 1 for k in range(n_pairs)]
        agree_true = sum(1 for k in range(n_pairs) if outcomes[k] == true_winners[k])
        prob = (1 - flip) ** agree_true * flip ** (n_pairs - agree_true)
        if prob == 0:
            continue
        posterior = []
        for ci in range(len(CANDIDATE_W)):
            agree = sum(
                1 for k in range(n_pairs) if outcomes[k] == cand_winners[ci][k]
            )
            posterior.append((1 - flip) ** agree * flip ** (n_pairs - agree))
        if mode == "map":
            best = max(
                range(len(CANDIDATE_W)),
                key=lambda ci: (
                    posterior[ci],
                    -sum(abs(CANDIDATE_W[ci][t] - PROXY_W[t]) for t in range(3)),
                ),
            )
            total += prob * cand_frontier_hv[best]
        else:  # posterior-expected HV choice among candidate frontiers
            z = sum(posterior)
            best = max(
                range(len(CANDIDATE_W)),
                key=lambda ci: sum(
                    posterior[cj] * hv_matrix[ci][cj]
                    for cj in range(len(CANDIDATE_W))
                )
                / z,
            )
            total += prob * cand_frontier_hv[best]
    return total


def best_under_cap(cap, weights):
    cand = [p for p in PROGRAMS if p.latency <= cap]
    return max(cand, key=lambda p: (p.quality(weights), -p.latency)) if cand else None


def greedy_cost_budget(cost_budget, weights=TRUE_W, per_cost=False):
    """Greedy HV where first evaluating a structure pays its compile cost
    and every evaluation costs 1.  per_cost ranks by gain/cost."""
    selected = []
    rest = list(PROGRAMS)
    spent = F(0)
    while rest:
        seen = {p.structure for p in selected}
        base = hypervolume(selected, weights)

        def cost(p):
            return F(1) + (F(0) if p.structure in seen else STRUCTURES[p.structure][5])

        affordable = [p for p in rest if spent + cost(p) <= cost_budget]
        if not affordable:
            break

        def score(p):
            gain = hypervolume(selected + [p], weights) - base
            return gain / cost(p) if per_cost else gain

        best = max(affordable, key=lambda p: (score(p), -p.latency))
        if hypervolume(selected + [best], weights) == base and selected:
            # still allow zero-gain picks only if nothing better exists
            if all(hypervolume(selected + [p], weights) == base for p in affordable):
                break
        selected.append(best)
        rest.remove(best)
        spent += cost(best)
    return selected, spent
