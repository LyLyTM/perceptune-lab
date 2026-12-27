"""Print the 10 exact benchmark tables for perceptune-lab."""

import sys
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perceptune.model import (  # noqa: E402
    CANDIDATE_W,
    FEEDBACK_PAIRS,
    ORACLE_HV,
    PROGRAMS,
    PROXY_W,
    STRUCTURES,
    TRUE_W,
    _pair_winner,
    best_under_cap,
    decoupled,
    feedback_expected_hv,
    frontier,
    greedy_cost_budget,
    greedy_hv,
    hypervolume,
    kendall_tau,
    proxy_regret_census,
    random_expected_hv,
    round_robin,
    shapley_structures,
    structure_subset_hv,
)


def d(x):
    return f"{float(x):.4f}"


def main():
    print("== 1. Oracle frontier (true metric) vs proxy frontier ==")
    fr = frontier(PROGRAMS, TRUE_W)
    frp = frontier(PROGRAMS, PROXY_W)
    print(f"oracle HV {ORACLE_HV} = {d(ORACLE_HV)}  frontier points {len(fr)}/48")
    print("true frontier:", " ".join(p.name for p in fr))
    print("proxy frontier:", " ".join(p.name for p in frp))
    print(
        f"proxy frontier true HV {d(hypervolume(frp, TRUE_W))} "
        f"regret {d(ORACLE_HV - hypervolume(frp, TRUE_W))} "
        f"({d((ORACLE_HV - hypervolume(frp, TRUE_W)) / ORACLE_HV)} relative)"
    )
    tau, conc, disc = kendall_tau(TRUE_W, PROXY_W)
    print(f"Kendall tau proxy vs true {tau} = {d(tau)} ({conc} concordant, {disc} discordant)")
    for i, s in enumerate(STRUCTURES):
        pts = sum(1 for p in fr if p.structure == i)
        drop = ORACLE_HV - structure_subset_hv(set(range(6)) - {i})
        print(f"  {s[0]}: frontier points {pts}, leave-one-out HV loss {d(drop)}")

    print("\n== 2. Search strategies by evaluation budget (true HV) ==")
    print("budget random-E[HV] greedy-true greedy-proxy round-robin decoupled(j=3,top2)-true decoupled-proxy")
    for k in (4, 6, 8, 12, 16, 24):
        dec = d(hypervolume(decoupled(k, 3, 2, TRUE_W), TRUE_W)) if k >= 6 else "-"
        decp = d(hypervolume(decoupled(k, 3, 2, PROXY_W), TRUE_W)) if k >= 6 else "-"
        print(
            k,
            d(random_expected_hv(k)),
            d(hypervolume(greedy_hv(k, TRUE_W), TRUE_W)),
            d(hypervolume(greedy_hv(k, PROXY_W), TRUE_W)),
            d(hypervolume(round_robin(k, TRUE_W), TRUE_W)),
            dec,
            decp,
        )

    print("\n== 3. Decoupling census: probe parameter x structures kept (budget 12, true metric) ==")
    for j0 in range(8):
        row = [d(hypervolume(decoupled(12, j0, m, TRUE_W), TRUE_W)) for m in (1, 2, 3)]
        print(f"probe j={j0}: top1 {row[0]} top2 {row[1]} top3 {row[2]}")

    print("\n== 4. Exploration bonus for unevaluated structures (greedy, proxy metric) ==")
    for beta in (F(0), F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(1), F(2)):
        vals = [
            d(hypervolume(greedy_hv(k, PROXY_W, bonus=beta), TRUE_W))
            for k in (6, 8, 12)
        ]
        print(f"bonus {beta}: budget 6/8/12 true HV {' '.join(vals)}")

    print("\n== 5. Learning the metric from pairwise feedback (exact expectation) ==")
    print("pairs flip=0 flip=1/10 flip=1/4  (MAP weights; oracle", d(ORACLE_HV), ")")
    for n in (0, 2, 4, 6, 8, 10, 12):
        vals = [d(feedback_expected_hv(n, flip, "map")) for flip in (F(0), F(1, 10), F(1, 4))]
        print(n, " ".join(vals))
    for n in (4, 8, 12):
        print(
            f"posterior-choice n={n} flip=1/10:",
            d(feedback_expected_hv(n, F(1, 10), "posterior")),
        )

    print("\n== 6. Feedback pair informativeness (candidate disagreement) ==")
    for pair in FEEDBACK_PAIRS:
        votes = sum(_pair_winner(pair, w) for w in CANDIDATE_W)
        print(
            pair,
            f"candidates for {pair[1]}: {votes}/{len(CANDIDATE_W)}",
            "true winner",
            pair[_pair_winner(pair, TRUE_W)],
            "proxy winner",
            pair[_pair_winner(pair, PROXY_W)],
        )
    within = [
        sum(_pair_winner((f"{c}3", f"{c}7"), w) for w in CANDIDATE_W)
        for c in "ABCDEF"
    ]
    print("within-structure pairs (j=3 vs j=7) candidate votes for j=7:", within)

    print("\n== 7. Proxy regret census over true-weight simplex (step 1/10) ==")
    rows = proxy_regret_census(10)
    zero = sum(1 for _w, r, _o in rows if r == 0)
    mean_rel = sum(r / o for _w, r, o in rows) / len(rows)
    worst = max(rows, key=lambda x: x[1] / x[2])
    print(
        f"{len(rows)} weight triples, zero regret {zero}, "
        f"mean relative regret {d(mean_rel)}, worst {worst[0]} {d(worst[1] / worst[2])}"
    )

    print("\n== 8. Structure subsets and Shapley values ==")
    for m in range(7):
        best = (
            max(combinations(range(6), m), key=lambda s: structure_subset_hv(set(s)))
            if m
            else ()
        )
        print(
            f"best {m}-structure subset {[STRUCTURES[i][0].split()[0] for i in best]} "
            f"HV {d(structure_subset_hv(set(best)))}"
        )
    shap = shapley_structures()
    for s, v in zip(STRUCTURES, shap):
        print(f"  Shapley {s[0]}: {d(v)}")
    print(f"  Shapley sum {d(sum(shap))} (oracle {d(ORACLE_HV)})")

    print("\n== 9. Best program under a latency cap: true pick vs proxy pick ==")
    for cap in (3, 4, 5, 6, 8, 10, 12, 20):
        bt = best_under_cap(F(cap), TRUE_W)
        bp = best_under_cap(F(cap), PROXY_W)
        print(
            f"cap {cap}: true {bt.name} q={d(bt.quality(TRUE_W))} | "
            f"proxy {bp.name} q={d(bp.quality(TRUE_W))} regret {d(bt.quality(TRUE_W) - bp.quality(TRUE_W))}"
        )

    print("\n== 10. Compile-cost budgets: greedy gain vs gain/cost (true metric) ==")
    for cb in (8, 12, 16, 24, 32):
        for per_cost in (False, True):
            sel, spent = greedy_cost_budget(F(cb), TRUE_W, per_cost=per_cost)
            print(
                f"cost budget {cb} per_cost={per_cost}: evals {len(sel)} spent {spent} "
                f"true HV {d(hypervolume(sel, TRUE_W))} picks {' '.join(p.name for p in sel)}"
            )


if __name__ == "__main__":
    main()
