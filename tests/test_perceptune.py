import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perceptune.model import (  # noqa: E402
    CANDIDATE_W,
    FEEDBACK_PAIRS,
    ORACLE_HV,
    PROGRAMS,
    PROXY_W,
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


def close(case, value, expected, places=4):
    case.assertAlmostEqual(float(value), expected, places=places)


class FrontierTests(unittest.TestCase):
    def test_space_size(self):
        self.assertEqual(len(PROGRAMS), 48)

    def test_oracle_hv_exact(self):
        self.assertEqual(ORACLE_HV, F(2544376577, 222768000))

    def test_true_frontier_members(self):
        names = [p.name for p in frontier(PROGRAMS, TRUE_W)]
        self.assertEqual(
            names,
            "A0 A1 A2 A3 A4 A5 A6 A7 C7 B5 B6 B7 D5 D6 D7 F7".split(),
        )

    def test_proxy_frontier_misses_tail(self):
        names = [p.name for p in frontier(PROGRAMS, PROXY_W)]
        self.assertEqual(names, "A0 A1 A2 A3 A4 A5 A6 A7 B4 B5 B6 B7".split())
        close(self, hypervolume(frontier(PROGRAMS, PROXY_W), TRUE_W), 10.6709)
        close(self, ORACLE_HV - hypervolume(frontier(PROGRAMS, PROXY_W), TRUE_W), 0.7508)

    def test_kendall_tau(self):
        tau, conc, disc = kendall_tau(TRUE_W, PROXY_W)
        self.assertEqual(tau, F(79, 94))
        self.assertEqual((conc, disc), (1038, 90))

    def test_e_never_on_frontier_but_shapley_positive(self):
        self.assertFalse(any(p.structure == 4 for p in frontier(PROGRAMS, TRUE_W)))
        close(self, ORACLE_HV - structure_subset_hv({0, 1, 2, 3, 5}), 0.0)
        close(self, shapley_structures()[4], 1.6207)

    def test_shapley_sums_to_oracle(self):
        self.assertEqual(sum(shapley_structures()), ORACLE_HV)

    def test_best_subsets(self):
        close(self, structure_subset_hv({1}), 10.0163)
        close(self, structure_subset_hv({0, 3}), 11.1250)
        close(self, structure_subset_hv({0, 1, 5}), 11.3475)


class SearchTests(unittest.TestCase):
    def test_greedy_true_beats_random(self):
        close(self, random_expected_hv(8), 8.7517)
        close(self, hypervolume(greedy_hv(8, TRUE_W), TRUE_W), 11.2715)
        close(self, hypervolume(greedy_hv(4, TRUE_W), TRUE_W), 10.8838)

    def test_greedy_proxy_saturates_at_metric_ceiling(self):
        for k in (12, 16, 24):
            close(self, hypervolume(greedy_hv(k, PROXY_W), TRUE_W), 10.6709)

    def test_greedy_true_reaches_oracle_at_16(self):
        self.assertEqual(hypervolume(greedy_hv(16, TRUE_W), TRUE_W), ORACLE_HV)

    def test_round_robin_beats_decoupled_top2(self):
        close(self, hypervolume(round_robin(12, TRUE_W), TRUE_W), 11.0503)
        close(self, hypervolume(decoupled(12, 3, 2, TRUE_W), TRUE_W), 10.5674)

    def test_decoupled_probe_parameter_matters(self):
        close(self, hypervolume(decoupled(12, 0, 1, TRUE_W), TRUE_W), 7.3764)
        close(self, hypervolume(decoupled(12, 2, 2, TRUE_W), TRUE_W), 10.8881)
        close(self, hypervolume(decoupled(12, 0, 3, TRUE_W), TRUE_W), 10.4488)

    def test_exploration_bonus_hurts_under_proxy(self):
        base = hypervolume(greedy_hv(8, PROXY_W, bonus=F(0)), TRUE_W)
        boosted = hypervolume(greedy_hv(8, PROXY_W, bonus=F(1, 4)), TRUE_W)
        close(self, base, 10.6163)
        close(self, boosted, 10.3780)
        self.assertLess(boosted, base)

    def test_compile_cost_per_cost_only_wins_at_12(self):
        sel, _ = greedy_cost_budget(F(12), TRUE_W, per_cost=False)
        sel_pc, _ = greedy_cost_budget(F(12), TRUE_W, per_cost=True)
        self.assertGreater(hypervolume(sel_pc, TRUE_W), hypervolume(sel, TRUE_W))
        sel, _ = greedy_cost_budget(F(24), TRUE_W, per_cost=False)
        sel_pc, _ = greedy_cost_budget(F(24), TRUE_W, per_cost=True)
        self.assertLess(hypervolume(sel_pc, TRUE_W), hypervolume(sel, TRUE_W))


class MetricTests(unittest.TestCase):
    def test_proxy_census(self):
        rows = proxy_regret_census(10)
        self.assertEqual(len(rows), 66)
        self.assertEqual(sum(1 for _w, r, _o in rows if r == 0), 3)
        worst = max(rows, key=lambda x: x[1] / x[2])
        self.assertEqual(worst[0], (F(0), F(3, 5), F(2, 5)))
        close(self, worst[1] / worst[2], 0.2994)

    def test_latency_cap_regret_concentrated_in_tail(self):
        for cap in (3, 4, 5, 8, 10):
            self.assertEqual(
                best_under_cap(F(cap), TRUE_W).name,
                best_under_cap(F(cap), PROXY_W).name,
            )
        bt = best_under_cap(F(20), TRUE_W)
        bp = best_under_cap(F(20), PROXY_W)
        self.assertEqual((bt.name, bp.name), ("F7", "B7"))
        close(self, bt.quality(TRUE_W) - bp.quality(TRUE_W), 0.0851)

    def test_within_structure_pairs_uninformative(self):
        for c in "ABCDEF":
            votes = {_pair_winner((f"{c}3", f"{c}7"), w) for w in CANDIDATE_W}
            self.assertEqual(votes, {1})

    def test_feedback_pairs_disagree(self):
        splits = [
            sum(_pair_winner(pair, w) for w in CANDIDATE_W)
            for pair in FEEDBACK_PAIRS
        ]
        self.assertIn(14, splits)  # maximally informative split exists
        self.assertTrue(all(0 < s < len(CANDIDATE_W) for s in splits))

    def test_feedback_noiseless_recovers_oracle_at_4_pairs(self):
        self.assertEqual(feedback_expected_hv(4, F(0), "map"), ORACLE_HV)
        close(self, feedback_expected_hv(2, F(0), "map"), 11.2526)

    def test_feedback_noisy_cuts_regret(self):
        close(self, feedback_expected_hv(4, F(1, 10), "map"), 11.3739)
        close(self, feedback_expected_hv(8, F(1, 10), "map"), 11.3990)

    def test_posterior_choice_beats_map_at_4_pairs(self):
        post = feedback_expected_hv(4, F(1, 10), "posterior")
        mapv = feedback_expected_hv(4, F(1, 10), "map")
        close(self, post, 11.4169)
        self.assertGreater(post, mapv)

    def test_zero_feedback_is_proxy(self):
        close(
            self,
            feedback_expected_hv(0, F(1, 10), "map"),
            float(hypervolume(frontier(PROGRAMS, PROXY_W), TRUE_W)),
        )


if __name__ == "__main__":
    unittest.main()
