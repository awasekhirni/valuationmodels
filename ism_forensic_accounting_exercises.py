"""
====================================================================
 FORENSIC ACCOUNTING ISM MODEL - EXERCISE SOLUTIONS (separate file)
====================================================================

# Author: <your name here>          # replace with your own attribution
# Copyright 2025 <your organisation>. All Rights Reserved.
#
# (ELI5)
# The learning module taught us to tidy a detective's corkboard into
# a pyramid (ISM) and to count each note's pushing and pulled power
# (MICMAC).  These solutions practise three real skills on that
# board: adding a new gadget to the board without breaking its rules,
# weighting the red strings by how much we trust them, and
# stress-testing the whole method on much bigger random boards.
#
# Purpose:
#   Complete, documented solutions to Exercises 1-3 of the learning
#   module "ism_forensic_accounting_learning_module.py":
#
#     Exercise 1 - Extend the model with a new forensic tool
#                  (AI transaction screening) and re-derive layers
#                  and MICMAC without breaking any invariant.
#     Exercise 2 - Weighted influence: replace hop-counting with the
#                  strongest-path confidence (product of expert
#                  strengths) via a Dijkstra-style search.
#     Exercise 3 - Synthetic stress test: reproducibility, layering
#                  invariants and timing on seeded random DAGs.
#
# Design principles
# -----------------
# - DRY - this file IMPORTS the pydantic foundation (Edge, Factor,
#   ForensicAccountingModel, DirectedGraph, the seeded generator, the
#   shared hierarchy drawing and the figure saver) from the learning
#   module instead of duplicating it.  Keep both files in the SAME
#   directory and the import just works (Python puts the script's own
#   directory on sys.path).
# - Dataclasses - each exercise is a `@dataclass` so it is trivially
#   instantiable with custom parameters and inspectable.
# - Verify before you report - every solution has a `verify()` method
#   with assertions (float comparisons use a 1e-9 tolerance), so a
#   printed number is always a checked number.
# - Determinism - the core model is deterministic; the only
#   randomness (Exercise 3) uses explicit seeds.  Timings are the one
#   machine-dependent output - expect the GROWTH TREND, not fixed
#   values.
#
# Datasets used (and their sources)
# ---------------------------------
# 1. The 19-factor forensic-accounting ISM reference model - the
#    expert-derived structural model supplied in the technical card
#    (Rahbari Karim Tehrani, Pourali & Samadi Largani, 2026,
#    DOI: 10.61838/msesj.276), encoded in code by
#    `build_reference_model()` (19 factors, 31 relationships).
#    No download is needed; the "dataset" IS the model.
# 2. Synthetic DAGs - generated locally by
#    `generate_synthetic_ism(n_factors, edge_probability, seed)`
#    with FIXED SEEDS (42, 43, 44), so every number in Exercise 3 is
#    reproducible bit-for-bit.
# 3. The Cookie-Shop toy model (in the learning module) - not used
#    here, but the same foundation classes serve it, the reference
#    model and the synthetic graphs alike.
#
# Installation environment (Linux/macOS recommended)
# --------------------------------------------------
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip3 install pydantic numpy pandas matplotlib
#   python3 ism_forensic_accounting_exercises.py
#
# Figures saved (exact file names)
# --------------------------------
#   fig_ex1.png - ISM pyramid before vs after adding the AI factor
#                 (the new factor is ringed in red).
#   fig_ex2.png - weighted influence: equality with drive power under
#                 default strengths, and its decay under variant
#                 (weakened) strengths.
#   fig_ex3.png - stress test: edges and runtime vs graph size on
#                 seeded synthetic DAGs.
#
# Dependencies: Python 3.10+, pydantic >= 2.0, numpy, pandas,
#               matplotlib (same stack as the learning module).
====================================================================
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Foundation - imported from the learning module (DRY: written once)
# ----------------------------------------------------------------------
from ism_forensic_accounting_learning_module import (
    DirectedGraph,
    Domain,
    Edge,
    Factor,
    FactorRole,
    ForensicAccountingModel,
    build_reference_model,
    draw_ism_hierarchy,
    generate_synthetic_ism,
    save_figure,
    section,
)

# Float tolerance for stochastic-free but floating-point comparisons.
TOLERANCE: float = 1e-9


# ======================================================================
# EXERCISE 1 - extend the reference model with a new forensic tool
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Add an AI transaction-screening tool to the 19-factor model and
    re-derive the ISM layers and MICMAC classification.

    Learning goal: the model is an EXECUTABLE specification.  Adding
    a factor means adding rows (Factor + Edges) and updating the
    declared size (`expected_factor_count=20`) - every rule (unique
    IDs, known endpoints, outcome sinks) keeps protecting you.

    Expected behaviour (deterministic):
      * the new factor lands on ISM level 2 (only IT sits below it);
      * no existing factor changes level - the pyramid is stable;
      * the new factor is classified as a MICMAC driver (high drive,
        low dependence), and the re-centred medians may re-classify
        one or two borderline factors - reported, not hidden.
    """

    new_factor_id: str = "ai_transaction_screening"

    # ------------------------------------------------------------------
    def build_extended_model(self) -> ForensicAccountingModel:
        """Return the reference model extended by the AI tool."""
        base = build_reference_model()
        ai = Factor(
            id=self.new_factor_id,
            name="AI transaction screening",
            domain=Domain.TECHNOLOGY_BEHAVIOR,
            role=FactorRole.DRIVER,
            description="Machine-learning screening that scores transactions "
                        "for fraud risk before humans investigate.",
        )
        extra_edges = [
            Edge(source="information_technology", target=self.new_factor_id,
                 rationale="AI screening runs on the organisation's IT infrastructure."),
            Edge(source=self.new_factor_id, target="data_analysis",
                 rationale="AI screening prioritises which transactions the "
                           "data-analysis team examines first."),
            Edge(source=self.new_factor_id, target="benford_analysis",
                 rationale="AI screening flags accounts whose digit "
                           "distributions merit a Benford test."),
            Edge(source=self.new_factor_id, target="fraud_detection",
                 rationale="AI screening directly raises fraud-detection rates."),
        ]
        return ForensicAccountingModel(
            factors=[*base.factors, ai],
            relationships=[*base.relationships, *extra_edges],
            # The published reference invariant is 19; an extension must
            # RE-DECLARE the expected size - this is the designed hook.
            expected_factor_count=20,
        )

    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """
        Build both models and return one row per factor with its ISM
        level and MICMAC category before and after the extension.
        """
        before = build_reference_model()
        after = self.build_extended_model()

        levels_before = before.layer_assignment()
        levels_after = after.layer_assignment()
        cats_before = {e.factor_id: e.category.value for e in before.micmac()}
        cats_after = {e.factor_id: e.category.value for e in after.micmac()}

        rows: List[Dict[str, object]] = []
        for fid in after.factor_ids():
            is_new = fid == self.new_factor_id
            rows.append({
                "factor": fid,
                "level_before": np.nan if is_new else levels_before[fid],
                "level_after": levels_after[fid],
                "level_shift": "NEW" if is_new else levels_after[fid] - levels_before[fid],
                "category_before": "-" if is_new else cats_before[fid],
                "category_after": cats_after[fid],
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def verify(self) -> None:
        """Assert the documented invariants of a healthy extension."""
        before = build_reference_model()
        after = self.build_extended_model()

        assert after.validate_invariants() == [], "extended model violates invariants"
        assert len(after.factors) == 20 and len(after.relationships) == 35

        assignment = after.layer_assignment()
        assert assignment[self.new_factor_id] == 2, \
            "the AI tool should sit on level 2 (only IT drives it)"
        # Every relationship must still climb the pyramid.
        assert all(assignment[r.source] < assignment[r.target]
                   for r in after.relationships), "edge-order invariant broken"
        # Outcomes must remain isolated on the final level.
        final_level = max(assignment.values())
        outcome_ids = {f.id for f in after.factors if f.role == FactorRole.OUTCOME}
        assert outcome_ids == {fid for fid, lvl in assignment.items()
                               if lvl == final_level}, "outcomes left the top level"
        # No existing factor may change level.
        for fid in before.factor_ids():
            assert assignment[fid] == before.layer_assignment()[fid], \
                f"unexpected level shift for {fid}"

        ai_entry = next(e for e in after.micmac()
                        if e.factor_id == self.new_factor_id)
        assert ai_entry.category.value == "driver", \
            "the AI tool should classify as a MICMAC driver"
        print(f"  PASS  extended model: 20 factors, 35 relationships, 0 violations")
        print(f"  PASS  new factor level = 2, drive = {ai_entry.drive}, "
              f"dependence = {ai_entry.dependence}, category = driver")

    # ------------------------------------------------------------------
    def plot(self, save_to: str = "fig_ex1.png") -> None:
        """Side-by-side ISM pyramids: before vs after the extension."""
        before = build_reference_model()
        after = self.build_extended_model()
        fig, axes = plt.subplots(1, 2, figsize=(19, 9))
        draw_ism_hierarchy(axes[0], before,
                           "Exercise 1 - BEFORE: reference model (19 factors)")
        draw_ism_hierarchy(axes[1], after,
                           "AFTER: + ai_transaction_screening (20 factors, ringed in red)",
                           highlight={self.new_factor_id})
        fig.tight_layout()
        save_figure(fig, save_to)


# ======================================================================
# EXERCISE 2 - weighted influence via strongest-path confidence
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Replace hop-counting (drive power) with a WEIGHTED measure of
    influence: the confidence of the strongest path between two
    factors, where a path's confidence is the PRODUCT of its edge
    strengths.  Maximising a product equals minimising the sum of
    ``-log(strength)`` - so a Dijkstra-style search solves it.

    Free test oracle: with the card's default strengths (all 1.0)
    every reachable pair has confidence exactly 1.0, so the weighted
    influence of every factor must EQUAL its drive power - checked to
    1e-9.  A variant with three deliberately weakened edges then
    shows how influence decays along the affected paths (and only
    along them).
    """

    # Three expert links we trust less (strength < 1.0).
    variant_strengths: Dict[Tuple[str, str], float] = field(default_factory=lambda: {
        ("cloud_based_tools", "data_analysis"): 0.5,
        ("data_analysis", "forensic_analysis"): 0.8,
        ("legal_documentation", "fraud_detection"): 0.6,
    })

    # ------------------------------------------------------------------
    @staticmethod
    def strongest_path_confidence(graph: DirectedGraph,
                                  source: str) -> Dict[str, float]:
        """
        Confidence of the strongest path from ``source`` to every
        reachable node (product of edge strengths along the path).

        Dijkstra on costs ``-log(strength)``: adding a link multiplies
        the confidence, which corresponds to ADDING log-costs - so the
        classic shortest-path machinery applies unchanged.  Edges with
        ``strength <= 0`` carry no influence and are skipped (log(0)
        is undefined); ties are broken deterministically by the heap.
        """
        adjacency: Dict[str, List[Edge]] = {n: [] for n in graph.nodes}
        for e in graph.edges:
            if e.strength > 0.0:
                adjacency[e.source].append(e)

        cost: Dict[str, float] = {source: 0.0}
        settled: Set[str] = set()
        heap: List[Tuple[float, str]] = [(0.0, source)]
        while heap:
            current_cost, node = heapq.heappop(heap)
            if node in settled:
                continue
            settled.add(node)
            for e in adjacency[node]:
                new_cost = current_cost - math.log(e.strength)
                if new_cost < cost.get(e.target, float("inf")):
                    cost[e.target] = new_cost
                    heapq.heappush(heap, (new_cost, e.target))

        # Confidence = exp(-accumulated log-cost); 1.0 == certain link chain.
        return {node: math.exp(-c) for node, c in cost.items() if node != source}

    # ------------------------------------------------------------------
    def weighted_influence(self, graph: DirectedGraph) -> Dict[str, float]:
        """Sum of strongest-path confidences over all reachable factors."""
        return {
            node: sum(self.strongest_path_confidence(graph, node).values())
            for node in graph.nodes
        }

    # ------------------------------------------------------------------
    def build_variant_graph(self) -> DirectedGraph:
        """Reference graph with the three weakened expert links applied."""
        model = build_reference_model()
        edges = [
            Edge(
                source=e.source,
                target=e.target,
                strength=self.variant_strengths.get((e.source, e.target), e.strength),
                rationale=e.rationale,
            )
            for e in model.relationships
        ]
        return DirectedGraph(nodes=model.factor_ids(), edges=edges)

    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """
        One row per factor: unweighted drive power, weighted influence
        under default strengths, and under the weakened variant.
        """
        model = build_reference_model()
        graph = model.graph()
        drive = graph.drive_power()
        influence_default = self.weighted_influence(graph)
        influence_variant = self.weighted_influence(self.build_variant_graph())

        rows: List[Dict[str, object]] = []
        for fid in model.factor_ids():
            rows.append({
                "factor": fid,
                "drive_power": drive[fid],
                "influence_default": round(influence_default[fid], 6),
                "influence_variant": round(influence_variant[fid], 6),
                "variant_loss": round(influence_default[fid] - influence_variant[fid], 6),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def verify(self) -> None:
        """Assert the mathematical properties the exercise teaches."""
        model = build_reference_model()
        graph = model.graph()
        drive = graph.drive_power()
        influence_default = self.weighted_influence(graph)
        influence_variant = self.weighted_influence(self.build_variant_graph())

        # Oracle: default strengths (all 1.0) -> influence == drive power.
        for fid, value in influence_default.items():
            assert abs(value - drive[fid]) < TOLERANCE, \
                f"{fid}: weighted influence should equal drive power by default"

        # Monotonicity: weakening links can never INCREASE influence.
        for fid, value in influence_variant.items():
            assert value <= influence_default[fid] + TOLERANCE, \
                f"{fid}: weakening edges raised influence (impossible)"

        # Path specificity (hand-derived expected values):
        # - IT routes through cloud->data_analysis and
        #   data_analysis->forensic_analysis: 11.0 -> 10.2.
        # - accounting_standards never uses the weakened links: stays 8.0.
        it = influence_variant["information_technology"]
        as_ = influence_variant["accounting_standards"]
        assert abs(it - 10.2) < TOLERANCE, f"IT variant influence expected 10.2, got {it}"
        assert abs(as_ - 8.0) < TOLERANCE, f"accounting_standards expected unchanged 8.0, got {as_}"

        print("  PASS  default strengths: influence == drive power for all 19 factors (tol 1e-9)")
        print(f"  PASS  variant: information_technology 11.0 -> {it:.1f}; "
              f"accounting_standards unchanged at {as_:.1f}")

    # ------------------------------------------------------------------
    def plot(self, df: pd.DataFrame, save_to: str = "fig_ex2.png") -> None:
        """Two panels: the equality oracle, then the variant decay."""
        model = build_reference_model()
        outcome_ids = {f.id for f in model.factors if f.role == FactorRole.OUTCOME}
        tools = df[~df["factor"].isin(outcome_ids)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))

        # (a) Equality oracle: influence == drive when all strengths are 1.0.
        lo, hi = 0, float(df[["drive_power", "influence_default"]].values.max())
        ax1.plot([lo, hi], [lo, hi], "--", color="0.4", label="y = x (perfect equality)")
        ax1.scatter(df["drive_power"], df["influence_default"], s=70,
                    color="steelblue", edgecolors="black", linewidths=0.7, zorder=3)
        for _, row in df.iterrows():
            ax1.annotate(row["factor"], (row["drive_power"], row["influence_default"]),
                         textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax1.set_xlabel("Drive power (unweighted reach count)")
        ax1.set_ylabel("Weighted influence (sum of strongest-path confidences)")
        ax1.set_title("(a) Default strengths: influence == drive power\n"
                      "(the free test oracle)", fontsize=11)
        ax1.legend(loc="lower right", fontsize=8)
        ax1.grid(True, alpha=0.3)

        # (b) Variant decay for the 15 tool factors (outcomes are all-zero).
        y = np.arange(len(tools))
        bar_h = 0.4
        ax2.barh(y - bar_h / 2, tools["influence_default"], bar_h,
                 color="steelblue", label="default strengths (all 1.0)")
        ax2.barh(y + bar_h / 2, tools["influence_variant"], bar_h,
                 color="seagreen", label="weakened variant (3 links < 1.0)")
        ax2.set_yticks(y)
        ax2.set_yticklabels(tools["factor"], fontsize=7.5)
        ax2.invert_yaxis()
        ax2.set_xlabel("Weighted influence")
        ax2.set_title("(b) Variant: weakened links reduce influence\n"
                      "only along the affected paths", fontsize=11)
        ax2.legend(loc="lower right", fontsize=8)
        ax2.grid(True, axis="x", alpha=0.3)

        fig.tight_layout()
        save_figure(fig, save_to)


# ======================================================================
# EXERCISE 3 - synthetic stress test (reproducibility, invariants, timing)
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Stress-test the foundation layer on seeded random DAGs.

    For every (size, seed) combination we check the three properties
    that make ISM analyses trustworthy:
      1. REPRODUCIBLE - the same seed rebuilds the identical graph;
      2. ORDERED      - after layering, every edge climbs the pyramid
                        (source level < target level);
      3. COMPLETE     - every node is placed in exactly one level.
    Timings are reported for layering and MICMAC - they are the only
    machine-dependent numbers here (tolerance: expect the growth
    TREND, not fixed values).
    """

    sizes: Tuple[int, ...] = (50, 100, 200)
    edge_probability: float = 0.2
    seeds: Tuple[int, ...] = (42, 43, 44)

    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """One row per (size, seed) with checks and timings."""
        rows: List[Dict[str, object]] = []
        for n in self.sizes:
            for seed in self.seeds:
                graph = generate_synthetic_ism(n, self.edge_probability, seed=seed)
                twin = generate_synthetic_ism(n, self.edge_probability, seed=seed)

                edge_key = lambda g: sorted((e.source, e.target) for e in g.edges)  # noqa: E731
                reproducible = edge_key(graph) == edge_key(twin)

                t0 = time.perf_counter()
                layers = graph.topological_layers()
                layer_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                graph.micmac()
                micmac_ms = (time.perf_counter() - t0) * 1000.0

                assignment = graph.layer_assignment()
                ordered = all(assignment[e.source] < assignment[e.target]
                              for e in graph.edges)
                complete = sum(len(layer) for layer in layers) == n

                rows.append({
                    "n_factors": n,
                    "seed": seed,
                    "n_edges": len(graph.edges),
                    "n_levels": len(layers),
                    "reproducible": reproducible,
                    "edges_climb": ordered,
                    "coverage_complete": complete,
                    "layer_ms": round(layer_ms, 1),
                    "micmac_ms": round(micmac_ms, 1),
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def verify(self, df: pd.DataFrame) -> None:
        """Assert properties 1-3 for every row; report the timing trend."""
        assert bool(df["reproducible"].all()), "same seed must rebuild identical graphs"
        assert bool(df["edges_climb"].all()), "layering must order every edge"
        assert bool(df["coverage_complete"].all()), "every node must be placed once"

        # Trend check (NOT exact values - timings depend on the machine):
        # mean total time should not DECREASE as size quadruples in scope.
        mean_total = df.assign(total=df["layer_ms"] + df["micmac_ms"]) \
                       .groupby("n_factors")["total"].mean()
        smaller, larger = float(mean_total.iloc[0]), float(mean_total.iloc[-1])
        assert larger >= smaller * 0.9, \
            "runtime should grow (or at least not shrink) with graph size"

        print(f"  PASS  reproducible / ordered / complete for all "
              f"{len(df)} synthetic graphs (seeds {self.seeds})")
        print(f"  PASS  mean total time grows with size: "
              f"{mean_total.iloc[0]:.1f} ms (n={self.sizes[0]}) -> "
              f"{mean_total.iloc[-1]:.1f} ms (n={self.sizes[-1]})")
        print(f"        levels per size: "
              f"{df.groupby('n_factors')['n_levels'].agg(['min', 'max']).to_dict('index')}")

    # ------------------------------------------------------------------
    def plot(self, df: pd.DataFrame, save_to: str = "fig_ex3.png") -> None:
        """Two panels: graph density and runtime vs size (mean over seeds)."""
        summary = df.groupby("n_factors").agg(
            edges=("n_edges", "mean"), layer_ms=("layer_ms", "mean"),
            micmac_ms=("micmac_ms", "mean"),
        ).reset_index()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.plot(summary["n_factors"], summary["edges"], marker="o",
                 color="steelblue", label=f"edges (p={self.edge_probability}, mean of 3 seeds)")
        for _, row in summary.iterrows():
            ax1.annotate(f"{row['edges']:.0f}", (row["n_factors"], row["edges"]),
                         textcoords="offset points", xytext=(0, 8), fontsize=9)
        ax1.set_xlabel("number of synthetic factors")
        ax1.set_ylabel("number of edges (mean)")
        ax1.set_title("(a) Stress test - graph density vs size", fontsize=11)
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2.plot(summary["n_factors"], summary["layer_ms"], marker="s",
                 color="steelblue", label="ISM layering")
        ax2.plot(summary["n_factors"], summary["micmac_ms"], marker="^",
                 color="seagreen", label="MICMAC classification")
        ax2.set_xlabel("number of synthetic factors")
        ax2.set_ylabel("runtime (ms, mean of 3 seeds)")
        ax2.set_title("(b) Stress test - runtime vs size\n"
                      "(machine-dependent: expect the trend, not fixed values)",
                      fontsize=11)
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        save_figure(fig, save_to)


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three exercise solutions with clear headers."""
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 40)

    # ---------------------------------------------------------------- 1
    section("EXERCISE 1 - extend the model with an AI screening tool")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    ex1.verify()
    changed = df1[(df1["category_before"] != df1["category_after"])]
    print("\nISM level / MICMAC category before vs after:")
    print(df1.to_string(index=False))
    if not changed.empty:
        print("\nMICMAC re-classifications caused by the re-centred medians:")
        print(changed.to_string(index=False))
    else:
        print("\nNo MICMAC re-classifications.")
    ex1.plot()

    # ---------------------------------------------------------------- 2
    section("EXERCISE 2 - weighted influence (strongest-path confidence)")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    ex2.verify()
    print("\nInfluence under default vs weakened strengths:")
    print(df2.to_string(index=False))
    ex2.plot(df2)

    # ---------------------------------------------------------------- 3
    section("EXERCISE 3 - synthetic stress test (reproducibility, invariants, timing)")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    ex3.verify(df3)
    print("\nStress-test results:")
    print(df3.to_string(index=False))
    ex3.plot(df3)

    section("DONE")
    print("Figures: fig_ex1.png, fig_ex2.png, fig_ex3.png")


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------
# Instructions to execute (keep this file NEXT TO the learning module):
#   python3 ism_forensic_accounting_exercises.py
#
# Recap of what was reused instead of re-implemented (DRY):
#   - pydantic foundation (Edge, Factor, ForensicAccountingModel,
#     DirectedGraph) and the card's 19-factor reference model;
#   - the seeded synthetic-DAG generator;
#   - draw_ism_hierarchy() and save_figure() for consistent figures.
# ----------------------------------------------------------------------
