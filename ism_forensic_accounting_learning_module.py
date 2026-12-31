"""
====================================================================
 FORENSIC ACCOUNTING ISM MODEL - LEARNING MODULE (single-file code)
====================================================================

# Author: <your name here>          # replace with your own attribution
# Copyright 2025 <your organisation>. All Rights Reserved.
#
# (ELI5)
# Imagine a detective's corkboard covered in photos and sticky notes,
# joined by pieces of red string. Some notes are TOOLS the detective
# owns (a magnifying glass, a law book, a computer); others are GOALS
# ("catch the thief", "stop thefts from happening"). Each red string
# says "this thing helps that thing". Interpretive Structural
# Modeling (ISM) is a way of tidying the corkboard: keep pulling out
# the notes that nothing else pushes on, pin them at the bottom, and
# stack everything they affect above them, floor by floor, until you
# get a pyramid that shows which tools make which goals happen.
# MICMAC then counts, for every note, how many strings push OUT of it
# (its "pushing power", or drive) and how many push INTO it (its
# "pulled power", or dependence), so you can tell the engines from
# the passengers.
#
# Purpose:
#   Educational, runnable implementation of the 19-factor forensic-
#   accounting ISM model supplied in the technical card:
#     - a pydantic foundation layer (Edge, Factor, DirectedGraph)
#       that implements every graph algorithm ONCE (DRY);
#     - the domain model (ForensicAccountingModel) with validation
#       rules: exactly 19 reference factors, unique IDs, valid
#       relationship endpoints, and outcome factors that must be
#       sinks (they cause nothing);
#     - driver-first ISM layering, MICMAC-style classification,
#       edge-case/failure scenarios, an ELI5 narrated walkthrough
#       with toy data, and step-by-step matplotlib figures.
#
# Source of truth (technical card):
#   Rahbari Karim Tehrani, M. R., Pourali, M. R., & Samadi Largani,
#   M. (2026). *Proposing a Model of Forensic Accounting Tools to
#   Reduce Financial Crimes*. DOI: 10.61838/msesj.276
#   The 19 factors, 4 domains, factor roles, and 31 relationships are
#   transcribed from the card; the card is the source of truth.
#
# Design principles
# -----------------
# - DRY - one generic, pydantic-validated `DirectedGraph` supplies
#   adjacency, reachability, layering, and MICMAC for BOTH the
#   reference model and any synthetic model; the domain model simply
#   delegates to it. Plotting helpers and the figure saver are shared
#   with the exercises file.
# - Pydantic for foundations - `Edge` and `Factor` are frozen value
#   objects; structural rules (non-empty IDs, no self-loops, weight
#   bounds, known endpoints) are enforced at construction time.
# - Hard vs soft validation - pydantic raises immediately for
#   malformed *inputs*; `validate_invariants()` is a soft checker for
#   *semantic* rules (factor count, outcome-sink constraint) that
#   must also survive later list mutation - see EdgeCaseSuite.
# - Dataclasses - lightweight result records (ISMLayer, MICMACEntry,
#   CheckResult) are `@dataclass(frozen=True)` so they are trivially
#   instantiable, inspectable, and hashable.
# - Reproducibility - no global randomness is *needed* (the core is
#   deterministic); the synthetic-DAG generator takes an explicit
#   seed. Fixed seeds are set for symmetry with the curriculum.
#
# Installation environment (Linux/macOS recommended)
# --------------------------------------------------
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip3 install pydantic numpy pandas matplotlib
#   python3 ism_forensic_accounting_learning_module.py
#
#   Optional environment variables:
#     ISM_FIGURE_DIR  - directory for figures (default: current dir)
#     ISM_NO_SHOW     - set to any value to skip plt.show() (headless)
#
# Figures saved (exact file names)
# --------------------------------
#   fig_1_input_graph.png      - (a) the example input: 19 factors
#                                and 31 relationships, coloured by
#                                domain.
#   fig_2_processing_steps.png - (b) the processing steps: adjacency
#                                matrix, transitive reachability
#                                matrix, and the ISM peeling counts.
#   fig_3_ism_hierarchy.png    - (c) resulting outcome: the
#                                driver-first ISM pyramid.
#   fig_4_micmac.png           - (c) resulting outcome: MICMAC
#                                drive-vs-dependence quadrants.
#
# Dependencies (all justified; Python 3.10+)
# -------------------------------------------
#   pydantic >= 2.0  - runtime-validated model foundations (v1 has a
#                      different API and will NOT work with this file)
#   numpy            - adjacency/reachability matrices, plot layouts
#   pandas           - tidy result tables for the console
#   matplotlib       - all figures
#   (scikit-learn is NOT required: this lesson models *structure*,
#   not statistics, so no machine-learning library is needed.)
#
# Usage
# -----
#   python3 ism_forensic_accounting_learning_module.py
#   Runs: happy path -> expected-outcome verification -> 11 edge
#   cases -> ELI5 toy walkthrough -> 4 figures -> reproducibility
#   demo. Exit code is non-zero if any built-in assertion fails.
====================================================================
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import os
import random
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

# ----------------------------------------------------------------------
# Reproducibility: fixed seeds (module core is deterministic anyway;
# the synthetic generator uses an explicit local RNG, never global state)
# ----------------------------------------------------------------------
SEED: int = 42
random.seed(SEED)
np.random.seed(SEED)

# Directory where figures are written (overridable for headless runs).
FIGURE_DIR: Path = Path(os.environ.get("ISM_FIGURE_DIR", "."))

# Citation of the technical card (kept verbatim from the card).
CARD_CITATION: str = (
    "Rahbari Karim Tehrani, Pourali & Samadi Largani (2026), "
    "DOI: 10.61838/msesj.276"
)

# Consistent, colour-blind-friendly domain colours used in all figures.
DOMAIN_COLORS: Dict[str, str] = {
    "accounting": "#4C72B0",           # blue
    "legal": "#DD8452",                # orange
    "technology_behavior": "#55A868",  # green
    "outcome": "#C44E52",              # red
}

# MICMAC quadrant colours used in all figures.
CATEGORY_COLORS: Dict[str, str] = {
    "driver": "#D62728",      # red     - pushes the system
    "linkage": "#FF7F0E",     # orange  - both pushes and is pushed
    "dependent": "#2CA02C",   # green   - is pushed by the system
    "autonomous": "#7F7F7F",  # grey    - mostly disconnected
}


# ======================================================================
# EXCEPTIONS
# ======================================================================

class ModelCycleError(ValueError):
    """
    Raised when ISM layering cannot proceed because the graph contains
    a directed cycle.

    (ELI5) A cycle means "A helps B, B helps C, and C helps A" - like
    a dog chasing its own tail. You cannot stack the three notes into
    a pyramid because none of them is a true starting point, so the
    peeling rule gets stuck and we report the problem instead of
    guessing.
    """


# ======================================================================
# ENUMS - typed domains, roles, and MICMAC categories from the card
# ======================================================================

class Domain(str, Enum):
    """The four factor domains of the technical card.

    (ELI5) Every note on the detective board belongs to one drawer:
    the "number-checking" drawer, the "law" drawer, the "gadgets and
    people" drawer, or the "goals" drawer.
    """
    ACCOUNTING = "accounting"
    LEGAL = "legal"
    TECHNOLOGY_BEHAVIOR = "technology_behavior"
    OUTCOME = "outcome"


class FactorRole(str, Enum):
    """Expert-assigned role of a factor (driver / process / outcome).

    (EL5)  A *driver* is an engine (it starts things), a *process* is
    a step in the middle, an *outcome* is a goal picture.
    """
    DRIVER = "driver"
    PROCESS = "process"
    OUTCOME = "outcome"


class MICMACCategory(str, Enum):
    """The four MICMAC quadrants.

    (ELI5) Compare a note's pushing power with the median board and
    its pulled power with the median board: strong-push + weak-pulled
    = DRIVER (engine); strong + strong = LINKAGE (bridge); weak-push
    + strong-pulled = DEPENDENT (result); weak + weak = AUTONOMOUS
    (lone wolf).
    """
    DRIVER = "driver"
    LINKAGE = "linkage"
    DEPENDENT = "dependent"
    AUTONOMOUS = "autonomous"


# ======================================================================
# SMALL SHARED HELPERS (used by this file AND the exercises file)
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header (shared with exercises)."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def median(values: List[float]) -> float:
    """
    Median of a numeric list (mean of the two middle values when the
    count is even).  Returns 0.0 for an empty list so that degenerate
    graphs (0 or 1 nodes) never crash the MICMAC median split.

    (ELI5) The median is the "middle" value when you line everybody
    up by height - half are shorter, half are taller.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """
    Save a matplotlib figure into ``FIGURE_DIR`` and, when running in
    an interactive session, display it as well.

    The backend check keeps headless (Agg) runs warning-free while
    still honouring the lesson's "save AND show" requirement on a
    learner's desktop.  ``ISM_NO_SHOW`` forces display off.

    Returns the exact path written, so callers can report it.
    """
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[Figure] saved: {path}")
    backend = matplotlib.get_backend().lower()
    if backend not in {"agg", "pdf", "svg", "ps"} and not os.environ.get("ISM_NO_SHOW"):
        plt.show()  # display on the learner's desktop (no-op headless)
    plt.close(fig)
    return path


# ======================================================================
# FOUNDATION LAYER - pydantic value objects (frozen = immutable)
# ======================================================================

class Edge(BaseModel):
    """
    One directed relationship ``source -> target`` between two factors.

    This is the card's ``Relationship`` (its ``strength`` field is
    kept verbatim; ``rationale`` and ``evidence`` document *why* the
    expert drew the arrow).  Frozen because a relationship is a
    judgement: to change it, build a new Edge - never edit one.

    (ELI5) One piece of red string on the corkboard, with a sticky
    note explaining why it was pinned there.
    """
    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    strength: float = Field(default=1.0, ge=0.0, le=1.0,
                            description="Expert confidence in the link, 0..1 (1.0 = unweighted).")
    rationale: str = "expert ISM judgement"
    evidence: str = "expert_ISM"

    @field_validator("source", "target")
    @classmethod
    def _identifier_non_empty(cls, value: str) -> str:
        """IDs must be non-empty, whitespace-free strings."""
        if not value or not value.strip() or any(ch.isspace() for ch in value):
            raise ValueError(
                f"factor id must be non-empty and contain no whitespace, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _no_self_loop(self) -> "Edge":
        """A factor cannot 'help itself' - self-loops are forbidden."""
        if self.source == self.target:
            raise ValueError(f"self-loop not allowed: {self.source!r} -> {self.target!r}")
        return self


class Factor(BaseModel):
    """
    One node of the ISM model: a forensic-accounting tool or outcome.

    (ELI5) One sticky note (or goal picture) on the corkboard.
    Frozen so a validated factor can never silently drift.
    """
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    domain: Domain
    role: FactorRole
    description: str = ""

    @field_validator("id")
    @classmethod
    def _id_is_slug(cls, value: str) -> str:
        """Machine IDs must be non-empty, whitespace-free strings."""
        if not value or not value.strip() or any(ch.isspace() for ch in value):
            raise ValueError(
                f"factor id must be non-empty and contain no whitespace, got {value!r}"
            )
        return value

    @field_validator("name")
    @classmethod
    def _name_non_empty(cls, value: str) -> str:
        """Human-readable names must be non-empty."""
        if not value.strip():
            raise ValueError("factor name must be a non-empty string")
        return value.strip()


# ======================================================================
# LIGHTWEIGHT RESULT RECORDS - dataclasses (frozen value objects)
# ======================================================================

@dataclass(frozen=True)
class ISMLayer:
    """One level of the ISM hierarchy.

    (ELI5) One floor of the pyramid: ``level`` 1 is the ground floor
    (base drivers), higher numbers are higher floors.
    """
    level: int
    factor_ids: Tuple[str, ...]


@dataclass(frozen=True)
class MICMACEntry:
    """MICMAC-style classification of a single factor.

    (ELI5) The note's score card: how many notes it pushes
    (``drive``), how many notes push it (``dependence``), and which
    of the four quadrants (``category``) that lands it in.
    """
    factor_id: str
    drive: int
    dependence: int
    category: MICMACCategory

    def as_dict(self) -> Dict[str, object]:
        """Plain-dict view (mirrors the technical card's dict output)."""
        return {
            "factor_id": self.factor_id,
            "drive": self.drive,
            "dependence": self.dependence,
            "category": self.category.value,
        }


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one edge-case / failure-scenario check."""
    name: str
    passed: bool
    detail: str


# ======================================================================
# FOUNDATION LAYER - the generic directed graph (THE DRY seam)
# ======================================================================

class DirectedGraph(BaseModel):
    """
    A validated directed graph with every graph algorithm this
    curriculum needs, implemented exactly ONCE.

    Both the 19-factor forensic model and the synthetic stress-test
    graphs reuse this class, so adjacency, reachability, ISM peeling
    and MICMAC can never drift apart between use cases (DRY).

    (ELI5) The corkboard itself - notes plus strings - with a
    detective's toolkit of magnifying rules bolted on.

    Structural rules enforced at construction:
      * node IDs are unique;
      * every edge references existing nodes;
      * no duplicate edges, no self-loops (delegated to Edge).
    """
    nodes: List[str]
    edges: List[Edge]

    @model_validator(mode="after")
    def _structure_is_valid(self) -> "DirectedGraph":
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("graph nodes must be unique")
        known = set(self.nodes)
        seen: Set[Tuple[str, str]] = set()
        for e in self.edges:
            if e.source not in known or e.target not in known:
                raise ValueError(
                    f"edge references unknown node: {e.source!r} -> {e.target!r}"
                )
            key = (e.source, e.target)
            if key in seen:
                raise ValueError(f"duplicate edge not allowed: {key}")
            seen.add(key)
        return self

    # ------------------------------------------------------------------
    # Basic structure
    # ------------------------------------------------------------------
    @property
    def node_set(self) -> Set[str]:
        """Set view of the nodes (for membership tests)."""
        return set(self.nodes)

    def adjacency(self) -> Dict[str, List[str]]:
        """
        Adjacency list: for each node, the nodes it points to.

        (ELI5) For every note, the list of notes its strings reach
        directly.
        """
        adj: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for e in self.edges:
            adj[e.source].append(e.target)
        return adj

    def adjacency_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Binary adjacency matrix with rows/columns in sorted node
        order.  ``M[i, j] == 1`` means there is an edge from the i-th
        to the j-th node.  Used for the processing-steps figure.
        """
        order = sorted(self.nodes)
        index = {n: i for i, n in enumerate(order)}
        matrix = np.zeros((len(order), len(order)), dtype=float)
        for e in self.edges:
            matrix[index[e.source], index[e.target]] = 1.0
        return matrix, order

    # ------------------------------------------------------------------
    # Reachability
    # ------------------------------------------------------------------
    def reachability(self) -> Dict[str, Set[str]]:
        """
        Transitive reachability: every node reachable by following any
        number of edges.  The node itself is NOT included.  Iterative
        DFS (no recursion) so a 200-node stress graph cannot blow the
        recursion limit.

        (ELI5) Not just direct strings, but strings-of-strings: "if I
        push A, and A pushes B, then I eventually push B too".
        """
        adj = self.adjacency()
        reach: Dict[str, Set[str]] = {}
        for node in self.nodes:
            seen: Set[str] = set()
            stack = list(adj[node])
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(adj[current])
            reach[node] = seen
        return reach

    def is_reachable(self, source: str, target: str) -> bool:
        """True if ``target`` is transitively reachable from ``source``."""
        return target in self.reachability().get(source, set())

    # ------------------------------------------------------------------
    # ISM layering (driver-first peeling)
    # ------------------------------------------------------------------
    def topological_layers(self) -> List[Tuple[str, ...]]:
        """
        Driver-first ISM layering by repeated peeling (Kahn-style).

        Level 1 collects the nodes with no incoming edge from the
        remaining nodes - the upstream *engines*.  They are removed
        and the rule repeats.  Every edge always goes from a lower
        (earlier) level to a higher (later) one, so the result is a
        valid topological arrangement.

        (ELI5) Keep asking "which remaining notes is nothing pushing
        on?" - pin those as the next floor up, take them off the
        table, and repeat until the table is empty.

        Raises
        ------
        ModelCycleError
            If a cycle prevents progress (a tail-chasing loop can
            never be peeled).
        """
        remaining = set(self.nodes)
        layers: List[Tuple[str, ...]] = []
        while remaining:
            pushed: Set[str] = {
                e.target
                for e in self.edges
                if e.source in remaining and e.target in remaining
            }
            engines = sorted(n for n in remaining if n not in pushed)
            if not engines:
                raise ModelCycleError(
                    "cycle detected: every remaining node is pushed by "
                    f"another remaining node ({sorted(remaining)})"
                )
            layers.append(tuple(engines))
            remaining.difference_update(engines)
        return layers

    def layer_assignment(self) -> Dict[str, int]:
        """Map every node to its ISM level (1 = base drivers)."""
        return {
            factor_id: layer.level
            for layer in self._layers_as_records()
            for factor_id in layer.factor_ids
        }

    def _layers_as_records(self) -> List[ISMLayer]:
        """Internal: wrap :meth:`topological_layers` in ISMLayer records."""
        return [
            ISMLayer(level=i + 1, factor_ids=tuple(ids))
            for i, ids in enumerate(self.topological_layers())
        ]

    # ------------------------------------------------------------------
    # MICMAC-style classification
    # ------------------------------------------------------------------
    def drive_power(self) -> Dict[str, int]:
        """
        Drive power = number of nodes a node eventually reaches.

        (ELI5) How many notes one note pushes, directly or through
        chains of strings.
        """
        reach = self.reachability()
        return {n: len(reach[n]) for n in self.nodes}

    def dependence_power(self) -> Dict[str, int]:
        """
        Dependence power = number of nodes that can reach this node.

        (ELI5) How many notes push ONTO this note, directly or
        through chains.
        """
        reach = self.reachability()
        return {
            n: sum(1 for source in self.nodes if n in reach[source])
            for n in self.nodes
        }

    def micmac(self) -> List[MICMACEntry]:
        """
        MICMAC-style classification (simplified, per the card):
        split drive and dependence at their medians, then label each
        node with one of the four quadrants.  With default strengths
        all 1.0 this uses pure binary reachability.

        NOTE: full academic MICMAC multiplies a direct-influence
        matrix; the card deliberately uses this lighter reachability
        version, and so does this implementation.
        """
        drive = self.drive_power()
        dependence = self.dependence_power()
        drive_med = median(list(drive.values()))
        dep_med = median(list(dependence.values()))

        entries: List[MICMACEntry] = []
        for n in sorted(self.nodes):
            d, p = drive[n], dependence[n]
            if d >= drive_med and p >= dep_med:
                category = MICMACCategory.LINKAGE
            elif d >= drive_med:
                category = MICMACCategory.DRIVER
            elif p >= dep_med:
                category = MICMACCategory.DEPENDENT
            else:
                category = MICMACCategory.AUTONOMOUS
            entries.append(
                MICMACEntry(factor_id=n, drive=d, dependence=p, category=category)
            )
        return entries


# ======================================================================
# DOMAIN MODEL - the 19-factor forensic-accounting ISM model
# ======================================================================

class ForensicAccountingModel(BaseModel):
    """
    The technical card's forensic-accounting model: 19 factors in 4
    domains, joined by expert relationships.

    This class owns the *semantics* and delegates all *graph
    mathematics* to :class:`DirectedGraph` (DRY).  Two validation
    layers protect it:

    1. HARD (pydantic, construction time): unique factor IDs and
       relationship endpoints that actually exist.
    2. SOFT (:meth:`validate_invariants`, any time): the card's
       semantic rules - the expected factor count and the
       outcome-sink constraint.  Soft, because they must still be
       checkable AFTER someone mutates ``self.factors`` directly
       (pydantic cannot intercept ``list.append``) - demonstrated in
       the EdgeCaseSuite.

    The model records its provenance (``jurisdiction``, ``source``)
    exactly as the card requires: it is an expert-derived ISM model
    grounded in the Iranian context.

    Extension point: ``expected_factor_count`` defaults to the
    published 19; exercises that extend the model set it explicitly
    (or to ``None`` to disable the count rule).
    """
    factors: List[Factor]
    relationships: List[Edge]
    jurisdiction: str = "Iran"
    source: str = CARD_CITATION
    expected_factor_count: Optional[int] = 19

    @model_validator(mode="after")
    def _structure_is_valid(self) -> "ForensicAccountingModel":
        ids = [f.id for f in self.factors]
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"factor IDs are not unique: {duplicates}")
        known = set(ids)
        for r in self.relationships:
            if r.source not in known or r.target not in known:
                raise ValueError(
                    f"relationship references unknown factor: "
                    f"{r.source!r} -> {r.target!r}"
                )
        return self

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def factor(self, factor_id: str) -> Factor:
        """Return the Factor with ``factor_id`` (KeyError if absent)."""
        for f in self.factors:
            if f.id == factor_id:
                return f
        raise KeyError(f"unknown factor: {factor_id!r}")

    def factor_ids(self) -> List[str]:
        """IDs of all factors, in model order."""
        return [f.id for f in self.factors]

    def graph(self) -> DirectedGraph:
        """
        The model expressed as a plain :class:`DirectedGraph`.

        Every graph method (layers, reachability, MICMAC) goes through
        this single conversion - the DRY seam between domain and
        mathematics.
        """
        return DirectedGraph(nodes=self.factor_ids(), edges=self.relationships)

    # ------------------------------------------------------------------
    # SOFT invariant checker (the card's validate())
    # ------------------------------------------------------------------
    def validate_invariants(self) -> List[str]:
        """
        Check the card's semantic rules and return every violation.

        Deliberately returns a list instead of raising: a diagnostic
        report is friendlier for learners, and the rules must remain
        checkable even after direct list mutation (which bypasses
        pydantic).  Rules:

        1. factor count matches ``expected_factor_count`` (if set);
        2. factor IDs are unique;
        3. every relationship endpoint exists;
        4. OUTCOME-SINK: factors with role OUTCOME have no outgoing
           relationships (prevention/detection are results, never
           causes of the tools);
        5. DOMAIN/ROLE consistency: domain OUTCOME <-> role OUTCOME.
        """
        errors: List[str] = []
        ids = self.factor_ids()

        # Rule 1: published reference size (extension point, see class doc)
        if self.expected_factor_count is not None and len(ids) != self.expected_factor_count:
            errors.append(
                f"Expected {self.expected_factor_count} factors, found {len(ids)}"
            )

        # Rule 2: uniqueness (pydantic also enforces this at construction,
        # but the check must survive direct list mutation later).
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            errors.append(f"Factor IDs are not unique: {duplicates}")

        # Rule 3: endpoints (same belt-and-braces reasoning as Rule 2).
        known = set(ids)
        for r in self.relationships:
            if r.source not in known:
                errors.append(f"Unknown relationship source: {r.source!r}")
            if r.target not in known:
                errors.append(f"Unknown relationship target: {r.target!r}")

        # Rule 4: outcome factors must be sinks (the card's constraint).
        outcome_ids = {f.id for f in self.factors if f.role == FactorRole.OUTCOME}
        for r in self.relationships:
            if r.source in outcome_ids:
                errors.append(
                    f"Outcome factor {r.source!r} must be a sink "
                    f"(no outgoing relationships), found -> {r.target!r}"
                )

        # Rule 5: domain and role must tell the same story.
        for f in self.factors:
            is_outcome_domain = f.domain == Domain.OUTCOME
            is_outcome_role = f.role == FactorRole.OUTCOME
            if is_outcome_domain != is_outcome_role:
                errors.append(
                    f"Factor {f.id!r} mixes domain {f.domain.value!r} with "
                    f"role {f.role.value!r} (OUTCOME must match OUTCOME)"
                )

        return errors

    @property
    def is_valid(self) -> bool:
        """True when :meth:`validate_invariants` finds no violations."""
        return not self.validate_invariants()

    # ------------------------------------------------------------------
    # Analyses - all delegated to the graph engine (DRY)
    # ------------------------------------------------------------------
    def ism_layers(self) -> List[ISMLayer]:
        """Driver-first ISM levels; level 1 = base drivers."""
        return self.graph()._layers_as_records()

    def layer_assignment(self) -> Dict[str, int]:
        """Map factor ID -> ISM level (1 = base drivers)."""
        return self.graph().layer_assignment()

    def micmac(self) -> List[MICMACEntry]:
        """MICMAC-style classification of every factor."""
        return self.graph().micmac()

    def micmac_dataframe(self) -> pd.DataFrame:
        """MICMAC results as a tidy pandas table (for console output)."""
        return pd.DataFrame(
            [
                {
                    "factor": e.factor_id,
                    "drive_power": e.drive,
                    "dependence_power": e.dependence,
                    "category": e.category.value,
                }
                for e in self.micmac()
            ]
        )

    def domain_summary(self) -> pd.Series:
        """Factor counts per domain."""
        return pd.Series([f.domain.value for f in self.factors]).value_counts()

    def brief(self) -> str:
        """One-line model card: provenance plus size."""
        return (
            f"jurisdiction={self.jurisdiction!r} | factors={len(self.factors)} | "
            f"relationships={len(self.relationships)} | source={self.source}"
        )


# ======================================================================
# THE REFERENCE MODEL - transcribed from the technical card
# ======================================================================

def build_reference_model() -> ForensicAccountingModel:
    """
    Build the 19-factor reference model exactly as specified in the
    technical card: 6 accounting tools, 6 legal tools, 3 technology/
    behavioural tools, and 4 outcome factors, joined by 31 expert
    relationships.  The card is the source of truth - IDs, names,
    domains, roles, descriptions and rationales are transcribed, not
    reinvented.
    """
    # pydantic v2 models must be built with keyword arguments (unlike the
    # plain dataclasses in the original card).  This tiny local factory
    # keeps the 19-row reference table compact and readable while the
    # Factor class itself stays fully keyword-explicit.
    def fct(fid: str, name: str, domain: Domain, role: FactorRole,
            description: str) -> Factor:
        """Keyword-explicit factory for one Factor row."""
        return Factor(id=fid, name=name, domain=domain, role=role,
                      description=description)

    factors: List[Factor] = [
        # ---- Accounting forensic tools (6) ----------------------------
        fct("data_analysis", "Data analysis", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Systematic screening of transaction data for anomalies and patterns."),
        fct("accounting_standards", "Accounting standards", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Benchmarks for judging whether financial reporting is manipulated."),
        fct("auditing_standards", "Auditing standards", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Procedural standards for evidence collection and professional judgment."),
        fct("financial_ratio_analysis", "Financial ratio analysis", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Detection of distorted financial structure through ratio anomalies."),
        fct("benford_analysis", "Benford's analysis", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Detection of manipulated digits through first-digit distribution tests."),
        fct("cloud_based_tools", "Cloud-based tools", Domain.ACCOUNTING,
            FactorRole.DRIVER,
            "Scalable storage and collaborative analysis across data sources."),
        # ---- Legal forensic tools (6) ----------------------------------
        fct("criminal_penal_law", "Criminal and penal law", Domain.LEGAL,
            FactorRole.DRIVER,
            "Legal definitions of offenses and direction of investigation."),
        fct("criminology", "Criminology", Domain.LEGAL,
            FactorRole.PROCESS,
            "Understanding fraud motives, behavior patterns, and opportunity structures."),
        fct("legal_account_monitoring", "Legal monitoring of individuals' accounts",
            Domain.LEGAL, FactorRole.DRIVER,
            "Lawful tracking of fund flows and account activity."),
        fct("interviewing_interrogation", "Interviewing and interrogation", Domain.LEGAL,
            FactorRole.PROCESS,
            "Obtaining testimonial evidence and identifying inconsistencies."),
        fct("forensic_analysis", "Forensic analysis", Domain.LEGAL,
            FactorRole.PROCESS,
            "Converting financial evidence into legally usable conclusions."),
        fct("legal_documentation", "Legal documentation", Domain.LEGAL,
            FactorRole.PROCESS,
            "Ensuring findings are documented and admissible in legal proceedings."),
        # ---- Other forensic tools (3) ----------------------------------
        fct("information_technology", "Information technology",
            Domain.TECHNOLOGY_BEHAVIOR, FactorRole.DRIVER,
            "Infrastructure for automation, digital evidence, and continuous monitoring."),
        fct("employee_monitoring", "Employee monitoring tools",
            Domain.TECHNOLOGY_BEHAVIOR, FactorRole.PROCESS,
            "Detection of insider anomalies and abuse of access rights."),
        fct("fraud_psychology", "Fraud psychology", Domain.TECHNOLOGY_BEHAVIOR,
            FactorRole.PROCESS,
            "Understanding pressure, rationalization, and opportunity in fraud behavior."),
        # ---- Outcomes (4) - sinks by construction ----------------------
        fct("fraud_prevention", "Fraud prevention", Domain.OUTCOME,
            FactorRole.OUTCOME,
            "Reduction of fraud occurrence through controls and deterrence."),
        fct("fraud_detection", "Fraud detection", Domain.OUTCOME,
            FactorRole.OUTCOME,
            "Identification of fraud incidents and suspicious patterns."),
        fct("financial_crime_prevention", "Financial crime prevention", Domain.OUTCOME,
            FactorRole.OUTCOME,
            "Prevention of broader financial crimes through legal and control mechanisms."),
        fct("financial_crime_detection", "Financial crime detection", Domain.OUTCOME,
            FactorRole.OUTCOME,
            "Detection of financial crimes through forensic and legal analysis."),
    ]

    def rel(source: str, target: str, rationale: str) -> Edge:
        """Small local factory so the relationship list stays readable."""
        return Edge(source=source, target=target, rationale=rationale)

    relationships: List[Edge] = [
        # Technology and data infrastructure
        rel("information_technology", "cloud_based_tools",
            "IT infrastructure enables cloud-based forensic accounting tools."),
        rel("information_technology", "data_analysis",
            "IT supports automated and scalable data analysis."),
        rel("information_technology", "employee_monitoring",
            "IT enables employee monitoring and access-log analysis."),
        rel("cloud_based_tools", "data_analysis",
            "Cloud tools expand data analysis capacity and source coverage."),
        # Accounting analytics
        rel("data_analysis", "benford_analysis",
            "Data analysis feeds digit-distribution testing."),
        rel("data_analysis", "financial_ratio_analysis",
            "Data analysis supplies the inputs for ratio analysis."),
        rel("data_analysis", "forensic_analysis",
            "Data analysis provides evidence for forensic analysis."),
        rel("accounting_standards", "financial_ratio_analysis",
            "Accounting standards define the benchmark for ratio interpretation."),
        rel("accounting_standards", "auditing_standards",
            "Accounting standards inform auditing standards and evidence expectations."),
        rel("auditing_standards", "forensic_analysis",
            "Auditing standards structure evidence collection and judgment."),
        rel("auditing_standards", "legal_documentation",
            "Auditing standards improve documentation quality."),
        # Legal drivers and process factors
        rel("criminal_penal_law", "forensic_analysis",
            "Criminal law defines what forensic analysis must establish."),
        rel("criminal_penal_law", "legal_documentation",
            "Criminal law shapes documentation and admissibility requirements."),
        rel("legal_account_monitoring", "interviewing_interrogation",
            "Account monitoring identifies leads for interviews."),
        rel("legal_account_monitoring", "forensic_analysis",
            "Account monitoring provides evidence for forensic analysis."),
        rel("criminology", "fraud_psychology",
            "Criminology informs the psychological understanding of fraud."),
        rel("criminology", "interviewing_interrogation",
            "Criminology improves interview and interrogation strategy."),
        rel("forensic_analysis", "legal_documentation",
            "Forensic conclusions must be converted into legal documentation."),
        rel("forensic_analysis", "fraud_detection",
            "Forensic analysis supports fraud detection."),
        rel("forensic_analysis", "financial_crime_detection",
            "Forensic analysis supports financial-crime detection."),
        rel("interviewing_interrogation", "legal_documentation",
            "Interview evidence must be documented properly."),
        # Monitoring, psychology, and outcomes
        rel("employee_monitoring", "fraud_detection",
            "Employee monitoring can reveal insider fraud indicators."),
        rel("employee_monitoring", "fraud_prevention",
            "Monitoring deters insider misconduct."),
        rel("fraud_psychology", "fraud_prevention",
            "Understanding fraud psychology improves preventive controls."),
        rel("fraud_psychology", "employee_monitoring",
            "Fraud psychology informs the design of monitoring controls."),
        # Analytical and legal pathways to outcomes
        rel("benford_analysis", "fraud_detection",
            "Benford tests can flag manipulated financial data."),
        rel("financial_ratio_analysis", "fraud_detection",
            "Ratio anomalies can indicate financial misstatement or fraud."),
        rel("legal_documentation", "fraud_prevention",
            "Proper legal documentation strengthens deterrence and prevention."),
        rel("legal_documentation", "financial_crime_prevention",
            "Legal documentation supports financial-crime prevention."),
        rel("legal_documentation", "fraud_detection",
            "Legal documentation preserves detection evidence."),
        rel("legal_documentation", "financial_crime_detection",
            "Legal documentation supports financial-crime detection."),
    ]

    return ForensicAccountingModel(
        factors=factors,
        relationships=relationships,
        jurisdiction="Iran",
        source=CARD_CITATION,
        expected_factor_count=19,
    )


# ======================================================================
# ELI5 TOY MODEL - the Cookie Shop Mystery
# ======================================================================

def build_eli5_toy_model() -> ForensicAccountingModel:
    """
    A six-factor toy model that mirrors the reference model's shape
    (tools -> analysis -> goals) but tells a story a five-year-old
    understands: cookies keep disappearing from the Cookie Shop.

    ``expected_factor_count=None`` because this is a TOY, not the
    published 19-factor reference - this also demonstrates the
    extension point.
    """
    factors = [
        Factor(id="cameras", name="Security cameras",
               domain=Domain.TECHNOLOGY_BEHAVIOR, role=FactorRole.DRIVER,
               description="Watch the cookie room all day."),
        Factor(id="rules_book", name="The rules book", domain=Domain.LEGAL,
               role=FactorRole.DRIVER,
               description="Shop rules that say stealing is wrong and set the punishment."),
        Factor(id="number_checking", name="Number checking", domain=Domain.ACCOUNTING,
               role=FactorRole.PROCESS,
               description="Look at the cookie-count list for weird numbers."),
        Factor(id="asking_questions", name="Asking questions", domain=Domain.LEGAL,
               role=FactorRole.PROCESS,
               description="Talk to people and spot funny stories."),
        Factor(id="catching_thief", name="Catching the thief", domain=Domain.OUTCOME,
               role=FactorRole.OUTCOME, description="Find out who took the cookies."),
        Factor(id="no_more_stolen_cookies", name="No more stolen cookies",
               domain=Domain.OUTCOME, role=FactorRole.OUTCOME,
               description="The cookie jar stays full from now on."),
    ]
    relationships = [
        Edge(source="cameras", target="number_checking",
             rationale="the camera footage helps check whether the counts match what we saw."),
        Edge(source="cameras", target="catching_thief",
             rationale="camera footage shows who took the cookies."),
        Edge(source="rules_book", target="asking_questions",
             rationale="the rules tell us which questions to ask."),
        Edge(source="rules_book", target="no_more_stolen_cookies",
             rationale="clear rules scare people away from stealing."),
        Edge(source="number_checking", target="catching_thief",
             rationale="weird numbers point at the thief."),
        Edge(source="asking_questions", target="catching_thief",
             rationale="funny stories reveal the thief."),
        Edge(source="number_checking", target="no_more_stolen_cookies",
             rationale="checking the numbers often keeps everyone honest."),
    ]
    return ForensicAccountingModel(
        factors=factors,
        relationships=relationships,
        jurisdiction="Cookie Shop (toy example)",
        source="toy example bundled with this learning module",
        expected_factor_count=None,
    )


class ELI5Walkthrough:
    """
    Narrated, plain-language demonstration of the whole concept on
    the Cookie Shop toy model, printing each step as if speaking to a
    five-year-old.  Uses the exact same foundation classes as the
    real model - proof that the DRY design works at every scale.

    Run standalone inside ``main()`` or call
    ``ELI5Walkthrough().run()`` from your own code.
    """

    def __init__(self, model: Optional[ForensicAccountingModel] = None) -> None:
        self.model = model if model is not None else build_eli5_toy_model()

    # Kid-friendly names for the four MICMAC quadrants.
    KID_WORDS: Dict[MICMACCategory, str] = {
        MICMACCategory.DRIVER: "a strong ENGINE - pushes lots, hardly gets pushed",
        MICMACCategory.LINKAGE: "a BRIDGE - pushes lots AND gets pushed",
        MICMACCategory.DEPENDENT: "a RESULT - mostly gets pushed",
        MICMACCategory.AUTONOMOUS: "a LONE WOLF - barely pushes or gets pushed",
    }

    def run(self) -> ForensicAccountingModel:
        """Print the five-step narrated walkthrough; return the toy model."""
        model = self.model
        print("Once upon a time, cookies kept disappearing from the Cookie Shop...")
        print("We will build a tiny detective board to see what helps catch the thief")
        print("and what helps stop the stealing for good - the SAME rules as the big")
        print("19-factor board the grown-ups use for financial crimes.\n")

        print("STEP 1 - Our puzzle pieces (the FACTORS)")
        for f in model.factors:
            print(f"  * {f.name} [{f.domain.value}] - {f.description}")

        print("\nSTEP 2 - Our 'this helps that' strings (the RELATIONSHIPS)")
        for r in model.relationships:
            print(f"  * {r.source} --helps--> {r.target}  (because {r.rationale})")

        print("\nSTEP 3 - Finding the engines (peeling the board floor by floor)")
        print("  Rule: a piece goes on the NEXT floor up if no remaining piece pushes on it.")
        for layer in model.ism_layers():
            print(f"  LEVEL {layer.level}: {', '.join(layer.factor_ids)}")

        print("\nSTEP 4 - Counting the pushes (this is called MICMAC)")
        print("  'pushing power' = how many pieces this piece eventually pushes (drive)")
        print("  'pulled power'  = how many pieces eventually push ON it (dependence)")
        for e in model.micmac():
            print(f"  * {e.factor_id}: pushes {e.drive}, pulled by {e.dependence}"
                  f" -> {self.KID_WORDS[e.category]}")

        print("\nSTEP 5 - The moral of the board")
        print("  The goal pictures (catching the thief, no more stolen cookies) sit at the")
        print("  TOP: nothing they do helps other pieces, because they ARE the point.")
        print("  The engines (cameras, the rules book) sit at the BOTTOM: they get every")
        print("  other piece moving.  That pyramid is the ISM map of the Cookie Shop!")

        errors = model.validate_invariants()
        verdict = "all rules respected" if not errors else f"rule problems: {errors}"
        print(f"\n  Toy-model rule check: {verdict}")
        return model


# ======================================================================
# SYNTHETIC DATA GENERATOR (fixed seed, guaranteed acyclic)
# ======================================================================

def generate_synthetic_ism(
    n_factors: int,
    edge_probability: float,
    seed: int = SEED,
) -> DirectedGraph:
    """
    Generate a random DAG (directed acyclic graph) for stress-testing.

    Acyclicity is GUARANTEED by construction: edges may only go from a
    lower index to a higher index, so no "dog chasing its tail" is
    possible.  A local ``random.Random(seed)`` instance is used - no
    global state, so repeated calls with the same seed are bit-for-bit
    identical (verified in the reproducibility demo and Exercise 3).

    Parameters
    ----------
    n_factors : int
        Number of synthetic factors (>= 0).
    edge_probability : float
        Chance that any ordered pair (i < j) gets an edge, in (0, 1].
    seed : int
        Fixed random seed for reproducibility.

    Schema of the output: nodes ``synthetic_factor_00..NN``, edges
    with ``strength=1.0`` and a rationale recording the seed.
    """
    if not isinstance(n_factors, int) or isinstance(n_factors, bool) or n_factors < 0:
        raise ValueError(f"n_factors must be a non-negative int, got {n_factors!r}")
    if not (0.0 < edge_probability <= 1.0):
        raise ValueError(
            f"edge_probability must be in (0, 1], got {edge_probability!r}"
        )
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an int, got {seed!r}")

    rng = random.Random(seed)
    labels = [f"synthetic_factor_{i:02d}" for i in range(n_factors)]
    edges = [
        Edge(source=labels[i], target=labels[j],
             rationale=f"synthetic stress-test edge (seed={seed})")
        for i in range(n_factors)
        for j in range(i + 1, n_factors)
        if rng.random() < edge_probability
    ]
    return DirectedGraph(nodes=labels, edges=edges)


# ======================================================================
# SCENARIO 1 - HAPPY PATH
# ======================================================================

@dataclass
class HappyPathDemo:
    """Build, validate, layer and classify the reference model.

    This is the "everything works" scenario: the learner sees the full
    pipeline once, end to end, before any failure modes.
    """
    model: ForensicAccountingModel

    def run(self, verbose: bool = True) -> Dict[str, object]:
        """Execute the happy path and return the computed artifacts."""
        errors = self.model.validate_invariants()
        layers = self.model.ism_layers()
        micmac = self.model.micmac()
        strongest = max(micmac, key=lambda e: e.drive)
        most_depended = max(micmac, key=lambda e: e.dependence)
        final_level = layers[-1].level
        outcomes_on_top = all(
            self.model.factor(fid).role == FactorRole.OUTCOME
            for layer in layers[-1:] for fid in layer.factor_ids
        )

        if verbose:
            print(f"Model card : {self.model.brief()}")
            print("\nFactors per domain:")
            print(self.model.domain_summary().to_string())
            print(f"\nValidation : {'OK (0 invariant violations)' if not errors else errors}")
            print(f"\nDriver-first ISM layers ({len(layers)} levels):")
            for layer in layers:
                print(f"  Level {layer.level}: {', '.join(layer.factor_ids)}")
            print("\nMICMAC-style classification (median split):")
            print(self.model.micmac_dataframe().to_string(index=False))
            print("\nKey readings:")
            print(f"  - Strongest driver : {strongest.factor_id} "
                  f"(drive={strongest.drive}, dependence={strongest.dependence})")
            print(f"  - Most depended-on : {most_depended.factor_id} "
                  f"(dependence={most_depended.dependence})")
            print(f"  - Outcomes isolated on final level {final_level}: {outcomes_on_top}")

        return {
            "model": self.model,
            "validation_errors": errors,
            "layers": layers,
            "micmac": micmac,
            "strongest_driver": strongest,
            "most_depended": most_depended,
            "outcomes_on_top": outcomes_on_top,
        }


# ======================================================================
# SCENARIO 2 - EDGE CASES AND FAILURE SCENARIOS
# ======================================================================

class EdgeCaseSuite:
    """
    Eleven clearly labelled failure/edge scenarios.  Each handler
    either succeeds and returns a detail string, or raises the
    exception the design promises - the shared runner decides pass or
    fail, so the try/except bookkeeping exists exactly once (DRY).

    Handlers always build their own model instances and never mutate
    shared state, so any order of execution is safe.
    """

    def cases(self) -> List[Tuple[str, object, Optional[type]]]:
        """(case name, handler, expected exception or None)."""
        return [
            ("1. duplicate factor id rejected at construction (pydantic)",
             self._case_duplicate_id_construction, ValidationError),
            ("2. duplicate id after direct list mutation caught by soft invariants",
             self._case_mutation_bypasses_pydantic, None),
            ("3. relationship endpoint not in factor list rejected (pydantic)",
             self._case_unknown_endpoint, ValidationError),
            ("4. outcome factor with outgoing edge flagged by invariant checker",
             self._case_outcome_outgoing_edge, None),
            ("5. wrong types (int id, bogus domain, non-list factors) rejected",
             self._case_wrong_types, None),
            ("6. strength outside [0, 1] rejected",
             self._case_invalid_strength, None),
            ("7. empty model handled gracefully (no layers, no crash)",
             self._case_empty_model, None),
            ("8. directed cycle detected during ISM layering",
             self._case_cycle_detection, ModelCycleError),
            ("9. self-loop edge rejected at construction",
             self._case_self_loop, ValidationError),
            ("10. single isolated node layers correctly",
             self._case_single_node, None),
            ("11. extreme size: 200-node synthetic DAG layers completely",
             self._case_extreme_size, None),
        ]

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _case_duplicate_id_construction(self) -> str:
        base = build_reference_model()
        # Re-adding an existing factor must fail BEFORE any analysis runs.
        ForensicAccountingModel(
            factors=[*base.factors, base.factors[0]],
            relationships=base.relationships,
            expected_factor_count=None,
        )
        return "unexpectedly constructed"

    def _case_mutation_bypasses_pydantic(self) -> str:
        base = build_reference_model()
        # pydantic cannot intercept list.append - this bypasses construction
        # validation, which is exactly why the SOFT checker exists.
        base.factors.append(base.factors[0])
        errors = base.validate_invariants()
        assert any("not unique" in e for e in errors), "soft checker missed mutation"
        return f"soft checker caught post-construction mutation: {errors[0]}"

    def _case_unknown_endpoint(self) -> str:
        base = build_reference_model()
        ghost = Edge(source="fraud_detection", target="ghost_factor",
                     rationale="deliberate rule violation")
        ForensicAccountingModel(
            factors=base.factors,
            relationships=[*base.relationships, ghost],
            expected_factor_count=19,
        )
        return "unexpectedly constructed"

    def _case_outcome_outgoing_edge(self) -> str:
        base = build_reference_model()
        bad = Edge(source="fraud_detection", target="data_analysis",
                   rationale="deliberate rule violation: an outcome cannot cause tools")
        model = ForensicAccountingModel(
            factors=base.factors,
            relationships=[*base.relationships, bad],
            expected_factor_count=19,
        )
        errors = model.validate_invariants()
        assert any("sink" in e for e in errors), "outcome-sink rule not detected"
        return f"invariant checker flagged: {errors[0]}"

    def _case_wrong_types(self) -> str:
        # A basket of malformed payloads: every single one must be rejected
        # by pydantic at construction time, never silently coerced.
        bad_factor_payloads = [
            dict(id=123, name="Numbers are not IDs", domain=Domain.LEGAL,
                 role=FactorRole.DRIVER),                      # int id
            dict(id="ok_id", name="", domain=Domain.LEGAL,
                 role=FactorRole.DRIVER),                      # empty name
            dict(id="ok_id", name="Bad domain", domain="not_a_domain",
                 role=FactorRole.DRIVER),                      # bogus enum
            dict(id="ok_id", name="Bad role", domain=Domain.LEGAL,
                 role="bogus"),                                # bogus enum
        ]
        rejected = 0
        for payload in bad_factor_payloads:
            try:
                Factor(**payload)
            except ValidationError:
                rejected += 1
        assert rejected == len(bad_factor_payloads), "a malformed Factor slipped through"
        try:
            ForensicAccountingModel(factors="not-a-list", relationships=[])
        except ValidationError:
            rejected += 1
        return f"all {rejected} malformed payloads rejected by pydantic"

    def _case_invalid_strength(self) -> str:
        rejected = 0
        for bad in (2.5, -0.1, "very strong"):
            try:
                Edge(source="a", target="b", strength=bad)  # type: ignore[arg-type]
            except ValidationError:
                rejected += 1
        assert rejected == 3, "an out-of-range strength slipped through"
        return "strengths 2.5, -0.1 and 'very strong' all rejected"

    def _case_empty_model(self) -> str:
        empty = ForensicAccountingModel(factors=[], relationships=[],
                                        expected_factor_count=None)
        layers = empty.ism_layers()
        micmac = empty.micmac()
        assert layers == [] and micmac == [], "empty model should analyse to emptiness"
        with_default_count = ForensicAccountingModel(factors=[], relationships=[])
        first_error = with_default_count.validate_invariants()[0]
        return (f"layers=[] and micmac=[] with no crash; "
                f"reference-count rule reports: '{first_error}'")

    def _case_cycle_detection(self) -> str:
        cyclical = DirectedGraph(
            nodes=["a", "b", "c"],
            edges=[Edge(source="a", target="b"),
                   Edge(source="b", target="c"),
                   Edge(source="c", target="a")],
        )
        cyclical.topological_layers()
        return "unexpectedly layered a cyclic graph"

    def _case_self_loop(self) -> str:
        DirectedGraph(nodes=["a"], edges=[Edge(source="a", target="a")])
        return "unexpectedly constructed a self-loop"

    def _case_single_node(self) -> str:
        lonely = DirectedGraph(nodes=["lonely"], edges=[])
        layers = lonely.topological_layers()
        entry = lonely.micmac()[0]
        assert layers == [("lonely",)], "single node should form one layer"
        # Median-split quirk: with one node both medians are 0, and the
        # card's >= rule files it under 'linkage'.  Documented, not hidden.
        return (f"layers=[('lonely',)]; drive={entry.drive}, "
                f"dependence={entry.dependence}, category={entry.category.value} "
                f"(median split degenerates for tiny graphs - known quirk)")

    def _case_extreme_size(self) -> str:
        graph = generate_synthetic_ism(n_factors=200, edge_probability=0.2, seed=SEED)
        t0 = time.perf_counter()
        layers = graph.topological_layers()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert sum(len(layer) for layer in layers) == 200, "coverage mismatch"
        assert len(graph.micmac()) == 200, "MICMAC did not classify every node"
        return (f"200 nodes, {len(graph.edges)} edges -> {len(layers)} levels "
                f"in {elapsed_ms:.0f} ms; every node placed exactly once "
                f"(timing is machine-dependent)")

    # ------------------------------------------------------------------
    # Shared runner - the single try/except seam (DRY)
    # ------------------------------------------------------------------
    def run(self) -> List[CheckResult]:
        """Run every case and return one CheckResult per case."""
        results: List[CheckResult] = []
        for name, handler, expected in self.cases():
            try:
                detail = handler()
                if expected is not None:
                    results.append(CheckResult(
                        name, False,
                        f"expected {expected.__name__} but nothing was raised"))
                else:
                    results.append(CheckResult(name, True, detail))
            except Exception as exc:  # noqa: BLE001 - the runner must classify all
                if expected is not None and isinstance(exc, expected):
                    results.append(CheckResult(
                        name, True,
                        f"rejected as expected: {str(exc)[:90].replace(chr(10), ' ')}"))
                else:
                    results.append(CheckResult(
                        name, False,
                        f"UNEXPECTED {type(exc).__name__}: {str(exc)[:90]}"))
        return results

    def as_dataframe(self, results: List[CheckResult]) -> pd.DataFrame:
        """Edge-case results as a tidy console table."""
        return pd.DataFrame(
            [{"case": r.name, "passed": r.passed, "detail": r.detail} for r in results]
        )


# ======================================================================
# SCENARIO 3 - EXPECTED-OUTCOME VERIFICATION (built-in self-check)
# ======================================================================

class ExpectedOutcomeVerifier:
    """
    Asserts the module's documented expected outcomes against a live
    run, so the learner can verify their own execution immediately
    (mirrors the "sanity check" pattern used across this curriculum).

    Every assertion below is DETERMINISTIC - the model has no
    stochastic parts, so exact equality is appropriate (no tolerances
    needed here; see the exercises file for float tolerances).
    """

    # The card's model, layer by layer (driver-first peeling).
    EXPECTED_LAYERS: List[Set[str]] = [
        {"accounting_standards", "criminal_penal_law", "criminology",
         "information_technology", "legal_account_monitoring"},
        {"auditing_standards", "cloud_based_tools", "fraud_psychology",
         "interviewing_interrogation"},
        {"data_analysis", "employee_monitoring"},
        {"benford_analysis", "financial_ratio_analysis", "forensic_analysis"},
        {"legal_documentation"},
        {"financial_crime_detection", "financial_crime_prevention",
         "fraud_detection", "fraud_prevention"},
    ]

    # Spot checks: (factor_id, drive, dependence, category value).
    EXPECTED_MICMAC = {
        "information_technology": (11, 0, "driver"),
        "cloud_based_tools": (9, 1, "driver"),
        "data_analysis": (8, 2, "linkage"),
        "forensic_analysis": (5, 7, "linkage"),
        "fraud_psychology": (3, 1, "autonomous"),
        "legal_documentation": (4, 10, "dependent"),
        "fraud_detection": (0, 15, "dependent"),
    }

    def __init__(self, model: ForensicAccountingModel) -> None:
        self.model = model

    def verify(self) -> None:
        """Run every assertion; raise AssertionError on any mismatch."""
        checks: List[Tuple[str, bool]] = []

        errors = self.model.validate_invariants()
        checks.append(("invariant checker reports 0 violations", not errors))
        checks.append(("model has 19 factors", len(self.model.factors) == 19))
        checks.append(("model has 31 relationships",
                       len(self.model.relationships) == 31))

        layers = self.model.ism_layers()
        checks.append(("ISM layering yields 6 levels", len(layers) == 6))
        for level, expected_set in enumerate(self.EXPECTED_LAYERS, start=1):
            actual = set(layers[level - 1].factor_ids)
            checks.append((f"level {level} membership matches the card",
                           actual == expected_set))

        assignment = self.model.layer_assignment()
        edge_order_ok = all(
            assignment[r.source] < assignment[r.target]
            for r in self.model.relationships
        )
        checks.append(("every relationship climbs the pyramid "
                       "(source level < target level)", edge_order_ok))

        outcome_ids = {f.id for f in self.model.factors
                       if f.role == FactorRole.OUTCOME}
        checks.append(("all 4 outcome factors sit on the final level",
                       outcome_ids == set(layers[-1].factor_ids)))

        entries = {e.factor_id: e for e in self.model.micmac()}
        for fid, (drive, dependence, category) in self.EXPECTED_MICMAC.items():
            e = entries[fid]
            checks.append(
                (f"MICMAC spot check {fid}: drive={drive}, dependence={dependence}, "
                 f"category={category}",
                 (e.drive, e.dependence, e.category.value) == (drive, dependence, category)),
            )
        census: Dict[str, int] = {}
        for e in entries.values():
            census[e.category.value] = census.get(e.category.value, 0) + 1
        checks.append(("MICMAC census: 7 drivers, 3 linkage, 8 dependent, 1 autonomous",
                       census == {"driver": 7, "linkage": 3,
                                  "dependent": 8, "autonomous": 1}))

        toy = build_eli5_toy_model()
        toy_layers = toy.ism_layers()
        checks.append(("toy model rule check passes", not toy.validate_invariants()))
        checks.append(("toy model peels into 3 levels", len(toy_layers) == 3))
        checks.append(("toy level 1 = {cameras, rules_book}",
                       set(toy_layers[0].factor_ids) == {"cameras", "rules_book"}))

        failures = [description for description, ok in checks if not ok]
        for description, ok in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {description}")
        if failures:
            raise AssertionError(
                f"expected-outcome verification failed: {failures}"
            )
        print(f"\n  All {len(checks)} expected-outcome assertions passed.")


# ======================================================================
# VISUALIZATION - shared hierarchy drawing + the four module figures
# ======================================================================

def draw_ism_hierarchy(
    ax: plt.Axes,
    model: ForensicAccountingModel,
    title: str,
    highlight: Optional[Set[str]] = None,
) -> None:
    """
    Draw the driver-first ISM pyramid on a given axis.

    Shared by this module (fig_3) and the exercises file (fig_ex1),
    so before/after pictures are guaranteed to use identical layout
    rules (DRY).  Level 1 sits at the bottom as the foundation;
    highlighted factors (if any) get a red ring.
    """
    layers = model.ism_layers()
    positions: Dict[str, Tuple[float, float]] = {}

    # Deterministic layout: spread each level horizontally around 0.
    for layer in layers:
        ids = list(layer.factor_ids)
        for i, fid in enumerate(ids):
            if len(ids) == 1:
                x = 0.0
            else:
                span = 2.4 * (len(ids) - 1)
                x = -span / 2 + i * (span / (len(ids) - 1))
            positions[fid] = (x, float(layer.level))

    # Arrows first (zorder 1) so nodes and labels sit on top.
    for r in model.relationships:
        (x1, y1), (x2, y2) = positions[r.source], positions[r.target]
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="0.55", alpha=0.45,
                            lw=1.1, shrinkA=15, shrinkB=15),
            zorder=1,
        )

    for fid, (x, y) in positions.items():
        factor = model.factor(fid)
        ax.scatter(x, y, s=430, color=DOMAIN_COLORS[factor.domain.value],
                   edgecolors="black", linewidths=0.8, zorder=3)
        if highlight and fid in highlight:
            ax.scatter(x, y, s=520, facecolors="none", edgecolors="red",
                       linewidths=2.4, zorder=4)
        # Label below the node; level spacing of 1.0 keeps it clear of
        # the next floor's nodes.
        ax.text(x, y - 0.13, fid, fontsize=7.3, ha="center", va="top", zorder=3)

    ax.set_yticks([layer.level for layer in layers])
    ax.set_yticklabels([f"Level {layer.level}" for layer in layers], fontsize=9)
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(0.2, len(layers) + 0.85)
    ax.set_xticks([])
    ax.set_title(title, fontsize=11)
    ax.legend(
        handles=[mpatches.Patch(color=color, label=domain)
                 for domain, color in DOMAIN_COLORS.items()],
        loc="upper right", fontsize=8, framealpha=0.9,
    )


class ModuleVisualizer:
    """
    Step-by-step figures for the learning module:

    (a) fig_1_input_graph.png      - the example input;
    (b) fig_2_processing_steps.png - the processing steps;
    (c) fig_3_ism_hierarchy.png    - the resulting outcome (pyramid);
    (c) fig_4_micmac.png           - the resulting outcome (quadrants).

    Every axis, title and legend is labelled; layouts are computed
    from sorted model data only, so figures are reproducible.
    """

    FILE_INPUT = "fig_1_input_graph.png"
    FILE_PROCESSING = "fig_2_processing_steps.png"
    FILE_HIERARCHY = "fig_3_ism_hierarchy.png"
    FILE_MICMAC = "fig_4_micmac.png"

    def __init__(self, model: ForensicAccountingModel) -> None:
        self.model = model

    # ------------------------------------------------------------------
    # (a) Example input
    # ------------------------------------------------------------------
    def plot_input(self) -> Path:
        """The 19 factors and 31 relationships as a circular graph."""
        # Cluster nodes by domain so the colour story is visible.
        order = sorted(
            self.model.factor_ids(),
            key=lambda fid: (self.model.factor(fid).domain.value, fid),
        )
        angles = np.linspace(0.0, 2.0 * np.pi, len(order), endpoint=False)
        angles += np.pi / 2  # start at 12 o'clock - deterministic and tidy
        pos = {fid: (float(np.cos(a)), float(np.sin(a)))
               for fid, a in zip(order, angles)}

        fig, ax = plt.subplots(figsize=(11, 11))
        for r in self.model.relationships:
            (x1, y1), (x2, y2) = pos[r.source], pos[r.target]
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="0.55", alpha=0.5,
                                lw=1.0, shrinkA=14, shrinkB=14),
            )
        for fid in order:
            factor = self.model.factor(fid)
            x, y = pos[fid]
            ax.scatter(x, y, s=520, color=DOMAIN_COLORS[factor.domain.value],
                       edgecolors="black", linewidths=0.8, zorder=3)
            label_x, label_y = x * 1.28, y * 1.28
            ax.text(label_x, label_y, fid, fontsize=7.5,
                    ha="center", va="center", zorder=3)
        ax.set_title(
            "(a) Example input - 19-factor forensic-accounting ISM model\n"
            "nodes coloured by domain; arrows = 'this tool helps that factor'",
            fontsize=12,
        )
        ax.legend(
            handles=[mpatches.Patch(color=color, label=domain)
                     for domain, color in DOMAIN_COLORS.items()],
            loc="lower left", fontsize=9,
        )
        ax.set_axis_off()
        ax.set_aspect("equal")
        fig.tight_layout()
        return save_figure(fig, self.FILE_INPUT)

    # ------------------------------------------------------------------
    # (b) Processing steps
    # ------------------------------------------------------------------
    def plot_processing(self) -> Path:
        """Adjacency matrix -> reachability matrix -> peeling counts."""
        graph = self.model.graph()
        adj_matrix, order = graph.adjacency_matrix()
        reach = graph.reachability()
        reach_matrix = np.zeros_like(adj_matrix)
        for source, targets in reach.items():
            for target in targets:
                reach_matrix[order.index(source), order.index(target)] = 1.0
        layers = graph.topological_layers()
        sizes = [len(layer) for layer in layers]

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

        im0 = axes[0].imshow(adj_matrix, cmap="Greys", interpolation="nearest")
        axes[0].set_title("(b1) Step 1 - adjacency matrix\n(direct 'helps' links: row -> column)",
                          fontsize=10)
        axes[0].set_xlabel("target factor", fontsize=9)
        axes[0].set_ylabel("source factor", fontsize=9)

        axes[1].imshow(reach_matrix, cmap="Greys", interpolation="nearest")
        axes[1].set_title("(b2) Step 2 - transitive reachability\n(direct + indirect influence)",
                          fontsize=10)
        axes[1].set_xlabel("target factor", fontsize=9)
        axes[1].set_ylabel("source factor", fontsize=9)

        for ax in (axes[0], axes[1]):
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=90, fontsize=5.5)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order, fontsize=5.5)

        levels = list(range(1, len(sizes) + 1))
        bars = axes[2].bar(levels, sizes, color="steelblue", edgecolor="black")
        axes[2].bar_label(bars, fontsize=9)
        axes[2].set_title("(b3) Step 3 - ISM peeling\nfactors resolved at each level",
                          fontsize=10)
        axes[2].set_xlabel("ISM level (1 = base drivers)", fontsize=9)
        axes[2].set_ylabel("number of factors", fontsize=9)
        axes[2].set_xticks(levels)
        axes[2].grid(True, axis="y", alpha=0.3)

        fig.tight_layout()
        _ = im0  # (colour bar omitted: the matrix is binary 0/1)
        return save_figure(fig, self.FILE_PROCESSING)

    # ------------------------------------------------------------------
    # (c) Resulting outcomes
    # ------------------------------------------------------------------
    def plot_hierarchy(self) -> Path:
        """The ISM pyramid - the model's headline result."""
        fig, ax = plt.subplots(figsize=(13, 9))
        draw_ism_hierarchy(
            ax, self.model,
            "(c1) Result - driver-first ISM hierarchy\n"
            "Level 1 = base drivers (engines); Level 6 = outcome factors (goals)",
        )
        fig.tight_layout()
        return save_figure(fig, self.FILE_HIERARCHY)

    def plot_micmac(self) -> Path:
        """Drive vs dependence scatter with the four MICMAC quadrants."""
        entries = self.model.micmac()
        drive_med = median([e.drive for e in entries])
        dep_med = median([e.dependence for e in entries])

        fig, ax = plt.subplots(figsize=(11.5, 8))
        ax.axvline(dep_med, color="0.4", linestyle="--", alpha=0.8,
                   label=f"dependence median = {dep_med:g}")
        ax.axhline(drive_med, color="0.4", linestyle=":", alpha=0.8,
                   label=f"drive median = {drive_med:g}")
        for e in entries:
            ax.scatter(e.dependence, e.drive, s=90,
                       color=CATEGORY_COLORS[e.category.value],
                       edgecolors="black", linewidths=0.7, zorder=3)
            ax.annotate(e.factor_id, (e.dependence, e.drive),
                        textcoords="offset points", xytext=(6, 5),
                        fontsize=7.5, zorder=3)

        # Quadrant labels in the four corners of the plot area.
        x_lo, x_hi = 0, max(e.dependence for e in entries)
        y_lo, y_hi = 0, max(e.drive for e in entries)
        pad_x, pad_y = (x_hi - x_lo) * 0.02 + 0.15, (y_hi - y_lo) * 0.03 + 0.2
        corners = {
            "AUTONOMOUS": (x_lo + pad_x, y_lo + pad_y, "left"),
            "DRIVER": (x_lo + pad_x, y_hi - pad_y, "left"),
            "DEPENDENT": (x_hi - pad_x, y_lo + pad_y, "right"),
            "LINKAGE": (x_hi - pad_x, y_hi - pad_y, "right"),
        }
        for label, (cx, cy, align) in corners.items():
            ax.text(cx, cy, label, fontsize=11, fontweight="bold",
                    color="0.35", alpha=0.75, ha=align,
                    va="center" if label in ("AUTONOMOUS", "DRIVER") else "center")

        ax.set_xlabel("Dependence power (how many factors reach this one)", fontsize=10)
        ax.set_ylabel("Drive power (how many factors this one reaches)", fontsize=10)
        ax.set_title("(c2) Result - MICMAC-style classification\n"
                     "drive vs dependence, split at the medians", fontsize=12)
        ax.legend(
            handles=[mpatches.Patch(color=color, label=category)
                     for category, color in CATEGORY_COLORS.items()]
            + [plt.Line2D([], [], color="0.4", linestyle="--",
                          label=f"dependence median = {dep_med:g}"),
               plt.Line2D([], [], color="0.4", linestyle=":",
                          label=f"drive median = {drive_med:g}")],
            loc="upper right", fontsize=8,
        )
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, x_hi + 1.2)
        ax.set_ylim(-0.5, y_hi + 1.2)
        fig.tight_layout()
        return save_figure(fig, self.FILE_MICMAC)

    def plot_all(self) -> List[Path]:
        """Generate every module figure in order; return the saved paths."""
        return [
            self.plot_input(),
            self.plot_processing(),
            self.plot_hierarchy(),
            self.plot_micmac(),
        ]


# ======================================================================
# REPRODUCIBILITY DEMO
# ======================================================================

def run_reproducibility_demo() -> CheckResult:
    """
    Prove the fixed-seed guarantee: identical seeds give identical
    synthetic graphs, different seeds give different ones.
    """
    edge_key = lambda g: sorted((e.source, e.target) for e in g.edges)  # noqa: E731
    g_42_first = generate_synthetic_ism(12, 0.25, seed=42)
    g_42_again = generate_synthetic_ism(12, 0.25, seed=42)
    g_43 = generate_synthetic_ism(12, 0.25, seed=43)
    same = edge_key(g_42_first) == edge_key(g_42_again)
    different = edge_key(g_42_first) != edge_key(g_43)
    passed = same and different
    return CheckResult(
        name="synthetic generator reproducibility (seed 42 vs 42 vs 43)",
        passed=passed,
        detail=(f"seed 42 == seed 42: {same}; seed 42 != seed 43: {different}; "
                f"{len(g_42_first.edges)} edges in the seed-42 graph"),
    )


# ======================================================================
# DRIVER
# ======================================================================

def print_environment() -> None:
    """Report the exact interpreter and library versions (verifiability)."""
    import pydantic
    print(f"Python : {sys.version.split()[0]}")
    print(f"pydantic : {pydantic.VERSION} | numpy : {np.__version__} | "
          f"pandas : {pd.__version__} | matplotlib : {matplotlib.__version__}")
    print(f"Figure directory: {FIGURE_DIR.resolve()}")


def main() -> None:
    """Run the complete learning module, in lesson order."""
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)

    model = build_reference_model()

    section("0. ENVIRONMENT")
    print_environment()

    section("1. HAPPY PATH - build, validate, layer, classify")
    happy = HappyPathDemo(model).run(verbose=True)

    section("2. EXPECTED-OUTCOME VERIFICATION (built-in self-check)")
    ExpectedOutcomeVerifier(model).verify()

    section("3. EDGE CASES AND FAILURE SCENARIOS")
    suite = EdgeCaseSuite()
    results = suite.run()
    print(suite.as_dataframe(results).to_string(index=False))
    failed = [r for r in results if not r.passed]
    print(f"\nEdge-case suite: {len(results) - len(failed)}/{len(results)} PASS")
    if failed:
        raise AssertionError(f"edge-case failures: {[r.name for r in failed]}")

    section("4. ELI5 WALKTHROUGH - the Cookie Shop Mystery (toy data)")
    ELI5Walkthrough().run()

    section("5. VISUALIZATION - input, processing steps, results")
    paths = ModuleVisualizer(model).plot_all()

    section("6. REPRODUCIBILITY - fixed seeds")
    repro = run_reproducibility_demo()
    print(f"  {'PASS' if repro.passed else 'FAIL'}  {repro.name}")
    print(f"       {repro.detail}")
    if not repro.passed:
        raise AssertionError("reproducibility demo failed")

    section("DONE")
    print("Happy-path artifacts : "
          f"validation={'OK' if not happy['validation_errors'] else happy['validation_errors']}, "
          f"levels={len(happy['layers'])}, micmac_entries={len(happy['micmac'])}")
    print("Figures written      :")
    for p in paths:
        print(f"  {p.resolve()}")


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------
# Instructions to execute (assuming a Linux/macOS flavour; Windows is
# not recommended for this curriculum):
#
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip3 install pydantic numpy pandas matplotlib
#   python3 ism_forensic_accounting_learning_module.py
#
# The companion solutions file (same directory) is run with:
#   python3 ism_forensic_accounting_exercises.py
#
# Design recap (see module docstring for the full list):
#   - one pydantic DirectedGraph supplies adjacency, reachability,
#     layering and MICMAC for every consumer (DRY);
#   - hard pydantic validation for malformed inputs, a soft invariant
#     checker for semantic rules that must survive list mutation;
#   - outcome factors are sinks - prevention/detection are results,
#     never causes of the forensic-accounting tools;
#   - deterministic outputs; the only randomness (synthetic graphs)
#     is governed by explicit seeds (42 by default).
# ----------------------------------------------------------------------
