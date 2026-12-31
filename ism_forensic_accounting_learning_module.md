# Learning Module: The Forensic-Accounting ISM Model (19 Factors)

**Concept (technical card):** A 19-factor Interpretive Structural Modeling (ISM) model of forensic-accounting tools — accounting, legal, and technology/behavioural instruments driving fraud prevention, fraud detection, financial-crime prevention, and financial-crime detection — with typed domains and roles, provenance fields, validation rules (unique IDs, valid endpoints, outcome-sink constraint), graph methods (adjacency, transitive reachability, driver-first ISM layering, MICMAC-style classification), and a reference implementation extensible with expert weights, confidence scores, or jurisdiction-specific factors.

**Source of truth:** Rahbari Karim Tehrani, M. R., Pourali, M. R., & Samadi Largani, M. (2026). *Proposing a Model of Forensic Accounting Tools to Reduce Financial Crimes*. DOI: `10.61838/msesj.276` — as supplied in the technical card (see Assumptions §3).

**Audience:** Complete beginners — no prior AI or graph theory assumed; every term is defined at first use.

**Companion code files (same folder):**
- [`ism_forensic_accounting_learning_module.py`](ism_forensic_accounting_learning_module.py) — ALL module code in one documented file (foundation classes, reference model, happy path, 11 edge cases, ELI5 walkthrough, 4 figures, self-verification).
- [`ism_forensic_accounting_exercises.py`](ism_forensic_accounting_exercises.py) — solutions to Exercises 1–3 (imports the foundation — DRY).
- [`requirements.txt`](requirements.txt) — package list.

---

## 0. Required Python Packages

| Package | Version | Why it is needed |
|---|---|---|
| `pydantic` | ≥ 2.0 (v1 incompatible) | Runtime-validated foundation classes (`Edge`, `Factor`, `DirectedGraph`, `ForensicAccountingModel`): bad inputs are rejected at construction, not discovered mid-analysis. |
| `numpy` | ≥ 1.24 | Adjacency/reachability matrices and deterministic plot layouts. |
| `pandas` | ≥ 2.0 | Tidy console tables for layers, MICMAC, and edge-case results. |
| `matplotlib` | ≥ 3.7 | All figures (input → processing → outcome). |
| `scikit-learn` | — | **Not used, deliberately.** This lesson models *structure* (a graph of causal claims), not statistics; no ML training occurs, so no ML library is required. |

Verified environment for every output quoted below: **Python 3.12.16, pydantic 2.12.5, numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2 (Linux)**.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS (Windows not recommended)
pip3 install -r requirements.txt   # or: pip3 install pydantic numpy pandas matplotlib
python3 ism_forensic_accounting_learning_module.py
python3 ism_forensic_accounting_exercises.py   # keep both files in the same folder
```

Optional environment variables: `ISM_FIGURE_DIR` (where figures are written; default: current directory) and `ISM_NO_SHOW` (skip `plt.show()` in headless runs).

---

## 1. Concept Summary (ELI5)

Imagine a detective's corkboard covered in photos and sticky notes, joined by pieces of red string. Some notes are **tools** the detective owns — a magnifying glass, a law book, a computer; others are **goals** — "catch the thief", "stop thefts from happening" — and each red string says *"this thing helps that thing"*. **Interpretive Structural Modeling (ISM)** is a way of tidying that corkboard: keep pulling out the notes that *nothing else pushes on*, pin them at the bottom as the engines, and stack everything they affect above them, floor by floor, until you get a **pyramid** that shows which tools make which goals happen. **MICMAC** then counts, for every note, how many strings push **out** of it (its *drive* or pushing power) and how many push **into** it (its *dependence* or pulled power), so you can tell the **engines** from the **bridges**, the **results**, and the **lone wolves**. The model in this module is exactly such a board for financial crime: 19 notes — number-checking tools (like Benford's analysis), legal tools (like account monitoring and interrogation), and behavioural tools (like fraud psychology) — plus 4 goal notes, and one golden rule: **goals never push anything**; they only get pushed, because prevention and detection are the *point* of the whole board.

---

## 2. Use Cases (real-world, mapped to the technical card's items)

Each use case names the problem, the solution, and *why this concept* (the ISM/MICMAC structure of the card) fits. Collectively they cover every item in the card: the six accounting tools, six legal tools, three technology/behavioural tools, the four outcome factors, and the modeling method itself.

### 2.1 Benford's analysis and ratio analysis in tax-audit triage
*(covers: data analysis, Benford's analysis, financial ratio analysis → fraud detection)*

A revenue authority receives millions of self-assessed tax returns each year but can field-audit only a tiny fraction. The painful problem is triage: which returns deserve an auditor? Invented invoices and fabricated ledgers have a statistical signature — people who make up numbers systematically distort them. Benford's analysis compares the first-digit distribution of reported amounts against the logarithmic pattern that arises naturally in genuine books, and financial ratio analysis flags economically impossible combinations of liquidity, margins, and leverage. Why the card's concept fits: in the ISM model, `benford_analysis` and `financial_ratio_analysis` sit at **level 4**, mid-pyramid, and the model makes their dependency structure explicit — they cannot deliver detections on their own. `data_analysis` (level 3) supplies their inputs, `information_technology` (level 1, drive power 11) provides the scale to run them across millions of returns, and their findings flow onward to `fraud_detection` on the top level. A triage programme built from this structure therefore invests in the *chain*: infrastructure first, data pipelines second, digit tests third — and never buys a Benford tool before the data layer that feeds it exists. The model converts a statistical trick into a correctly sequenced operational capability, which is precisely what a cash-strapped audit director needs.

### 2.2 Sequencing a national anti-money-laundering reform
*(covers: the ISM layering method and the outcome factors)*

A ministry inherits an AML regime in disarray: outdated laws, no transaction-monitoring powers, siloed data, understaffed financial-investigation units. Everything seems urgent; the budget is not. The classic failure is funding glamorous detection tools first, then discovering they have no lawful data supply and no legal outlet for their findings. The card's driver-first ISM layering is a direct antidote: reforms are ordered by the pyramid, not by political noise. Level 1 — the base drivers — holds `accounting_standards`, `criminal_penal_law`, `criminology`, `information_technology`, and `legal_account_monitoring`: these are the foundations nothing else can compensate for, so they get funded first. Level 2–4 reforms (auditing standards, cloud platforms, data analysis, forensic analysis) only pay off once their prerequisites exist. The four outcome factors — fraud and financial-crime prevention and detection — sit on the final level precisely so nobody mistakes them for self-executing line items: they *emerge* from the chain. The model fits because it converts an expert's mental map into an explicit, checkable sequencing plan: each arrow is a "build this before that" claim, the peeling algorithm guarantees the ordering is internally consistent (no circular "A needs B needs A" reform traps), and the validation rules would name any ministry that tried to sneak a circular dependency into its reform catalogue.

### 2.3 Prioritising an anti-fraud investment portfolio with MICMAC
*(covers: MICMAC drive/dependence classification; employee monitoring; IT)*

A bank's head of fraud risk must split a fixed budget across fifteen candidate projects: a new AI screening engine, wider employee-monitoring coverage, a documentation system, training, cloud migration. Executives want evidence, not intuition. MICMAC-style classification gives each factor two numbers from the card's structure: **drive power** (how many factors it eventually influences) and **dependence power** (how many factors influence it). `information_technology` scores drive 11, dependence 0 — the purest driver in the model: almost nothing enables it, and it enables nearly everything, so infrastructure investment is the highest-leverage line item. `legal_documentation` shows drive 4 but dependence 10: it is a bottleneck that everything upstream funnels through — underfunding it starves the entire legal pathway. Outcome factors score drive 0, dependence 11–15: they absorb influence and must be *produced*, never bought directly. The concept fits because these two numbers turn a qualitative org-chart of tools into a leverage ranking that survives committee scrutiny; the median-split thresholds also adapt automatically if the bank extends the model with its own factors, as Exercise 1 demonstrates. And because `employee_monitoring` carries arrows to both prevention and detection, the ranking even reveals dual-purpose investments. One caution the model itself teaches: quadrant labels are relative to *this* board — re-centre the medians whenever the board changes.

### 2.4 Lawful account tracing in a corruption investigation
*(covers: legal account monitoring, criminal and penal law, forensic analysis)*

An anti-corruption agency suspects a procurement official of receiving kickbacks routed through relatives' accounts across three banks. The investigative problem is procedural, not merely technical: money can be followed only if the tracing is lawful, and evidence survives in court only if every step rests on a proper legal basis. The card's legal pathway encodes exactly this order. `legal_account_monitoring` is a level-1 base driver — the lawful power to watch account activity — and its arrows feed `interviewing_interrogation` (monitoring identifies *whom* to question) and `forensic_analysis` (monitoring supplies the fund-flow evidence). Meanwhile `criminal_penal_law`, also level 1, points at both `forensic_analysis` ("criminal law defines what forensic analysis must establish") and `legal_documentation`, ensuring the whole operation is aimed at the *legal elements of the offence* from day one rather than at a general fishing expedition. Only at the end of that chain do the detection outcomes — `fraud_detection` and `financial_crime_detection` — light up on the model's top level. The concept fits because the model is a process-compliance map: an investigator who follows its arrows cannot accidentally reverse the order — for example, by interrogating first and seeking monitoring authority later, which in real cases renders the earlier testimony contaminated and the later warrants suspect. The structure is the safeguard, and the runtime invariant checker keeps it honest.

### 2.5 Turning testimony into court-ready evidence
*(covers: criminology, interviewing and interrogation, legal documentation)*

In a multi-party fraud scheme, the people who talk to investigators rarely tell one coherent story: participants minimise, bystanders fragment, and ringleaders coach witnesses. The investigative problem is twofold — *how* to interview so that inconsistencies surface, and *how* to convert what is said into admissible evidence before memories and witnesses disappear. The card places `criminology` at level 1 feeding both `fraud_psychology` and `interviewing_interrogation`: theories of motive, rationalisation, and opportunity shape question design (why did this ordinarily honest manager falsify reports? who benefited quietly?), and MICMAC exposes the downstream bottleneck — `legal_documentation` carries dependence power 10, the most depended-on process factor in the model. Every upstream tool (audits, data analysis, monitoring, interviews, forensic analysis) routes its output through documentation before it can reach any outcome factor. The concept fits because it predicts a non-obvious staffing insight: the documentation team is *not* clerical overhead but the narrowest section of the whole legal funnel, and `interviewing_interrogation → legal_documentation` means a badly recorded interview poisons an otherwise perfect case. Investigation units that resource the funnel's narrow point — as the dependence count instructs — convert far more detections into convictions, which is exactly the kind of systemic effect the four top-level goal factors are meant to represent.

### 2.6 Designing insider-threat programmes with fraud psychology
*(covers: fraud psychology, employee monitoring tools, IT)*

Insider fraud — procurement kickbacks, expense abuse, data exfiltration — is the hardest class to control because the perpetrator holds legitimate access and knows the controls. Monitoring alone fails here: blanket surveillance drowns analysts in noise, erodes trust, and still misses the employee who never triggers a technical rule. The card's behavioural chain offers the design pattern. `criminology` (level 1) feeds `fraud_psychology`, whose arrows then point at both `employee_monitoring` ("fraud psychology informs the design of monitoring controls") and `fraud_prevention` directly. In practice this means monitoring is *aimed*: pressure signals (an employee in financial distress with override rights), rationalisation signals ("everyone pads expenses here"), and opportunity signals (unsegregated duties) come from the fraud-triangle logic the model encodes, and the technical layer — access logs, data-loss-prevention alerts, payment-system audits — implements the `information_technology → employee_monitoring` arrow. MICMAC then shows why the investment works twice over: `employee_monitoring` points at *both* `fraud_detection` and `fraud_prevention` ("monitoring deters insider misconduct"), so one well-designed programme is simultaneously a sensor and a deterrent. The concept fits because it explains, structurally, why behaviourally informed monitoring outperforms blanket surveillance — and why a monitoring programme sketched without the psychology layer produces cost without either outcome, a failure the pyramid makes visible before the budget is spent.

### 2.7 A cloud platform for multi-institution forensic analytics
*(covers: cloud-based tools, information technology, data analysis)*

Financial crime crosses institutional borders: one bank sees the deposits, an insurer the linked claims, a telecom the device fingerprints. Each institution holds a fragment, and on-premise tooling cannot join fragments at scale, under governance, and across jurisdictions. The technical card's technology chain describes the build order for the fix: `information_technology → cloud_based_tools → data_analysis`, with the cloud layer expanding "data analysis capacity and source coverage." The MICMAC numbers quantify the stakes: `cloud_based_tools` scores drive 9 with dependence only 1 — a driver, not a passenger. Practically, a consortium deploys a governed forensic platform where pooled (anonymised or privacy-protected) ledgers feed shared Benford tests, ratio screens, and network analysis; member institutions keep the legal layer local (`legal_documentation` and jurisdiction-specific rules) while the analytical layer scales jointly. The concept fits because the model warns what happens on failure: with dependence 1 and nine downstream dependents, a cloud outage disables the *entire* mid-pyramid analytical layer at once — a resilience requirement the architecture must own (redundancy, fallback batch processing) rather than discover during an incident. The same structure also guides procurement: standards and interfaces (level 1–2 items) are contracted before analytics licences, never after, because the pyramid shows analytics cannot function without its upstream enablers.

### 2.8 Standard-setting as financial-crime *prevention*
*(covers: accounting standards, auditing standards, legal documentation → prevention outcomes)*

A standard-setter asks an uncomfortable question: do accounting and auditing standards *prevent* fraud, or merely describe it afterwards? The card answers structurally. `accounting_standards` sits at level 1 and drives both `financial_ratio_analysis` (standards define the benchmark a ratio is judged against) and `auditing_standards` (they shape evidence expectations); `auditing_standards` in turn drives `forensic_analysis` and `legal_documentation`; and documentation carries explicit arrows to `fraud_prevention` and `financial_crime_prevention` — "proper legal documentation strengthens deterrence and prevention." Read as a whole, the model claims prevention is *manufactured* by a long chain that begins with the humble definition of honest reporting, and that a vague or gamed standard degrades every downstream link's ability to deter. Why the concept fits: this is precisely the kind of claim that is invisible without structure. "Standards prevent fraud" sounds like a slogan; the ISM pyramid turns it into an auditable mechanism with named intermediaries, and MICMAC's dependence counts let the standard-setter see which intermediaries (documentation, audit practice) would quietly absorb the damage of a weak standard. The same reading supports impact evaluation: if standards reform is the intervention, the model names the measurable mediators to track along the way, from ratio benchmarks all the way up to the two prevention outcome factors.

### 2.9 Teaching forensic accounting — and porting the model across jurisdictions
*(covers: the executable reference model, validation rules, extensibility, provenance fields)*

An educator must sequence a forensic-accounting syllabus, and a consultant wants to reuse an Iran-grounded model in another country whose laws, account-monitoring powers, and data infrastructure differ. Both problems are served by the card's decisive enhancement: the model is *executable*. Students do not memorise a published diagram; they instantiate it, break it (the 11 edge cases), extend it (Exercise 1 adds an AI screening tool and re-declares the expected factor count), weight it (Exercise 2 attaches expert confidences), and stress-test it (Exercise 3 proves layering invariants on seeded random graphs). For the consultant, the provenance fields (`jurisdiction`, `source`) and validation rules make transfer *disciplined*: legal factors occupy level 1, so a port starts there — replace `criminal_penal_law` and `legal_account_monitoring` with the target jurisdiction's instruments, re-run `validate_invariants()`, and the model refuses to drift silently (unknown endpoints, wrong counts, and outcome factors with outgoing edges are all caught by name). The concept fits because code-enforced invariants turn "we adapted the model" from a claim into a checklist: every adaptation either passes validation or names exactly which rule it broke, and every classroom run prints the same six-level pyramid that the original experts defended. That is a far safer artefact to hand a regulator, a student, or a ministry than a static figure copied from a paper.

---

## 3. Questions This Module Answers (categorised)

### 3.1 Foundations and terminology
1. What is Interpretive Structural Modeling (ISM), in plain words?
2. What is a *factor*, and what makes one a **driver**, **process**, or **outcome**?
3. What does a directed relationship mean here, and why does direction matter?
4. What is *reachability*, and how is it different from a direct link?
5. What are ISM *levels*, and how does the "peeling" rule compute them?
6. What is MICMAC, and what do **drive power** and **dependence power** measure?
7. What are the four MICMAC quadrants (driver, linkage, dependent, autonomous), and how are their thresholds chosen?

### 3.2 The reference model itself
8. What are the 19 factors, and how are they grouped into the four domains?
9. Which factors are base drivers (level 1), and why those five?
10. Why must the four outcome factors be **sinks** (have no outgoing relationships)?
11. Which factor has the highest drive power (11), and what does that mean practically?
12. Why is `legal_documentation` the most depended-on process factor (dependence 10)?
13. What role does `criminology` play if it is neither a tool nor a goal?
14. How many relationships does the model contain, and what does each claim?

### 3.3 Method and interpretation
15. How does peeling guarantee that every relationship "climbs the pyramid" (source level < target level)?
16. What happens if the relationship graph contains a **cycle**, and how is it handled?
17. Why can adding a single factor re-classify another factor's MICMAC category (medians re-centre)?
18. What is the difference between the expert-assigned `role` field and the *computed* ISM level (e.g., `cloud_based_tools`: role = driver, level = 2)?
19. How does this simplified, reachability-based MICMAC differ from the full matrix-multiplication MICMAC?
20. What does an edge `strength` below 1.0 mean, and how is it used (Exercise 2)?

### 3.4 Engineering (pydantic, DRY, validation)
21. Why are `Edge` and `Factor` *frozen* pydantic models?
22. What is the difference between **hard** validation (pydantic, at construction) and **soft** validation (`validate_invariants()`), and when is each needed?
23. Where exactly does DRY appear in the design?
24. How is reproducibility guaranteed without relying on global random state?
25. Which edge cases are covered — duplicates, unknown endpoints, wrong types, out-of-range strengths, empty model, cycles, self-loops, single node, extreme size?
26. Why does direct list mutation bypass pydantic, and why does the soft checker still catch it?

### 3.5 Data and scope
27. What datasets does this module use, and why is no download needed?
28. In what sense is the 19-factor model itself "data", and what is its schema?
29. How are the synthetic stress-test graphs generated, and why are they guaranteed acyclic?
30. What are the model's jurisdiction and scope limits, and how would I port it elsewhere?
31. Which outputs are exact, and which require tolerances?

---

## 4. Assumptions

1. **Environment.** Python 3.10+ (verified on 3.12.16, Linux); pydantic ≥ 2.0 (verified 2.12.5 — **pydantic v1 will not work**, its API differs); numpy ≥ 1.24 (2.1.3); pandas ≥ 2.0 (2.2.3); matplotlib ≥ 3.7 (3.9.2).
2. **Source of truth.** The technical card is authoritative: the 19 factors, four domains, factor roles, and all 31 relationships (with their rationales) are transcribed from it; nothing was added or removed. Factor descriptions are the card's own.
3. **Citation honesty.** The cited publication (DOI `10.61838/msesj.276`) was **not independently retrieved or verified** for this module; the citation is reproduced from the card. The publication's licence terms were not checked — treat the encoded model here as an educational paraphrase and cite the paper for the original.
4. **Layering convention.** "Driver-first": level 1 = most-upstream drivers (bottom of the pyramid). Some ISM literature numbers levels the other way (goals = level 1); this module follows the card's convention and states it to avoid confusion.
5. **MICMAC variant.** The card's *simplified* MICMAC is implemented: binary, unweighted transitive reachability with a **median split** — not the full direct-influence matrix multiplication of academic MICMAC. Labelled "MICMAC-style" accordingly.
6. **Reachability semantics.** A factor's reach set excludes the factor itself; self-loops and duplicate edges are rejected at construction.
7. **Outcome-sink enforcement is deliberately soft.** Per the card's `validate()`, the outcome-sink rule returns a diagnostic list rather than raising at construction — which also lets the EdgeCaseSuite construct a deliberate violation and demonstrate detection (case 4).
8. **The 19-count is a reference invariant with a designed extension point.** `expected_factor_count` defaults to 19; extensions must re-declare it (Exercise 1 sets 20) — this is the card's "extensible with jurisdiction-specific factors" promise, made type-safe.
9. **No tabular dataset is used or fabricated.** The lesson models *structure*, not statistics. Benford or ratio micro-data exercises would require real ledgers, which are not invented here (see §5).
10. **Determinism and tolerances.** All analytical outputs are exact and reproducible. Floating-point comparisons use tolerance **1e-9** (Exercise 2). *Timings* (Exercise 3, edge case 11) are machine-dependent — expect the growth **trend**, not fixed values.
11. **Scope.** Educational reference implementation; not legal or accounting advice. The model is jurisdiction-specific (Iran, per the card); cross-jurisdiction transferability is exercised, not claimed.
12. **Interpretation of an ambiguous instruction.** "Use cases … for each of the items given in the technical card" is read as: use cases that *collectively cover* every card item (all 15 tools, 4 outcomes, and the method), rather than 200-250 words separately for each of the 19 factors.
13. **Figures.** Saved to the current directory by default (`ISM_FIGURE_DIR` overrides); `plt.show()` runs only under an interactive matplotlib backend (`ISM_NO_SHOW` forces it off).

---

## 5. Source Datasets

### 5.1 Dataset A — the forensic-accounting ISM reference model (primary)

| Property | Value |
|---|---|
| Origin | Technical card; expert-derived ISM model grounded in the Iranian context (citation in §4.3) |
| Type / size | Structural "dataset": **19 factors, 31 relationships, 4 domains** |
| Access | Encoded in code — `build_reference_model()` in the module. **No download; fully offline.** |
| Schema (factors) | `id` (string PK), `name` (string), `domain` (enum: accounting / legal / technology_behavior / outcome), `role` (enum: driver / process / outcome), `description` (string) |
| Schema (relationships) | `source` (FK → factors.id), `target` (FK → factors.id), `strength` (float 0–1, default 1.0), `rationale` (string), `evidence` (string, default `expert_ISM`) |
| Licence | Not verified (see §4.3) — cite the source publication; the code here is an educational encoding |

Domain sizes: accounting 6, legal 6, technology/behaviour 3, outcome 4 — the four outcome factors are sinks by construction.

### 5.2 Dataset B — synthetic stress-test DAGs (secondary, seeded)

Generated locally by `generate_synthetic_ism(n_factors, edge_probability, seed)` — **no external source, nothing fabricated.** Acyclicity is guaranteed by only allowing edges from a lower index to a higher index; a local `random.Random(seed)` (no global state) makes repeated calls bit-for-bit identical. The module's reproducibility demo proves: seed 42 twice → identical graphs; seed 43 → different.

```python
# From the module (verbatim) - synthetic data generation with a fixed seed:
def generate_synthetic_ism(n_factors: int, edge_probability: float,
                           seed: int = SEED) -> DirectedGraph:
    """Random DAG for stress-testing; same seed => identical graph."""
    rng = random.Random(seed)                       # local RNG: no global state
    labels = [f"synthetic_factor_{i:02d}" for i in range(n_factors)]
    edges = [Edge(source=labels[i], target=labels[j],
                  rationale=f"synthetic stress-test edge (seed={seed})")
             for i in range(n_factors)
             for j in range(i + 1, n_factors)       # i < j => acyclic by construction
             if rng.random() < edge_probability]
    return DirectedGraph(nodes=labels, edges=edges)
```

### 5.3 Dataset C — the Cookie-Shop toy model (educational)

6 factors and 7 relationships telling a five-year-old's story (cameras, rules book, number checking, asking questions → catching the thief, no more stolen cookies). Built by `build_eli5_toy_model()`; used only in the ELI5 walkthrough (§7).

### 5.4 What is deliberately *not* used

No scikit-learn / UCI / Kaggle download is used, because the lesson models causal *structure* rather than fitting statistical models. Real transaction ledgers (needed for hands-on Benford or ratio exercises) are confidential almost by definition; this module **does not fabricate** dataset names, URLs, or metrics, and points learners to their own institution's governed data for those follow-ups.

---

## 6. Working Code

**All module code lives in one documented file:** [`ism_forensic_accounting_learning_module.py`](ism_forensic_accounting_learning_module.py) (~1,900 lines with docstrings and inline `why` comments). The excerpts below show the load-bearing design; run the file to execute everything.

### 6.1 Foundational concepts, implemented once (DRY) with pydantic

| Term (jargon defined) | ELI5 | Implementation (single source) |
|---|---|---|
| **Factor** | One sticky note on the detective board | `Factor` (frozen pydantic model) |
| **Relationship / edge** | One piece of red string, with a note saying why | `Edge` (frozen; validates IDs, no self-loops, strength ∈ [0,1]) |
| **Directed graph (DAG)** | The whole board: notes + one-way strings; "acyclic" = no dog chasing its tail | `DirectedGraph` (pydantic; unique nodes, known endpoints, no duplicate edges) |
| **Adjacency** | Who each note points to *directly* | `DirectedGraph.adjacency()` / `.adjacency_matrix()` |
| **Reachability** | Who each note eventually pushes through chains of strings (excluding itself) | `DirectedGraph.reachability()` (iterative DFS — no recursion limit) |
| **ISM level (peeling)** | Floors of the pyramid: level 1 = notes nothing else pushes on | `DirectedGraph.topological_layers()` → `ForensicAccountingModel.ism_layers()` |
| **Drive power** | How many notes this note eventually pushes | `DirectedGraph.drive_power()` |
| **Dependence power** | How many notes eventually push *on* this note | `DirectedGraph.dependence_power()` |
| **MICMAC quadrant** | Engine / bridge / result / lone wolf, split at the medians | `DirectedGraph.micmac()` → `MICMACEntry` (frozen dataclass) |
| **Sink (outcome-sink)** | A goal note: it receives strings but never sends any | `ForensicAccountingModel.validate_invariants()` rule 4 |
| **Invariant** | A rule the board must obey, checkable any time | `validate_invariants()` (soft list) + pydantic validators (hard) |
| **Hard vs soft validation** | Bouncer at the door (rejects malformed input instantly) vs inspector walking the floor (catches rule breaks even after mutation) | pydantic `ValidationError` vs `List[str]` diagnostics |
| **Median split** | Line the scores up; the middle value divides "strong" from "weak" | `median()` helper (even counts average the middle pair) |
| **Strength / confidence** | How much we trust one piece of string (1.0 = certain) | `Edge.strength`; used by Exercise 2's strongest-path search |
| **Reproducibility (seed)** | Same recipe book number → same cake, every time | `generate_synthetic_ism(..., seed)` with a local `random.Random(seed)` |

### 6.2 Architecture

```
FOUNDATION (pydantic, generic, written ONCE ........................ DRY)
  Edge (frozen) · Factor (frozen) · DirectedGraph
      adjacency · reachability · topological_layers · drive/dependence · micmac
                        ▲ reused by
DOMAIN MODEL (pydantic)
  ForensicAccountingModel  - 19 factors + 31 relationships + provenance
      hard validators (unique IDs, known endpoints)
      soft invariants (count==19, outcome-sink, domain/role consistency)
                        ▲ reused by
APPLICATIONS
  HappyPathDemo · EdgeCaseSuite (11 cases) · ExpectedOutcomeVerifier
  ELI5Walkthrough (toy) · ModuleVisualizer (4 figures)
  Exercises file: Exercise1/2/3Solution (imports everything above)
```

### 6.3 Key excerpt — the foundation class (frozen value objects + graph rules)

```python
class Edge(BaseModel):
    """One directed relationship source -> target (the card's Relationship)."""
    model_config = ConfigDict(frozen=True)          # a judgement is never edited in place

    source: str
    target: str
    strength: float = Field(default=1.0, ge=0.0, le=1.0)   # expert confidence 0..1
    rationale: str = "expert ISM judgement"
    evidence: str = "expert_ISM"

    @field_validator("source", "target")
    @classmethod
    def _identifier_non_empty(cls, value: str) -> str:
        if not value or not value.strip() or any(ch.isspace() for ch in value):
            raise ValueError(f"factor id must be non-empty, whitespace-free, got {value!r}")
        return value

    @model_validator(mode="after")
    def _no_self_loop(self) -> "Edge":
        if self.source == self.target:               # a factor cannot "help itself"
            raise ValueError(f"self-loop not allowed: {self.source!r}")
        return self


class DirectedGraph(BaseModel):
    """Validated directed graph; EVERY graph algorithm lives here once (DRY)."""
    nodes: List[str]
    edges: List[Edge]

    @model_validator(mode="after")
    def _structure_is_valid(self) -> "DirectedGraph":
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("graph nodes must be unique")
        known, seen = set(self.nodes), set()
        for e in self.edges:
            if e.source not in known or e.target not in known:
                raise ValueError(f"edge references unknown node: {e.source!r} -> {e.target!r}")
            if (e.source, e.target) in seen:
                raise ValueError(f"duplicate edge not allowed: {(e.source, e.target)}")
            seen.add((e.source, e.target))
        return self
```

### 6.4 Key excerpt — driver-first ISM layering (the peeling rule)

```python
def topological_layers(self) -> List[Tuple[str, ...]]:
    """Level 1 = nodes with no incoming edge from the remaining nodes."""
    remaining = set(self.nodes)
    layers: List[Tuple[str, ...]] = []
    while remaining:
        pushed = {e.target for e in self.edges
                  if e.source in remaining and e.target in remaining}
        engines = sorted(n for n in remaining if n not in pushed)
        if not engines:                     # every remaining node is pushed by
            raise ModelCycleError(...)      # another -> a cycle; refuse to guess
        layers.append(tuple(engines))
        remaining.difference_update(engines)
    return layers
```

### 6.5 Key excerpt — the soft invariant checker (the card's `validate()`, made mutation-proof)

```python
def validate_invariants(self) -> List[str]:
    errors: List[str] = []
    ids = self.factor_ids()

    # Rule 1: the published reference size (extension point: re-declare to extend)
    if self.expected_factor_count is not None and len(ids) != self.expected_factor_count:
        errors.append(f"Expected {self.expected_factor_count} factors, found {len(ids)}")

    # Rules 2-3: uniqueness and endpoints re-checked here because pydantic cannot
    # intercept list.append - the soft checker must survive direct mutation.
    ...
    # Rule 4: OUTCOME-SINK - prevention/detection are results, never causes.
    for r in self.relationships:
        if r.source in outcome_ids:
            errors.append(f"Outcome factor {r.source!r} must be a sink ...")
    # Rule 5: domain OUTCOME <-> role OUTCOME consistency.
    return errors
```

### 6.6 Key excerpt — one edge case and the shared runner (the single try/except seam)

```python
def _case_outcome_outgoing_edge(self) -> str:
    base = build_reference_model()
    bad = Edge(source="fraud_detection", target="data_analysis",
               rationale="deliberate rule violation: an outcome cannot cause tools")
    model = ForensicAccountingModel(factors=base.factors,
                                    relationships=[*base.relationships, bad],
                                    expected_factor_count=19)
    errors = model.validate_invariants()
    assert any("sink" in e for e in errors), "outcome-sink rule not detected"
    return f"invariant checker flagged: {errors[0]}"

def run(self) -> List[CheckResult]:
    results = []
    for name, handler, expected in self.cases():      # (name, handler, expected exc | None)
        try:
            detail = handler()
            results.append(CheckResult(name, expected is None, detail if expected is None
                                       else f"expected {expected.__name__} but nothing was raised"))
        except Exception as exc:
            ok = expected is not None and isinstance(exc, expected)
            results.append(CheckResult(name, ok, "rejected as expected: ..." if ok
                                       else f"UNEXPECTED {type(exc).__name__}: {exc}"))
    return results
```

### 6.7 Reproducibility

The analytical core is **deterministic** (no randomness in layering or MICMAC), and the only randomness — synthetic stress graphs — is governed by explicit seeds on a *local* `random.Random` instance, so no global state can perturb results. Module import also fixes `SEED = 42` for symmetry with the curriculum. Every quoted number in §9 was produced by the exact run recorded in §0's environment.

---

## 7. ELI5 Code Walkthrough (toy data, narrated)

`ELI5Walkthrough` (in the module file) runs the *same* pydantic foundation on a six-factor Cookie-Shop toy model and narrates every step in five-year-old language. The full printed narration from the verified run:

```text
Once upon a time, cookies kept disappearing from the Cookie Shop...
We will build a tiny detective board to see what helps catch the thief
and what helps stop the stealing for good - the SAME rules as the big
19-factor board the grown-ups use for financial crimes.

STEP 1 - Our puzzle pieces (the FACTORS)
  * Security cameras [technology_behavior] - Watch the cookie room all day.
  * The rules book [legal] - Shop rules that say stealing is wrong and set the punishment.
  * Number checking [accounting] - Look at the cookie-count list for weird numbers.
  * Asking questions [legal] - Talk to people and spot funny stories.
  * Catching the thief [outcome] - Find out who took the cookies.
  * No more stolen cookies [outcome] - The cookie jar stays full from now on.

STEP 2 - Our 'this helps that' strings (the RELATIONSHIPS)
  * cameras --helps--> number_checking  (because the camera footage helps check whether the counts match what we saw.)
  * cameras --helps--> catching_thief  (because camera footage shows who took the cookies.)
  * rules_book --helps--> asking_questions  (because the rules tell us which questions to ask.)
  * rules_book --helps--> no_more_stolen_cookies  (because clear rules scare people away from stealing.)
  * number_checking --helps--> catching_thief  (because weird numbers point at the thief.)
  * asking_questions --helps--> catching_thief  (because funny stories reveal the thief.)
  * number_checking --helps--> no_more_stolen_cookies  (because checking the numbers often keeps everyone honest.)

STEP 3 - Finding the engines (peeling the board floor by floor)
  Rule: a piece goes on the NEXT floor up if no remaining piece pushes on it.
  LEVEL 1: cameras, rules_book
  LEVEL 2: asking_questions, number_checking
  LEVEL 3: catching_thief, no_more_stolen_cookies

STEP 4 - Counting the pushes (this is called MICMAC)
  'pushing power' = how many pieces this piece eventually pushes (drive)
  'pulled power'  = how many pieces eventually push ON it (dependence)
  * asking_questions: pushes 1, pulled by 1 -> a RESULT - mostly gets pushed
  * cameras: pushes 3, pulled by 0 -> a strong ENGINE - pushes lots, hardly gets pushed
  * catching_thief: pushes 0, pulled by 4 -> a RESULT - mostly gets pushed
  * no_more_stolen_cookies: pushes 0, pulled by 3 -> a RESULT - mostly gets pushed
  * number_checking: pushes 2, pulled by 1 -> a BRIDGE - pushes lots AND gets pushed
  * rules_book: pushes 3, pulled by 0 -> a strong ENGINE - pushes lots, hardly gets pushed

STEP 5 - The moral of the board
  The goal pictures (catching the thief, no more stolen cookies) sit at the
  TOP: nothing they do helps other pieces, because they ARE the point.
  The engines (cameras, the rules book) sit at the BOTTOM: they get every
  other piece moving.  That pyramid is the ISM map of the Cookie Shop!

  Toy-model rule check: all rules respected
```

*(The toy model's median split uses its own medians — drive median 1.5, dependence median 1.0 — which is why `asking_questions` (1, 1) lands in DEPENDENT here: with six values, both middle dependence scores are 1. A nice live lesson that thresholds are relative to the board.)*

---

## 8. Visualization (exact file names)

All figures are written by `ModuleVisualizer` into the figure directory (default: current directory; `ISM_FIGURE_DIR` overrides) **and** displayed when an interactive backend is available. Axes, titles and legends are labelled on every panel; layouts derive only from sorted model data, so figures are reproducible.

**File: `fig_1_input_graph.png`** — *(a) the example input.* The 19 factors on a circle, clustered and coloured by domain (blue accounting, orange legal, green technology/behaviour, red outcome), with all 31 arrows and a domain legend.

![Figure 1 - input graph](fig_1_input_graph.png)

**File: `fig_2_processing_steps.png`** — *(b) the processing steps*, three panels: (b1) the 19×19 **adjacency matrix** (rows = source, columns = target, every factor labelled); (b2) the **transitive reachability matrix** (direct + indirect influence — visibly denser); (b3) the **ISM peeling** bar chart: how many factors resolve at each of the 6 levels (5, 4, 2, 3, 1, 4).

![Figure 2 - processing steps](fig_2_processing_steps.png)

**File: `fig_3_ism_hierarchy.png`** — *(c) the resulting outcome (pyramid).* The driver-first ISM hierarchy: level 1 base drivers at the bottom, the four outcome factors on top, arrows for all 31 relationships, nodes coloured by domain.

![Figure 3 - ISM hierarchy](fig_3_ism_hierarchy.png)

**File: `fig_4_micmac.png`** — *(c) the resulting outcome (classification).* MICMAC scatter: x = dependence power, y = drive power, dashed/dotted median lines (dependence = 2, drive = 5), four quadrant labels (AUTONOMOUS / DRIVER / LINKAGE / DEPENDENT), points coloured by category, every factor annotated.

![Figure 4 - MICMAC](fig_4_micmac.png)

---

## 9. Expected Outcomes (per scenario — all verified on the reference run)

Everything below is **deterministic**: a correct run on the §0 environment reproduces these values exactly (no tolerances needed; float tolerance 1e-9 applies only to Exercise 2; timings are the one machine-dependent output).

### 9.1 Happy path
- Model card: `jurisdiction='Iran'`, factors = **19**, relationships = **31**, source = the card's citation.
- Domain census: accounting **6**, legal **6**, outcome **4**, technology_behavior **3**.
- Validation: **OK (0 invariant violations)**.
- Strongest driver: `information_technology` (drive = **11**, dependence = **0**); most depended-on: `fraud_detection` (dependence = **15**); all 4 outcomes isolated on level 6: **True**.

**ISM layers (exactly 6 levels, exact membership):**

| Level | Factors |
|---|---|
| 1 (base drivers) | accounting_standards, criminal_penal_law, criminology, information_technology, legal_account_monitoring |
| 2 | auditing_standards, cloud_based_tools, fraud_psychology, interviewing_interrogation |
| 3 | data_analysis, employee_monitoring |
| 4 | benford_analysis, financial_ratio_analysis, forensic_analysis |
| 5 | legal_documentation |
| 6 (outcomes) | financial_crime_detection, financial_crime_prevention, fraud_detection, fraud_prevention |

**MICMAC classification (19 rows — medians: drive 5, dependence 2):**

| factor | drive | dependence | category |
|---|---|---|---|
| accounting_standards | 8 | 0 | driver |
| auditing_standards | 6 | 1 | driver |
| benford_analysis | 1 | 3 | dependent |
| cloud_based_tools | 9 | 1 | driver |
| criminal_penal_law | 6 | 0 | driver |
| criminology | 8 | 0 | driver |
| data_analysis | 8 | 2 | linkage |
| employee_monitoring | 2 | 3 | dependent |
| financial_crime_detection | 0 | 11 | dependent |
| financial_crime_prevention | 0 | 11 | dependent |
| financial_ratio_analysis | 1 | 4 | dependent |
| forensic_analysis | 5 | 7 | linkage |
| fraud_detection | 0 | 15 | dependent |
| fraud_prevention | 0 | 13 | dependent |
| fraud_psychology | 3 | 1 | autonomous |
| information_technology | 11 | 0 | driver |
| interviewing_interrogation | 5 | 2 | linkage |
| legal_account_monitoring | 7 | 0 | driver |
| legal_documentation | 4 | 10 | dependent |

Category census: **7 driver, 3 linkage, 8 dependent, 1 autonomous**.

### 9.2 Built-in self-verification
`ExpectedOutcomeVerifier` runs **23 assertions** and prints `PASS` per line: 0 invariant violations; 19 factors / 31 relationships; 6 levels with the exact membership above; every relationship climbs the pyramid; all outcomes on the final level; the seven MICMAC spot checks of §9.1; the census; and the toy model's 3 levels (level 1 = {cameras, rules_book}). Any mismatch raises `AssertionError` with the failed list.

### 9.3 Edge cases and failure scenarios (11/11 PASS)

| # | Scenario | Expected behaviour |
|---|---|---|
| 1 | Duplicate factor ID at construction | `pydantic.ValidationError` (hard rejection) |
| 2 | Duplicate ID after direct `list.append` | caught by the **soft** invariant checker ("Expected 19 factors, found 20" + not-unique) |
| 3 | Relationship to a non-existent factor | `pydantic.ValidationError` |
| 4 | Outcome factor with an outgoing edge | construction OK; invariant checker flags "must be a sink" |
| 5 | Wrong types (int ID, empty name, bogus enum, non-list factors) | all 5 malformed payloads rejected |
| 6 | Strength 2.5 / −0.1 / "very strong" | all rejected by `Field(ge=0, le=1)` |
| 7 | Empty model | `layers=[]`, `micmac=[]`, no crash; with default count rule: "Expected 19 factors, found 0" |
| 8 | Directed cycle a→b→c→a | `ModelCycleError` during layering (never a guess) |
| 9 | Self-loop edge | `pydantic.ValidationError` at construction |
| 10 | Single isolated node | one layer `('lonely',)`; drive 0, dependence 0; category "linkage" — a documented median-split quirk for tiny graphs |
| 11 | 200-node synthetic DAG (p=0.2, seed 42) | 4,051 edges → 57 levels; every node placed exactly once; ~13 ms layering (machine-dependent) |

### 9.4 ELI5 walkthrough
Exactly the output of §7: 6 factors, 7 strings, 3 levels, engines = cameras & rules_book, goals on top, rule check clean.

### 9.5 Figures
Exactly four files created — `fig_1_input_graph.png`, `fig_2_processing_steps.png`, `fig_3_ism_hierarchy.png`, `fig_4_micmac.png` — each with the content of §8.

### 9.6 Reproducibility demo
Seed 42 vs seed 42: **identical** edge lists (20 edges at n=12, p=0.25); seed 42 vs seed 43: **different**. Status PASS.

---

## 10. Exercises (attempt with hints — full solutions in the companion file)

### Exercise 1 — Extend the model (model-as-code)
Add a new forensic tool factor of your choice (e.g., `ai_transaction_screening`, domain `technology_behavior`, role `driver`) with 3–4 justified relationships, then re-derive layers and MICMAC.
**Hints:** (1) the invariant checker will complain about the count — look for the designed extension point (`expected_factor_count`) and re-declare it; (2) decide what must point *to* your factor if you want it above level 1 — remember IT is the only level-1 technology node; (3) predict your factor's level *before* running, then check; (4) watch for MICMAC re-classifications of *existing* factors — why can adding one node move the medians?

### Exercise 2 — Weighted influence (the card's "expert weights / confidence scores")
Replace hop-counting with a **strongest-path confidence**: the confidence of a path is the *product* of its edge strengths, and a factor's influence is the sum of strongest-path confidences to all reachable factors.
**Hints:** (1) maximising a product = minimising a sum of `−log(strength)` — one Dijkstra gives all strongest paths at once; (2) free test oracle: with all strengths at the card's default 1.0, your weighted influence must equal drive power **exactly** (assert within 1e-9); (3) weaken two or three edges and verify that only factors whose paths use them lose influence — hand-compute one expected value first.

### Exercise 3 — Synthetic stress test (reproducibility, invariants, timing)
Using `generate_synthetic_ism`, verify across sizes (50, 100, 200) and seeds (42, 43, 44): (a) the same seed always rebuilds the identical graph; (b) after layering, every edge satisfies `level[source] < level[target]`; (c) every node is placed in exactly one level; (d) runtime grows with size.
**Hints:** (1) why does restricting edges to `i < j` make cycles impossible?; (2) time layering and MICMAC separately with `time.perf_counter()`; (3) do **not** assert fixed milliseconds — machines differ; assert the *trend* and report the rest.

---

## 11. Exercise Solutions (companion file)

[`ism_forensic_accounting_exercises.py`](ism_forensic_accounting_exercises.py) solves all three exercises with classes (`Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution`), full docstrings, verification methods, and figures — importing the foundation from the module file (DRY; keep both files in the same folder). Verified outcomes from the reference run:

- **Exercise 1** — extended model: **20 factors, 35 relationships, 0 violations**; the AI tool lands on **level 2** (drive 9, dependence 1, category **driver**); **no existing factor changes level**; the re-centred medians re-classify `interviewing_interrogation` from *linkage* → *driver*. Figure: **`fig_ex1.png`** (before/after pyramids, new factor ringed in red).
- **Exercise 2** — with default strengths, weighted influence **equals drive power for all 19 factors** (tolerance 1e-9); with three weakened links (cloud→data 0.5, data→forensic 0.8, legal_doc→fraud_detection 0.6): `information_technology` drops **11.0 → 10.2**, `cloud_based_tools` **9.0 → 4.0**, while `accounting_standards` stays **8.0** — path specificity proven. Figure: **`fig_ex2.png`**.
- **Exercise 3** — all 9 seeded graphs: **reproducible, edge-ordered, complete coverage** (e.g., n=200/seed 42: 4,051 edges → 57 levels); mean total time grows **~1.0 ms (n=50) → ~45.3 ms (n=200)** on the reference machine (machine-dependent — trend only). Figure: **`fig_ex3.png`**.

---

## 12. Limitations & Honest Notes

- The source publication was not independently retrieved; the model is an educational encoding of the technical card (§4.3). The card is the source of truth for the factor set.
- The MICMAC here is the card's simplified reachability + median-split variant, not full matrix-multiplication MICMAC (§4.5).
- The model is jurisdiction-specific (Iran, per the card); nothing here claims legal validity in any jurisdiction, and the educational code is not professional advice.
- Median-split classifications are *relative to the current board*: adding or removing factors re-centres the thresholds (observed live in Exercise 1 and the toy model).
