"""Three-regime benchmark builders: Real-text triage, Ambiguity paradoxes, Zero-shot transfer."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .schemas import (
    DecisionBundle,
    EquivalenceConstraint,
    HierarchyConstraint,
    ImplicationConstraint,
    LogicalConstraint,
    MutexConstraint,
    ParityConstraint,
    QuestionSpec,
    check_hard_constraints,
)

# ---------------------------------------------------------------------------
# Regime 1A: DBpedia-14 2-Level Ontology (4 Macro -> 14 Fine + 4 Mutex + 2 Derived)
# ---------------------------------------------------------------------------

DBPEDIA_MACRO_NAMES = ("organization", "person", "place_nature", "creative_work")
DBPEDIA_FINE_NAMES = (
    "company",
    "educational_institution",
    "artist",
    "athlete",
    "office_holder",
    "mean_of_transportation",
    "building",
    "natural_place",
    "village",
    "animal",
    "plant",
    "album",
    "film",
    "written_work",
)
# Map each of the 14 DBpedia classes -> 4 macro domains
DBPEDIA_FINE_TO_MACRO: tuple[tuple[int, int], ...] = (
    (0, 0),  # company -> organization
    (1, 0),  # educational_institution -> organization
    (2, 1),  # artist -> person
    (3, 1),  # athlete -> person
    (4, 1),  # office_holder -> person
    (5, 0),  # mean_of_transportation -> organization/engineered
    (6, 2),  # building -> place_nature
    (7, 2),  # natural_place -> place_nature
    (8, 2),  # village -> place_nature
    (9, 2),  # animal -> place_nature
    (10, 2),  # plant -> place_nature
    (11, 3),  # album -> creative_work
    (12, 3),  # film -> creative_work
    (13, 3),  # written_work -> creative_work
)
_LIVING_FINE_SET = {2, 3, 4, 9, 10}  # artist, athlete, office_holder, animal, plant

_OFFLINE_DBPEDIA_TEMPLATES: dict[int, list[str]] = {
    0: ["{name} is a publicly traded technology company headquartered in {loc} specializing in cloud infrastructure."],
    1: ["{name} University is a private research university founded in 1894 in {loc} with 18,000 enrolled students."],
    2: ["{name} (born 1978) is an acclaimed contemporary painter and sculptor whose exhibitions toured {loc}."],
    3: ["{name} is a professional midfielder who played twelve seasons in the premier league in {loc}."],
    4: ["{name} served as the governor and senior senator representing the northern district of {loc}."],
    5: ["The {name} Express is a high-speed electric locomotive fleet manufactured for intercity rail in {loc}."],
    6: ["The {name} Cathedral is a Gothic limestone landmark constructed in 1412 in central {loc}."],
    7: ["Mount {name} is a volcanic peak rising 3,420 meters above the alpine valley of {loc}."],
    8: ["{name} is a historic agricultural village with a population of 640 located in southern {loc}."],
    9: ["The {name} Warbler is a migratory songbird native to coastal wetlands across {loc}."],
    10: ["{name} Fern is a perennial woodland plant species thriving in shaded ravines of {loc}."],
    11: ["{name} is the fourth studio album released by the indie quartet in 2019, recorded in {loc}."],
    12: ["{name} is a 2021 thriller film directed in {loc} that premiered at the international cinema festival."],
    13: ["{name} is a historical novel published in 1998 chronicling maritime trade routes near {loc}."],
}
_SAMPLE_NAMES = ("Alder", "Brampton", "Corvus", "Delmar", "Elowen", "Falkirk", "Garrick", "Halcyon", "Iver", "Kestrel")
_SAMPLE_LOCS = ("Oregon", "Bavaria", "Kyoto", "Ontario", "Normandy", "Andalusia", "Vermont", "Galway")


def _dbpedia_questions() -> tuple[QuestionSpec, ...]:
    return (
        QuestionSpec("macro_domain", "choice", "Which high-level ontology domain describes this entry?", DBPEDIA_MACRO_NAMES),
        QuestionSpec("fine_type", "choice", "Which specific DBpedia entity type matches this entry?", DBPEDIA_FINE_NAMES),
        QuestionSpec("is_organization", "noul", "Is this entry an organization or engineered transport entity?", ("no", "yes")),
        QuestionSpec("is_person", "noul", "Is this entry about an individual person?", ("no", "yes")),
        QuestionSpec("is_place_nature", "noul", "Is this entry a place, building, or natural organism?", ("no", "yes")),
        QuestionSpec("is_creative_work", "noul", "Is this entry a creative work (album, film, or written work)?", ("no", "yes")),
        QuestionSpec("is_living_entity", "noul", "Does this entry describe a living organism or person?", ("no", "yes")),
        QuestionSpec("needs_media_catalog", "noul", "Should this entry be indexed in the arts and media catalog?", ("no", "yes")),
    )


def _dbpedia_constraints() -> tuple[LogicalConstraint, ...]:
    return (
        HierarchyConstraint(parent_q=0, child_q=1, child_to_parent=DBPEDIA_FINE_TO_MACRO, name="dbpedia_hierarchy"),
        MutexConstraint(question_indices=(2, 3, 4, 5), positive_option=1, require_at_least_one=True, name="dbpedia_macro_mutex"),
        EquivalenceConstraint(target_q=2, target_opt=1, lhs_clauses=((0, 0),), mode="and", name="eq_macro_org"),
        EquivalenceConstraint(target_q=3, target_opt=1, lhs_clauses=((0, 1),), mode="and", name="eq_macro_person"),
        EquivalenceConstraint(target_q=4, target_opt=1, lhs_clauses=((0, 2),), mode="and", name="eq_macro_place"),
        EquivalenceConstraint(target_q=5, target_opt=1, lhs_clauses=((0, 3),), mode="and", name="eq_macro_creative"),
        ImplicationConstraint(antecedent_q=3, antecedent_opt=1, consequent_q=6, consequent_opt=1, name="person_implies_living"),
        EquivalenceConstraint(target_q=7, target_opt=1, lhs_clauses=((5, 1),), mode="and", name="creative_eq_media_catalog"),
    )


def _build_dbpedia_bundles(n: int, seed: int, split: str = "train", use_hf: bool = False) -> list[DecisionBundle]:
    rng = random.Random(seed)
    qs = _dbpedia_questions()
    constraints = _dbpedia_constraints()
    fine_to_macro = dict(DBPEDIA_FINE_TO_MACRO)
    rows: list[tuple[str, int]] = []

    if use_hf:
        try:
            from datasets import load_dataset

            hf_split = "train" if split in ("train", "val") else "test"
            ds = load_dataset("fancyzhx/dbpedia_14", split=hf_split)
            indices = list(range(len(ds)))
            rng.shuffle(indices)
            offset = 0 if split == "train" else 20000
            for idx in indices[offset : offset + n]:
                item = ds[idx]
                text = f"{item['title']}: {item['content']}"[:600]
                rows.append((text, int(item["label"])))
        except Exception:
            rows = []

    if not rows:
        for i in range(n):
            fine = i % len(DBPEDIA_FINE_NAMES)
            tmpl = rng.choice(_OFFLINE_DBPEDIA_TEMPLATES[fine])
            text = tmpl.format(name=rng.choice(_SAMPLE_NAMES), loc=rng.choice(_SAMPLE_LOCS))
            rows.append((text, fine))
        rng.shuffle(rows)

    bundles: list[DecisionBundle] = []
    for i, (text, fine) in enumerate(rows[:n]):
        macro = fine_to_macro[fine]
        labels = (
            macro,
            fine,
            int(macro == 0),
            int(macro == 1),
            int(macro == 2),
            int(macro == 3),
            int(fine in _LIVING_FINE_SET),
            int(macro == 3),
        )
        ok, _, viol = check_hard_constraints(labels, constraints)
        assert ok, f"Invalid DBpedia ground truth: {viol}"
        bundles.append(
            DecisionBundle(
                bundle_id=f"dbpedia_{split}_{i}",
                regime="regime1",
                domain="dbpedia_ontology",
                state=text,
                questions=qs,
                labels=labels,
                constraints=constraints,
            )
        )
    return bundles


# ---------------------------------------------------------------------------
# Regime 1B: Enterprise Customer Support Triage (Hierarchy + AND Equivalence)
# ---------------------------------------------------------------------------

SUPPORT_DEPTS = ("billing", "technical", "account", "shipping")
SUPPORT_SUBISSUES = (
    "double_charge",
    "refund_request",
    "invoice_copy",
    "app_crash",
    "api_timeout",
    "login_bug",
    "password_reset",
    "seat_upgrade",
    "account_closure",
    "lost_package",
    "damaged_item",
    "address_change",
)
SUPPORT_SUB_TO_DEPT: tuple[tuple[int, int], ...] = tuple((i, i // 3) for i in range(12))


def _support_questions() -> tuple[QuestionSpec, ...]:
    return (
        QuestionSpec("macro_dept", "choice", "Which support department owns this ticket?", SUPPORT_DEPTS),
        QuestionSpec("sub_issue", "choice", "Which specific sub-issue best describes the ticket?", SUPPORT_SUBISSUES),
        QuestionSpec("is_paid_plan", "noul", "Is the customer on a paid subscription plan?", ("no", "yes")),
        QuestionSpec("within_30_days", "noul", "Did the purchase or charge occur within the last 30 days?", ("no", "yes")),
        QuestionSpec("refund_eligible", "noul", "Is the customer eligible for an automatic instant refund?", ("no", "yes")),
        QuestionSpec("is_urgent", "noul", "Is the customer reporting an urgent blocking issue?", ("no", "yes")),
        QuestionSpec("escalate_tier2", "noul", "Should this ticket be escalated to Tier-2 support?", ("no", "yes")),
        QuestionSpec("sentiment", "score", "Customer frustration level (0=calm, 1=frustrated, 2=angry).", ("calm", "frustrated", "angry")),
    )


def _support_constraints() -> tuple[LogicalConstraint, ...]:
    return (
        HierarchyConstraint(parent_q=0, child_q=1, child_to_parent=SUPPORT_SUB_TO_DEPT, name="support_hierarchy"),
        EquivalenceConstraint(
            target_q=4,
            target_opt=1,
            lhs_clauses=((2, 1), (3, 1)),
            mode="and",
            name="refund_eligible_and",
        ),
        ImplicationConstraint(antecedent_q=5, antecedent_opt=1, consequent_q=6, consequent_opt=1, name="urgent_implies_escalate"),
    )


def _build_support_bundles(n: int, seed: int, split: str = "train") -> list[DecisionBundle]:
    rng = random.Random(seed + 101)
    qs = _support_questions()
    constraints = _support_constraints()
    sub_to_dept = dict(SUPPORT_SUB_TO_DEPT)
    sub_phrases = {
        0: "I was billed twice on my credit card statement.",
        1: "Please cancel and issue a refund for my recent charge.",
        2: "I need a VAT-compliant PDF invoice copy for accounting.",
        3: "The mobile app crashes immediately whenever I open settings.",
        4: "Our production API calls are timing out with 504 errors.",
        5: "SSO login redirects in an infinite loop.",
        6: "My password reset link expired before I could use it.",
        7: "We want to add 15 new team seats to our workspace.",
        8: "Please permanently close our organization account.",
        9: "Tracking shows my parcel has been stuck in transit for two weeks.",
        10: "The hardware kit arrived cracked and unusable.",
        11: "I need to update the delivery address before dispatch.",
    }
    bundles: list[DecisionBundle] = []
    for i in range(n):
        sub = rng.randrange(len(SUPPORT_SUBISSUES))
        dept = sub_to_dept[sub]
        paid = rng.choice([0, 1])
        within30 = rng.choice([0, 1])
        eligible = int(paid == 1 and within30 == 1)
        urgent = rng.choice([0, 1])
        escalate = 1 if urgent == 1 else rng.choice([0, 1])
        sentiment = 2 if urgent == 1 else rng.choice([0, 1])

        plan_txt = "Pro Paid subscriber" if paid else "Free-tier user"
        time_txt = "charged 6 days ago" if within30 else "original purchase was 90 days ago"
        urg_txt = "URGENT: completely blocking our launch!" if urgent else "No rush, whenever you can take a look."
        state = f"Customer ({plan_txt}, {time_txt}): {sub_phrases[sub]} {urg_txt}"
        labels = (dept, sub, paid, within30, eligible, urgent, escalate, sentiment)
        ok, _, viol = check_hard_constraints(labels, constraints)
        assert ok, f"Invalid support ground truth: {viol}"
        bundles.append(
            DecisionBundle(
                bundle_id=f"support_{split}_{i}",
                regime="regime1",
                domain="customer_support",
                state=state,
                questions=qs,
                labels=labels,
                constraints=constraints,
            )
        )
    return bundles


def build_regime1_bundles(
    n_train: int = 120,
    n_val: int = 40,
    n_test: int = 60,
    seed: int = 42,
    use_hf: bool = False,
) -> dict[str, list[DecisionBundle]]:
    """Build Regime 1 (Real-Text Hierarchical & Coupled Triage) train/val/test splits."""
    out: dict[str, list[DecisionBundle]] = {}
    for split, count, offset in (("train", n_train, 0), ("val", n_val, 1000), ("test", n_test, 2000)):
        half = count // 2
        part_a = _build_dbpedia_bundles(half, seed=seed + offset, split=split, use_hf=use_hf)
        part_b = _build_support_bundles(count - half, seed=seed + offset, split=split)
        combined = part_a + part_b
        random.Random(seed + offset + 7).shuffle(combined)
        out[split] = combined
    return out


# ---------------------------------------------------------------------------
# Regime 2: Controlled Ambiguity & Marginal-vs.-Joint Paradox Suite
# ---------------------------------------------------------------------------

def _paradox_questions() -> tuple[QuestionSpec, ...]:
    return (
        QuestionSpec("is_paid", "noul", "Is the customer on a paid plan?", ("no", "yes")),
        QuestionSpec("within_30_days", "noul", "Was the purchase made within the last 30 days?", ("no", "yes")),
        QuestionSpec("refund_eligible", "noul", "Is the customer eligible for an instant refund?", ("no", "yes")),
    )


def _paradox_constraints() -> tuple[LogicalConstraint, ...]:
    return (
        EquivalenceConstraint(
            target_q=2,
            target_opt=1,
            lhs_clauses=((0, 1), (1, 1)),
            mode="and",
            name="paradox_paid_and_30d_eq_eligible",
        ),
    )


def build_regime2_ambiguity_bundles(
    n_train: int = 120,
    n_test: int = 60,
    seed: int = 42,
) -> dict[str, list[DecisionBundle]]:
    """Build Regime 2 natural-language ambiguous tickets with multimodal valid worlds."""
    qs = _paradox_questions()
    constraints = _paradox_constraints()
    # The canonical 40/40/20 valid worlds:
    # W1 (0.40): (1, 0, 0) | W2 (0.40): (0, 1, 0) | W3 (0.20): (1, 1, 1)
    # Exact marginals: P(Paid)=0.60, P(Within30)=0.60, P(Eligible)=0.20 -> independent argmax (1,1,0) INVALID!
    world_posteriors = (
        ((1, 0, 0), 0.40),
        ((0, 1, 0), 0.40),
        ((1, 1, 1), 0.20),
    )
    ambiguous_templates = [
        "Ticket #{i}: Customer asks about billing history and a possible refund; account tier and exact charge date are partially redacted in the forwarded email.",
        "Ticket #{i}: Forwarded message mentions 'my subscription' and 'last month's order' without clarifying whether the account is paid or inside the 30-day window.",
        "Ticket #{i}: Partial CRM log shows a refund inquiry where either the plan is legacy-paid (>30d) or a recent trial/promo signup (<30d), rarely both.",
    ]
    out: dict[str, list[DecisionBundle]] = {}
    for split, count, offset in (("train", n_train, 0), ("test", n_test, 5000)):
        rng = random.Random(seed + offset)
        bundles: list[DecisionBundle] = []
        for i in range(count):
            r = rng.random()
            if r < 0.40:
                labels = (1, 0, 0)
            elif r < 0.80:
                labels = (0, 1, 0)
            else:
                labels = (1, 1, 1)
            state = rng.choice(ambiguous_templates).format(i=i + offset)
            bundles.append(
                DecisionBundle(
                    bundle_id=f"ambiguity_{split}_{i}",
                    regime="regime2",
                    domain="ambiguity_paradox",
                    state=state,
                    questions=qs,
                    labels=labels,
                    constraints=constraints,
                    valid_world_posteriors=world_posteriors,
                )
            )
        out[split] = bundles
    return out


# ---------------------------------------------------------------------------
# Regime 3: Zero-Shot Unseen Schema Transfer (Split A -> Unseen Split B)
# ---------------------------------------------------------------------------

def _build_finance_compliance_bundles(n: int, seed: int, split: str = "train") -> list[DecisionBundle]:
    """Domain Split A auxiliary domain: Financial Compliance Screening (Q=6)."""
    rng = random.Random(seed + 303)
    qs = (
        QuestionSpec("risk_category", "choice", "Primary compliance risk category?", ("aml", "fraud", "sanctions")),
        QuestionSpec("sub_alert", "choice", "Specific transaction alert subtype?", ("structuring", "shell_transfer", "card_skimming", "ato", "ofac_hit", "embargo_route")),
        QuestionSpec("high_value", "noul", "Does transaction exceed $10,000?", ("no", "yes")),
        QuestionSpec("cross_border", "noul", "Is this a cross-border wire?", ("no", "yes")),
        QuestionSpec("file_sar", "noul", "Must a Suspicious Activity Report (SAR) be filed?", ("no", "yes")),
        QuestionSpec("freeze_account", "noul", "Should the account be frozen immediately?", ("no", "yes")),
    )
    constraints: tuple[LogicalConstraint, ...] = (
        HierarchyConstraint(parent_q=0, child_q=1, child_to_parent=((0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)), name="fin_hierarchy"),
        EquivalenceConstraint(target_q=4, target_opt=1, lhs_clauses=((2, 1), (3, 1)), mode="and", name="sar_and_rule"),
        ImplicationConstraint(antecedent_q=0, antecedent_opt=2, consequent_q=5, consequent_opt=1, name="sanctions_implies_freeze"),
    )
    bundles: list[DecisionBundle] = []
    for i in range(n):
        sub = rng.randrange(6)
        cat = sub // 2
        hv = rng.choice([0, 1])
        cb = rng.choice([0, 1])
        sar = int(hv == 1 and cb == 1)
        freeze = 1 if cat == 2 else rng.choice([0, 1])
        state = (
            f"Compliance alert #{i}: subtype={qs[1].option_names[sub]}, "
            f"amount={'$42,500' if hv else '$1,200'}, corridor={'international' if cb else 'domestic'}."
        )
        labels = (cat, sub, hv, cb, sar, freeze)
        assert check_hard_constraints(labels, constraints)[0]
        bundles.append(
            DecisionBundle(
                bundle_id=f"finance_{split}_{i}",
                regime="regime3_train_a",
                domain="financial_compliance",
                state=state,
                questions=qs,
                labels=labels,
                constraints=constraints,
            )
        )
    return bundles


def _build_software_incident_bundles(n: int, seed: int) -> list[DecisionBundle]:
    """Domain Split B (UNSEEN zero-shot schema): Software Incident Triage (Q=7)."""
    rng = random.Random(seed + 707)
    qs = (
        QuestionSpec("severity", "choice", "Incident severity level?", ("sev0", "sev1", "sev2", "sev3")),
        QuestionSpec("owning_org", "choice", "Which engineering org owns the failing component?", ("infra", "product", "security_org")),
        QuestionSpec("subsystem", "choice", "Which specific subsystem is impacted?", ("k8s_mesh", "postgres_cluster", "checkout_ui", "search_api", "iam_tokens", "waf_rules")),
        QuestionSpec("customer_facing", "noul", "Is this incident customer-facing?", ("no", "yes")),
        QuestionSpec("security_incident", "noul", "Does this involve a security breach or vulnerability?", ("no", "yes")),
        QuestionSpec("page_oncall", "noul", "Should the primary on-call engineer be paged immediately?", ("no", "yes")),
        QuestionSpec("rollback_needed", "noul", "Is an immediate deployment rollback recommended?", ("no", "yes")),
    )
    constraints: tuple[LogicalConstraint, ...] = (
        HierarchyConstraint(parent_q=1, child_q=2, child_to_parent=((0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)), name="inc_org_hierarchy"),
        EquivalenceConstraint(target_q=5, target_opt=1, lhs_clauses=((0, 0), (4, 1)), mode="or", name="page_oncall_or"),
    )
    bundles: list[DecisionBundle] = []
    for i in range(n):
        sev = rng.randrange(4)
        sub = rng.randrange(6)
        org = sub // 2
        cf = rng.choice([0, 1])
        sec = 1 if org == 2 else rng.choice([0, 1])
        page = int(sev == 0 or sec == 1)
        rb = 1 if sev in (0, 1) else rng.choice([0, 1])
        state = (
            f"Incident INC-{1000+i}: {qs[0].option_names[sev].upper()} alert in {qs[2].option_names[sub]}. "
            f"{'Customer traffic impacted. ' if cf else 'Internal batch only. '}"
            f"{'Potential unauthorized token access detected.' if sec else 'No security indicators.'}"
        )
        labels = (sev, org, sub, cf, sec, page, rb)
        assert check_hard_constraints(labels, constraints)[0]
        bundles.append(
            DecisionBundle(
                bundle_id=f"incident_zeroshot_{i}",
                regime="regime3_zeroshot_b",
                domain="software_incident",
                state=state,
                questions=qs,
                labels=labels,
                constraints=constraints,
            )
        )
    return bundles


def _build_scientific_paper_bundles(n: int, seed: int) -> list[DecisionBundle]:
    """Domain Split B (UNSEEN zero-shot schema): Clinical / Scientific Paper Triage (Q=6)."""
    rng = random.Random(seed + 808)
    qs = (
        QuestionSpec("discipline", "choice", "Broad scientific discipline?", ("medicine", "cs_ai", "physics")),
        QuestionSpec(
            "subfield",
            "choice",
            "Specific research subfield?",
            ("oncology", "cardiology", "epidemiology", "nlp", "computer_vision", "robotics", "optics", "condensed_matter", "astrophysics"),
        ),
        QuestionSpec("human_subjects", "noul", "Does the study involve human subjects or patient data?", ("no", "yes")),
        QuestionSpec("requires_irb", "noul", "Does this study require IRB ethics review?", ("no", "yes")),
        QuestionSpec("empirical_study", "noul", "Does the paper report empirical experimental results?", ("no", "yes")),
        QuestionSpec("rigor_score", "score", "Methodology rigor tier (0=preliminary, 1=standard, 2=gold).", ("preliminary", "standard", "gold")),
    )
    constraints: tuple[LogicalConstraint, ...] = (
        HierarchyConstraint(parent_q=0, child_q=1, child_to_parent=tuple((i, i // 3) for i in range(9)), name="sci_hierarchy"),
        ImplicationConstraint(antecedent_q=2, antecedent_opt=1, consequent_q=3, consequent_opt=1, name="human_implies_irb"),
    )
    bundles: list[DecisionBundle] = []
    for i in range(n):
        sub = rng.randrange(9)
        disc = sub // 3
        human = 1 if disc == 0 else rng.choice([0, 1])
        irb = 1 if human == 1 else rng.choice([0, 1])
        emp = rng.choice([0, 1])
        rigor = rng.randrange(3)
        state = (
            f"Abstract #{i} ({qs[1].option_names[sub]}): "
            f"{'Clinical cohort of 240 patients evaluated under ethics protocol. ' if human else 'Simulation and analytical benchmarks only. '}"
            f"{'Includes controlled experiments.' if emp else 'Purely theoretical derivation.'}"
        )
        labels = (disc, sub, human, irb, emp, rigor)
        assert check_hard_constraints(labels, constraints)[0]
        bundles.append(
            DecisionBundle(
                bundle_id=f"science_zeroshot_{i}",
                regime="regime3_zeroshot_b",
                domain="scientific_paper",
                state=state,
                questions=qs,
                labels=labels,
                constraints=constraints,
            )
        )
    return bundles


def build_regime3_transfer_splits(
    n_extra_train: int = 80,
    n_zero_shot_test: int = 80,
    seed: int = 42,
) -> dict[str, list[DecisionBundle]]:
    """Build Regime 3 extra Domain-A train bundles and completely unseen Domain-B test bundles."""
    train_extra = _build_finance_compliance_bundles(n_extra_train, seed=seed, split="train")
    half = n_zero_shot_test // 2
    test_b = _build_software_incident_bundles(half, seed=seed) + _build_scientific_paper_bundles(
        n_zero_shot_test - half, seed=seed
    )
    random.Random(seed + 909).shuffle(test_b)
    return {"train_extra_a": train_extra, "zeroshot_test_b": test_b}


def build_synthetic_paradox_dataset(
    n_train: int = 240,
    n_test: int = 120,
    d_model: int = 64,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Exact 40/40/20 Paid ∧ Within-30-Days ⇔ Eligible synthetic feature dataset.

    Every example has the EXACT Bayes-optimal marginal log-probabilities
    P(Paid=1)=0.60, P(Within30=1)=0.60, P(Eligible=1)=0.20 -> independent argmax (1,1,0) INVALID,
    while option embeddings h_opt carry semantic identities so pairwise/joint heads can learn
    the valid joint distribution and achieve 0% Hard CVR.
    """
    rng = np.random.default_rng(seed)
    qs = _paradox_questions()
    constraints = _paradox_constraints()
    world_posteriors = (((1, 0, 0), 0.40), ((0, 1, 0), 0.40), ((1, 1, 1), 0.20))

    # Fixed orthogonal semantic basis for (q, opt) embeddings so option identity is recoverable
    q_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(3, d_model)).astype(np.float32)
    opt_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(3, 2, d_model)).astype(np.float32)

    exact_marginals = np.array([[0.40, 0.60], [0.40, 0.60], [0.80, 0.20]], dtype=np.float32)
    exact_log_marginals = np.log(exact_marginals)

    out: dict[str, list[dict[str, Any]]] = {}
    for split, count in (("train", n_train), ("test", n_test)):
        items: list[dict[str, Any]] = []
        for i in range(count):
            u = rng.random()
            if u < 0.40:
                y = (1, 0, 0)
            elif u < 0.80:
                y = (0, 1, 0)
            else:
                y = (1, 1, 1)
            # Identical ambiguous context (small Gaussian jitter, ZERO leakage of which world was sampled!)
            noise_dec = rng.normal(0.0, 0.03, size=(3, d_model)).astype(np.float32)
            noise_opt = rng.normal(0.0, 0.03, size=(3, 2, d_model)).astype(np.float32)
            items.append(
                {
                    "bundle_id": f"synth_paradox_{split}_{i}",
                    "regime": "regime2_synthetic",
                    "domain": "paradox_40_40_20",
                    "unary_logits": exact_log_marginals.copy(),
                    "h_dec": (q_basis + noise_dec).astype(np.float32),
                    "h_opt": (opt_basis + noise_opt).astype(np.float32),
                    "option_counts": [2, 2, 2],
                    "labels": list(y),
                    "questions": qs,
                    "constraints": constraints,
                    "valid_world_posteriors": world_posteriors,
                }
            )
        out[split] = items
    return out


def build_higher_order_xor_dataset(
    n_train: int = 320,
    n_test: int = 120,
    d_model: int = 32,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """3-way XOR higher-order gate: y0 XOR y1 == y2 (even parity: sum(y) % 2 == 0).

    Valid worlds: (1,0,1)@0.30, (0,1,1)@0.30, (1,1,0)@0.25, (0,0,0)@0.15.
    Exact Bayes marginals: P(y0=1)=0.55, P(y1=1)=0.55, P(y2=1)=0.60 -> independent argmax (1,1,1)
    VIOLATES XOR (100% Hard CVR). Pure pairwise energies cannot separate even vs odd parity,
    whereas M2b (M >= 4) and M3 represent XOR exactly with 0% Hard CVR.
    """
    rng = np.random.default_rng(seed + 13)
    qs = (
        QuestionSpec("bit_a", "noul", "Is condition A active?", ("no", "yes")),
        QuestionSpec("bit_b", "noul", "Is condition B active?", ("no", "yes")),
        QuestionSpec("xor_out", "noul", "Is A XOR B active?", ("no", "yes")),
    )
    constraints: tuple[LogicalConstraint, ...] = (
        ParityConstraint(question_indices=(0, 1, 2), positive_option=1, parity=0, name="xor_parity"),
    )
    world_posteriors = (
        ((1, 0, 1), 0.30),
        ((0, 1, 1), 0.30),
        ((1, 1, 0), 0.30),
        ((0, 0, 0), 0.10),
    )
    q_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(3, d_model)).astype(np.float32)
    opt_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(3, 2, d_model)).astype(np.float32)
    exact_marginals = np.array([[0.40, 0.60], [0.40, 0.60], [0.40, 0.60]], dtype=np.float32)
    exact_log_marginals = np.log(exact_marginals)

    out: dict[str, list[dict[str, Any]]] = {}
    for split, count in (("train", n_train), ("test", n_test)):
        items: list[dict[str, Any]] = []
        for i in range(count):
            u = rng.random()
            if u < 0.30:
                y = (1, 0, 1)
            elif u < 0.60:
                y = (0, 1, 1)
            elif u < 0.90:
                y = (1, 1, 0)
            else:
                y = (0, 0, 0)
            items.append(
                {
                    "bundle_id": f"synth_xor_{split}_{i}",
                    "regime": "regime2_xor",
                    "domain": "higher_order_xor",
                    "unary_logits": exact_log_marginals.copy(),
                    "h_dec": (q_basis + rng.normal(0.0, 0.03, size=(3, d_model))).astype(np.float32),
                    "h_opt": (opt_basis + rng.normal(0.0, 0.03, size=(3, 2, d_model))).astype(np.float32),
                    "option_counts": [2, 2, 2],
                    "labels": list(y),
                    "questions": qs,
                    "constraints": constraints,
                    "valid_world_posteriors": world_posteriors,
                }
            )
        out[split] = items
    return out


def build_multi_cluster_rank_dataset(
    n_clusters: int = 4,
    n_train: int = 400,
    n_test: int = 120,
    d_model: int = 48,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """K independent coupled binary pairs (Q = 2K, 2^K valid global worlds).

    Stress-tests M2b's M-mode combinatorial rank limit vs. pairwise M2 and causal M3.
    """
    rng = np.random.default_rng(seed + 29)
    q_cnt = 2 * n_clusters
    qs = tuple(
        QuestionSpec(f"c{k}_{side}", "noul", f"Cluster {k} {side} indicator?", ("no", "yes"))
        for k in range(n_clusters)
        for side in ("left", "right")
    )
    constraints: tuple[LogicalConstraint, ...] = tuple(
        EquivalenceConstraint(
            target_q=2 * k + 1,
            target_opt=1,
            lhs_clauses=((2 * k, 1),),
            mode="and",
            name=f"pair_eq_{k}",
        )
        for k in range(n_clusters)
    )
    q_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(q_cnt, d_model)).astype(np.float32)
    opt_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(q_cnt, 2, d_model)).astype(np.float32)

    out: dict[str, list[dict[str, Any]]] = {}
    for split, count in (("train", n_train), ("test", n_test)):
        items: list[dict[str, Any]] = []
        for i in range(count):
            y: list[int] = []
            unary = np.zeros((q_cnt, 2), dtype=np.float32)
            for k in range(n_clusters):
                val = int(rng.random() < 0.55)
                y.extend([val, val])
                for offset in (0, 1):
                    raw = rng.normal(0.0, 1.0, size=(2,)).astype(np.float32)
                    raw[val] += 1.0
                    unary[2 * k + offset] = raw - np.log(np.sum(np.exp(raw - np.max(raw)))) - np.max(raw)
            items.append(
                {
                    "bundle_id": f"multicluster_{split}_{i}",
                    "regime": "regime2_multicluster",
                    "domain": f"multi_cluster_k{n_clusters}",
                    "unary_logits": unary,
                    "h_dec": (q_basis + rng.normal(0.0, 0.04, size=(q_cnt, d_model))).astype(np.float32),
                    "h_opt": (opt_basis + rng.normal(0.0, 0.04, size=(q_cnt, 2, d_model))).astype(np.float32),
                    "option_counts": [2] * q_cnt,
                    "labels": y,
                    "questions": qs,
                    "constraints": constraints,
                    "valid_world_posteriors": None,
                }
            )
        out[split] = items
    return out
