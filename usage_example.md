## **Usage Example**

This is a step-by-step guide to running the end-to-end pipeline for **"DealsFlow: An Evidence-Gated Agentic Harness for Venture Capital Deal Triage"** (Tang, Cutting, Carson and Carson, 2026). The example builds the eight input tables synthetically, reads the study configuration from `config.yaml`, replaces the outside services with offline stand-ins, and runs Tasks 1 to 26 through the top-level function, `run_task_27`.

**Assumptions.**

1. **A single notebook.** All the callables are defined in one Jupyter notebook, `evidence_gated_agentic_harness_for_venture_capital_deal_triage_draft.ipynb`, and are in scope. There is no folder of `.py` modules to import. Run the notebook's cells first, then the cells below, in the same session. The notebook only defines things, so it loads in a few seconds.
2. **The working directory.** It holds the notebook and `config.yaml`. Step 3 reads the notebook file, and Step 2 reads the configuration.
3. **Extra packages.** Beyond the notebook's own imports, the example needs `pypdf` 3.17.4, `Faker` and `PyYAML`. Task 5 refuses any other version of `pypdf`, because the configuration pins this one.
4. **No outside service.** No language model, search engine, website or company registry is contacted, so the example needs no account and no key.
5. **Synthetic data.** The paper's portfolio belongs to a venture capital fund and is not public. Every company, deck, score and review below is invented, so the results show that the pipeline works and say nothing about the paper's findings.
6. **A calibrated portfolio.** Tasks 2 and 3 stop the run when the portfolio's counts and totals differ from those the paper prints. The synthetic portfolio is therefore built to match the published deal counts, money totals and concentration figures. Their agreement with the paper is an input here, not a result.

**The inputs of `run_task_27`.** The function takes one `PipelineRequest`, whose fields are:

| Field | Content | Default |
| --- | --- | --- |
| `frames` | The eight input tables, by name | Required |
| `study_configuration` | The study configuration, read here from `config.yaml` | Required |
| `pdf_bytes_by_deck_id` | The bytes of each pitch deck | Required |
| `output_dir`, `module_dir` | The folder for the run's files, and the folder of the code | Required |
| `completion_client`, `profiling_completion_fn` | The language model: scoring and sceptic passes, and the profiling pass | Required |
| `search_fn`, `crawl_fn`, `robots_fn`, `sleep_fn` | Web search, page download, the site's crawling rules, and the wait between retries | Required |
| `registry_lookup_fn` | The company registry (Companies House) | Required |
| `configuration_id`, `model_id`, `tenant_id` | The names of the configuration, the model and the tenant | Required |
| `assembly_timestamp_utc`, `run_timestamp_utc` | When the evidence was sealed, and the later start of scoring | Required |
| `max_prompt_tokens`, `total_budget_tokens` | The token limits of the profiling prompt and of a deck's evidence | Required |
| `instruction_patterns`, `tos_restricted_domains` | Text to strip from web pages, and sites not to crawl | Required |
| `expected_configuration_hash`, `module_graph` | An expected fingerprint of the settings, and the map of which task uses which | Required, may be `None` |
| `stop_on_failure` | Whether the first failed task ends the run | `True` |
| `label_audit_pipeline`, `observed_values`, `configuration_sets` | Optional replacements for Tasks 20, 25, 17 and 18 | Built from the run |

### **Step 1: Synthetic Data Generation (the eight input tables)**

**Methodology:**

1.  **Portfolio.** There are 245 records. Two have no recorded investment amount and must be excluded, which leaves the 243 deals of Table 1. `DEAL_PLAN` fixes how many deals fall in each outcome class and age band, following Tables 1, 3 and 4. `Faker` draws the company names and the registry numbers.
2.  **Money.** Within a class, position sizes follow a log-normal shape, so a few positions hold most of the value. One number, `SIZE_SPREAD`, sets how unequal they are; it was fitted to the concentration figures of Table 2.
3.  **Decks.** Each of the 142 deals that are at least three years old gets a two-page PDF. Younger deals get none, because the paper scores only the mature deals.
4.  **Human studies.** Twenty applications are timed, the 240 claims of their reports are rated by two reviewers, 80 evidence labels are audited, and the weak claims are corrected.
5.  **Shared labels.** The audit checks the same evidence labels that the stand-in model returns in Step 3, so the two inputs agree with each other.

The seed is the year of the paper, and it was not chosen for its results. In a trial of other seeds, about two in three also met every published count and total.

First come the settings and the portfolio:

```python
# Import the hash function that fingerprints the decks and the reports.
import hashlib

# Import the normal quantile function for the position sizes.
from statistics import NormalDist

# Import the typing names used in the signatures.
from typing import Any

# Import NumPy for the seeded numeric draws.
import numpy as np

# Import pandas for the eight tables.
import pandas as pd

# Import Faker for the company names, founders and registry numbers.
from faker import Faker

# Fix one seed, so that every table is reproducible.
SEED: int = 2026
# Fix the valuation date of the portfolio export (Section 5.1).
VALUATION_DATE: pd.Timestamp = pd.Timestamp("2026-07-08")
# Fix the number of generated reports in the human study (Section 5.6).
N_REPORTS: int = 20
# Fix the spread of position sizes. It was fitted to Table 2.
SIZE_SPREAD: float = 1.5
# Fix the four factual categories, to which the ceiling applies.
FACTUAL: tuple[str, ...] = (
    "market",
    "financials_and_valuation",
    "traction",
    "differentiation",
)
# Fix all six categories, in the order of the rubric.
CATEGORIES: tuple[str, ...] = (
    "vision",
    *FACTUAL[:2],
    "founders",
    *FACTUAL[2:],
)
# Fix each class's capital in millions of pounds and its aggregate multiple.
# The multiples are those of Table 1; the capitals are chosen to give the
# published totals.
CLASS_TOTALS: dict[str, tuple[float, float]] = {
    "breakout": (31.025, 4.61),
    "up_valued": (70.0, 1.67),
    "held_at_cost": (105.475, 1.0),
    "impaired": (10.0, 0.54),
    "exited_profit": (10.0, 4.44),
    "exited_at_cost": (1.0, 1.0),
    "exited_loss": (10 / 3, 0.30),
    "written_off": (125 / 3, 0.0),
}
# Plan the 243 deals in groups: class, deals, lowest and highest multiple,
# mean holding period, its spread, and years since exit (None if active).
# The counts are those of Tables 1, 3 and 4.
DEAL_PLAN: tuple[
    tuple[str, int, float, float, float, float, float | None], ...
] = (
    ("breakout", 15, 3.4, 6.5, 5.50, 0.40, None),
    ("up_valued", 5, 2.2, 2.7, 4.85, 0.13, None),
    ("up_valued", 31, 1.15, 1.8, 4.85, 0.13, None),
    ("up_valued", 3, 2.2, 2.7, 1.60, 0.30, None),
    ("up_valued", 7, 1.15, 1.8, 2.50, 0.30, None),
    ("up_valued", 4, 1.15, 1.8, 1.50, 0.30, None),
    ("held_at_cost", 24, 1.0, 1.0, 3.60, 0.40, None),
    ("held_at_cost", 2, 1.0, 1.0, 5.20, 0.10, None),
    ("held_at_cost", 17, 1.0, 1.0, 2.50, 0.30, None),
    ("held_at_cost", 59, 1.0, 1.0, 0.993, 0.60, None),
    ("impaired", 9, 0.35, 0.75, 5.47, 0.30, None),
    ("impaired", 2, 0.35, 0.75, 4.00, 0.30, None),
    ("impaired", 3, 0.35, 0.75, 1.50, 0.20, None),
    ("exited_profit", 2, 3.8, 5.2, 3.05, 0.03, 0.1),
    ("exited_profit", 1, 3.8, 5.2, 0.35, 0.0, 0.1),
    ("exited_at_cost", 1, 1.0, 1.0, 3.10, 0.0, 0.1),
    ("exited_at_cost", 1, 1.0, 1.0, 0.50, 0.0, 0.1),
    ("exited_loss", 8, 0.12, 0.45, 5.425, 0.20, 0.1),
    ("exited_loss", 2, 0.12, 0.45, 1.50, 0.20, 0.1),
    ("written_off", 28, 0.0, 0.0, 3.10, 0.08, 0.1),
    ("written_off", 15, 0.0, 0.0, 4.263, 0.30, 1.1),
    ("written_off", 4, 0.0, 0.0, 2.50, 0.10, 0.1),
)


# Define ``draw_deals``: draw the money and the dates of the 243 deals.
def draw_deals(rng: np.random.Generator) -> pd.DataFrame:
    """
    Draw the 243 analysed deals from ``DEAL_PLAN``.

    Within a class, sizes follow a log-normal shape and are scaled to
    the class totals, so the portfolio has the published totals exactly.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    pd.DataFrame
        Capital, total value, dates and the exit flag, one row per deal.

    Raises
    ------
    TypeError
        If ``rng`` is not a numpy generator.
    """
    # Check the generator.
    if not isinstance(rng, np.random.Generator):
        # Refuse anything else.
        raise TypeError("rng must be a numpy Generator")
    # Expand the plan into one row per deal, holding periods evenly spread.
    deals: pd.DataFrame = pd.DataFrame(
        [
            (
                name,
                multiple,
                held,
                held if gap is None else held + gap,
                gap is not None,
            )
            for name, count, low, high, mean, spread, gap in DEAL_PLAN
            for multiple, held in zip(
                rng.uniform(low, high, count),
                mean
                + (
                    np.linspace(-spread, spread, count)
                    if count > 1
                    else np.zeros(1)
                ),
            )
        ],
        columns=["outcome", "multiple", "held", "years", "exited"],
    )
    # Prepare the two money columns.
    deals["capital"], deals["value"] = 0.0, 0.0
    # Visit each class.
    for name, (capital, aggregate) in CLASS_TOTALS.items():
        # Select its deals.
        rows: pd.Index = deals.index[deals["outcome"] == name]
        # Take evenly spaced normal quantiles, in random order.
        scores: np.ndarray = rng.permutation(
            [
                NormalDist().inv_cdf((k + 0.5) / len(rows))
                for k in range(len(rows))
            ]
        )
        # Turn them into sizes; a class of under ten deals has equal sizes.
        shares: np.ndarray = np.exp(SIZE_SPREAD * scores * (len(rows) >= 10))
        # Make the sizes add to one.
        shares /= shares.sum()
        # Share out the value of the class.
        deals.loc[rows, "value"] = (1e6 * capital * aggregate * shares).round(
            2
        )
        # Derive the relative capital: value over multiple, or the size itself.
        weights: np.ndarray = (
            shares / deals.loc[rows, "multiple"] if aggregate else shares
        )
        # Scale the capital to the class total.
        deals.loc[rows, "capital"] = (
            1e6 * capital * weights / weights.sum()
        ).round(2)
    # Compute the investment date from the years since the investment.
    deals["start"] = [
        VALUATION_DATE - pd.Timedelta(days=round(y * 365.25))
        for y in deals["years"]
    ]
    # Compute the exit date, which an active deal does not have.
    deals["end"] = [
        start + pd.Timedelta(days=round(held * 365.25)) if exited else pd.NaT
        for start, held, exited in zip(
            deals["start"], deals["held"], deals["exited"]
        )
    ]
    # Shuffle the deals, so that the class cannot be read from the position.
    deals = deals.sample(frac=1.0, random_state=int(rng.integers(2**31)))
    # Put the deals of three years or more first, because only they get a deck.
    return deals.sort_values(
        "years", key=lambda y: y < 3.0, kind="stable", ignore_index=True
    )


# Define ``build_portfolio``: write the deals as the portfolio export.
def build_portfolio(fake: Faker, rng: np.random.Generator) -> pd.DataFrame:
    """
    Build ``portfolio_export_df`` with 245 records.

    Adds to the 243 deals the two records with no recorded investment
    amount, which the pipeline must exclude (Section 5.1).

    Parameters
    ----------
    fake : Faker
        Seeded generator of names and registry numbers.
    rng : np.random.Generator
        Seeded generator of amounts and sectors.

    Returns
    -------
    pd.DataFrame
        One row per record, with money in pounds.

    Raises
    ------
    TypeError
        If ``fake`` or ``rng`` has the wrong type.
    """
    # Check the name generator; ``draw_deals`` checks the other.
    if not isinstance(fake, Faker):
        # Refuse anything else.
        raise TypeError("fake must be a Faker")
    # Draw the deals.
    deals: pd.DataFrame = draw_deals(rng)
    # Count the deals.
    size: int = len(deals)
    # Build the export.
    frame: pd.DataFrame = pd.DataFrame(
        {
            # Record the money columns.
            "capital_invested_gbp": deals["capital"],
            "initial_cheque_gbp": (
                deals["capital"] * rng.uniform(0.3, 0.9, size)
            ).round(2),
            "funding_rounds_from_fund": rng.integers(1, 5, size),
            "realised_proceeds_gbp": deals["value"].where(
                deals["exited"], 0.0
            ),
            "current_unrealised_mark_gbp": deals["value"].where(
                ~deals["exited"], 0.0
            ),
            "total_value_gbp": deals["value"],
            "total_value_multiple": deals["value"] / deals["capital"],
            # Record the dates and the two exit flags.
            "first_investment_date": deals["start"],
            "exit_date": deals["end"],
            "all_shares_exited": deals["exited"],
            "exit_flag": deals["exited"],
            # Record the stage at entry, with the counts of Section 5.1.
            "stage_at_entry": ["seed"] * 168
            + ["pre-seed"] * 73
            + ["Series A"] * 2,
        }
    )
    # Build the two records without an investment amount.
    empty: pd.DataFrame = pd.DataFrame(
        {
            "capital_invested_gbp": np.nan,
            "initial_cheque_gbp": 0.0,
            "funding_rounds_from_fund": 1,
            "realised_proceeds_gbp": 0.0,
            "current_unrealised_mark_gbp": [0.0, 382.0],
            "total_value_gbp": [0.0, 382.0],
            "total_value_multiple": np.nan,
            "first_investment_date": pd.NaT,
            "exit_date": pd.NaT,
            "all_shares_exited": False,
            "exit_flag": False,
            "stage_at_entry": "seed",
        }
    )
    # Append them, with the dates and amounts in the types of the export.
    frame = pd.concat(
        [frame, empty.astype(frame.dtypes.to_dict())], ignore_index=True
    )
    # Insert the primary key.
    frame.insert(
        0, "portfolio_record_id", [f"P{k:03d}" for k in range(len(frame))]
    )
    # Draw one unique company name per record.
    frame.insert(
        1,
        "company_name",
        [
            f"{fake.unique.last_name()} {fake.color_name()} Ltd"
            for _ in range(len(frame))
        ],
    )
    # Draw one of five synthetic sectors, which need no pooling.
    frame["sector"] = rng.choice(
        ["fintech", "healthtech", "saas", "robotics", "energy"], len(frame)
    )
    # Copy the sector to its pooled form.
    frame["sector_canonical"] = frame["sector"]
    # Record that no dividend was paid, and date every mark.
    frame["dividend_and_non_exit_returns_gbp"], frame["mark_as_of_date"] = (
        0.0,
        VALUATION_DATE,
    )
    # Give every position one share class.
    frame["share_class"] = "ordinary"
    # Draw the company number, eight digits as at Companies House.
    frame["company_number_registry"] = [
        fake.unique.numerify("1#######") for _ in range(len(frame))
    ]
    # Return the export.
    return frame
```

Next come the decks. `build_pdf` writes real PDF files, because Task 5 extracts their text with `pypdf`:

```python
# Define ``build_pdf``: write a small text PDF.
def build_pdf(pages: list[str]) -> bytes:
    """
    Build a PDF with one line of text per page.

    Writes the few PDF objects that a text extractor needs: a catalogue,
    a page tree, one font and one content stream per page.

    Parameters
    ----------
    pages : list[str]
        The text of each page, in plain ASCII.

    Returns
    -------
    bytes
        The complete PDF file.

    Raises
    ------
    ValueError
        If there is no page, or a page has characters outside ASCII.
    """
    # Require at least one page and plain ASCII text.
    if not pages or not all(page.isascii() for page in pages):
        # Refuse anything else.
        raise ValueError("pages must be a non-empty list of ASCII strings")
    # Number the page objects from 4, two objects per page.
    refs: str = " ".join(f"{4 + 2 * k} 0 R" for k in range(len(pages)))
    # Write the catalogue, the page tree and the font.
    objects: list[str] = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{refs}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    # Visit each page.
    for k, page in enumerate(pages):
        # Escape the three characters that are special in a PDF string.
        text: str = (
            page.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        # Write the drawing command.
        stream: str = f"BT /F1 11 Tf 40 720 Td ({text}) Tj ET"
        # Add the page object.
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {5 + 2 * k} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        # Add its content stream.
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"
        )
    # Start the file with the version header.
    body: str = "%PDF-1.4\n"
    # Collect the position of every object.
    offsets: list[int] = []
    # Visit each object.
    for number, content in enumerate(objects, start=1):
        # Record where the object starts.
        offsets.append(len(body))
        # Write the object.
        body += f"{number} 0 obj\n{content}\nendobj\n"
    # Write the table of positions.
    table: str = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    # Close the file with the table and the trailer.
    tail: str = (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{len(body)}\n%%EOF\n"
    )
    # Return the bytes.
    return (body + tail).encode("ascii")


# Define ``build_decks``: write one deck per older deal and its manifest.
def build_decks(
    portfolio: pd.DataFrame, fake: Faker, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict[str, bytes], pd.DataFrame]:
    """
    Build ``deck_batch_df``, the PDF bytes and the facts in each deck.

    Every deal that is at least three years old gets a two-page deck.
    Decks are grouped in batches of ten, the limit of Section 3.1.

    Parameters
    ----------
    portfolio : pd.DataFrame
        The export from ``build_portfolio``.
    fake : Faker
        Seeded generator of founders and cities.
    rng : np.random.Generator
        Seeded generator of amounts.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, bytes], pd.DataFrame]
        The manifest, the PDF bytes by deck and the deck facts.

    Raises
    ------
    KeyError
        If the export lacks a required column.
    """
    # Select the deals at least three years old.
    age: pd.Series = (
        VALUATION_DATE - portfolio["first_investment_date"]
    ).dt.days / 365.25
    # Keep them in order.
    mature: pd.DataFrame = portfolio[age >= 3.0]
    # Name the stages that a deck may report. The last one matches no keyword.
    stages: list[str] = [
        "Seed",
        "Pre-seed",
        "Series A",
        "Series B",
        "Bridge round",
    ]
    # Collect the manifest rows, the files and the facts.
    manifest: list[dict[str, Any]] = []
    # Hold the PDF bytes by deck.
    pdf_bytes: dict[str, bytes] = {}
    # Hold the facts by deck.
    facts: list[dict[str, Any]] = []
    # Visit each deal.
    for k, deal in enumerate(mature.itertuples()):
        # Name the deck.
        deck_id: str = f"D{k:03d}"
        # Draw what the deck says about the company.
        fact: dict[str, Any] = {
            "deck_id": deck_id,
            "company_name": deal.company_name,
            "sector": deal.sector,
            "stage": stages[int(rng.integers(0, 5))],
            "founder": f"{fake.first_name()} {fake.last_name()}",
            "geography": "United Kingdom",
            "ask": f"GBP {int(rng.integers(3, 40)) * 100}k",
            "customers": int(rng.integers(3, 400)),
            "company_number": deal.company_number_registry,
            "multiple": deal.total_value_multiple,
        }
        # Write the two pages and turn them into a PDF.
        pdf_bytes[deck_id] = build_pdf(
            [
                f"{fact['company_name']}. {fact['stage']} deck. "
                f"We build {fact['sector']} software in the "
                f"{fact['geography']}. We are raising {fact['ask']}.",
                f"Traction: {fact['customers']} paying customers. "
                f"Founder and CEO: {fact['founder']}.",
            ]
        )
        # Place the committee meeting two weeks before the investment.
        committee: pd.Timestamp = deal.first_investment_date - pd.Timedelta(
            days=14
        )
        # Add the manifest row.
        manifest.append(
            {
                "deck_id": deck_id,
                "batch_id": f"B{k // 10:02d}",
                "portfolio_record_id": deal.portfolio_record_id,
                "filename": f"{deck_id}.pdf",
                "byte_size": len(pdf_bytes[deck_id]),
                "sha256_of_file": hashlib.sha256(
                    pdf_bytes[deck_id]
                ).hexdigest(),
                "original_founder_submission_date": committee
                - pd.Timedelta(days=30),
                "analyst_reupload_date": VALUATION_DATE + pd.Timedelta(days=2),
                "committee_date_tj": committee,
                "later_investor_updates_included": False,
                "deck_version_selection_rule": (
                    "latest_archived_version_before_committee"
                ),
                "deck_text_extraction_complete": True,
            }
        )
        # Keep the facts.
        facts.append(fact)
    # Return the manifest, the files and the facts.
    return pd.DataFrame(manifest), pdf_bytes, pd.DataFrame(facts)
```

The evidence labels and the timing study follow:

```python
# Define ``draw_labels``: decide which evidence supports each category.
def draw_labels(
    facts: pd.DataFrame, rng: np.random.Generator
) -> dict[tuple[str, str], str]:
    """
    Draw one evidence label per deck and category.

    The stand-in model returns these labels, and the label audit checks
    the same ones, so the two inputs agree with each other.

    Parameters
    ----------
    facts : pd.DataFrame
        The deck facts from ``build_decks``.
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    dict[tuple[str, str], str]
        The label by deck and category.
    """
    # Name the four labels of Section 3.1 with their synthetic shares.
    names, shares = ["external", "registry", "deck_only", "none"], [
        0.40,
        0.12,
        0.38,
        0.10,
    ]
    # Draw a label for the factual categories; the other two stay deck_only.
    return {
        (deck, category): (
            str(rng.choice(names, p=shares))
            if category in FACTUAL
            else "deck_only"
        )
        for deck in facts["deck_id"]
        for category in CATEGORIES
    }


# Define ``build_timing``: draw the cross-over timing study.
def build_timing(rng: np.random.Generator) -> pd.DataFrame:
    """
    Build ``analyst_timing_raw_df``.

    Two analysts each handle ten applications by hand and ten with the
    report, and never the same application twice (Section 5.6).

    Parameters
    ----------
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    pd.DataFrame
        Forty rows, one per application and workflow, in minutes.
    """
    # Name the four parts of assisted work.
    parts: list[str] = [
        "reading_report_min",
        "verifying_sources_min",
        "correcting_errors_min",
        "completing_assess_min",
    ]
    # Count the assisted applications that each analyst has finished.
    finished: dict[str, int] = {"A": 0, "B": 0}
    # Collect the rows.
    rows: list[dict[str, Any]] = []
    # Visit the applications in study order.
    for order in range(1, N_REPORTS + 1):
        # Alternate the analyst who works by hand.
        by_hand, with_report = ("A", "B") if order % 2 else ("B", "A")
        # Visit both workflows.
        for workflow, analyst in (
            ("manual", by_hand),
            ("assisted", with_report),
        ):
            # Test for the assisted workflow.
            assisted: bool = workflow == "assisted"
            # Draw the four parts in whole seconds; manual work has none.
            seconds: list[int] = [int(v) for v in rng.integers(60, 480, 4)]
            # Set the net time: the sum of the parts, or one manual draw.
            net: int = (
                sum(seconds) if assisted else int(rng.integers(1500, 3900))
            )
            # Draw the pause in whole minutes.
            pause: int = int(rng.integers(0, 4))
            # Start each day at nine for analyst A and at one for analyst B.
            start: pd.Timestamp = pd.Timestamp("2026-09-01") + pd.Timedelta(
                days=order - 1, hours=9 if analyst == "A" else 13
            )
            # Compute the gross time in seconds.
            gross: int = net + 60 * pause
            # Add the row.
            rows.append(
                {
                    "application_id": f"APP{order:02d}",
                    "workflow": workflow,
                    "analyst_id": analyst,
                    "analyst_seniority": (
                        "principal" if analyst == "A" else "associate"
                    ),
                    "application_order_in_study": order,
                    "start_event": (
                        "opening_generated_report"
                        if assisted
                        else "opening_the_deck"
                    ),
                    "end_event": (
                        "completed_final_assessment"
                        if assisted
                        else "completed_summary"
                    ),
                    "start_ts_utc": start,
                    "end_ts_utc": start + pd.Timedelta(seconds=gross),
                    "pause_events_min": float(pause),
                    "machine_minutes": (
                        float(rng.uniform(4, 8)) if assisted else np.nan
                    ),
                    "n_prior_assisted_applications": finished[analyst],
                    "conclusions_comparable": False,
                    **{
                        p: s / 60 if assisted else np.nan
                        for p, s in zip(parts, seconds)
                    },
                    "gross_minutes": gross / 60,
                    "net_minutes": net / 60,
                }
            )
            # Count the finished assisted application.
            finished[analyst] += int(assisted)
    # Build the table.
    frame: pd.DataFrame = pd.DataFrame(rows)
    # Return it with the two counters in the declared type.
    return frame.astype(
        {
            "application_order_in_study": "int16",
            "n_prior_assisted_applications": "int16",
        }
    )
```

Then the claims, the label audit and the corrections:

```python
# Define ``build_claims``: draw the claims and both reviewers' ratings.
def build_claims(
    reports: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Build ``claim_rating_raw_df``.

    Each report has twelve claims, three per factual category. Two
    reviewers rate every claim, and one rating is agreed afterwards.

    Parameters
    ----------
    reports : pd.DataFrame
        Report, deck and application identifiers.
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    pd.DataFrame
        Two rows per claim, one per reviewer.
    """
    # Name the rating scale with its synthetic shares.
    scale: list[str] = [
        "supported",
        "partly_supported",
        "not_supported",
        "source_not_accessible",
    ]
    # Collect the rows.
    rows: list[dict[str, Any]] = []
    # Visit each claim of each report.
    for number, (report, k) in enumerate(
        (report, k) for report in reports.itertuples() for k in range(12)
    ):
        # Draw the agreed rating.
        agreed: str = str(rng.choice(scale, p=[0.80, 0.11, 0.05, 0.04]))
        # Let one reviewer differ on about one claim in twelve.
        other: str = (
            str(rng.choice(scale[:3])) if rng.random() < 0.12 else agreed
        )
        # Visit both reviewers.
        for hours, (reviewer, rating) in enumerate(
            (("REV-A", agreed), ("REV-B", other))
        ):
            # Add the row.
            rows.append(
                {
                    "claim_id": f"CLM_{number + 1:04d}",
                    "report_id": report.report_id,
                    "deck_id": report.deck_id,
                    "application_id": report.application_id,
                    "reviewer_id": reviewer,
                    "rating_initial": rating,
                    "reconciled_rating": agreed,
                    "category": FACTUAL[k % 4],
                    "claim_text": (
                        f"Statement {k + 1} of report {report.report_id}."
                    ),
                    "cited_source_index": 1 + k % 2,
                    "segmentation_rule_id": "SEGMENTATION_RULE_23_V1",
                    "source_accessed": rating != "source_not_accessible",
                    "review_timestamp_utc": pd.Timestamp("2026-10-01 09:00")
                    + pd.Timedelta(minutes=10 * number, hours=2 * hours),
                }
            )
    # Return the table with the source index in the declared type.
    return pd.DataFrame(rows).astype({"cited_source_index": "int32"})


# Define ``build_audit``: draw the reviewers' check of the evidence labels.
def build_audit(
    reports: pd.DataFrame,
    labels: dict[tuple[str, str], str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Build ``label_audit_df``: one verdict per report and factual category.

    Parameters
    ----------
    reports : pd.DataFrame
        Report and deck identifiers.
    labels : dict[tuple[str, str], str]
        The labels from ``draw_labels``.
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    pd.DataFrame
        Eighty rows. Exactly one of the two verdict columns is filled.
    """
    # Collect the rows.
    rows: list[dict[str, Any]] = []
    # Visit each category of each report.
    for report in reports.itertuples():
        # Visit the four factual categories.
        for category in FACTUAL:
            # Read the label that the model gives.
            label: str = labels[(report.deck_id, category)]
            # Test whether the label counts as outside support.
            supported: bool = label in ("external", "registry")
            # Draw the verdict: about one label in eight is wrong when it
            # claims support, and one in five when it does not.
            wrong: bool = bool(rng.random() < (0.125 if supported else 0.2))
            # Add the row.
            rows.append(
                {
                    "report_id": report.report_id,
                    "deck_id": report.deck_id,
                    "category": category,
                    "reviewer_id": "REV-A",
                    "tool_label": label,
                    "cited_source_index_at_audit": (
                        1 if label == "registry" else 2
                    ),
                    "label_confirmed_by_cited_source": (
                        (not wrong) if supported else None
                    ),
                    "missed_source_could_have_corroborated": (
                        None if supported else wrong
                    ),
                    "missed_source_url": (
                        None
                        if supported or not wrong
                        else "https://news.example.org/"
                        f"{report.deck_id}/{category}"
                    ),
                    "review_notes": "Synthetic verdict.",
                }
            )
    # Build the table.
    frame: pd.DataFrame = pd.DataFrame(rows)
    # Keep the verdicts as objects, because each column has empty cells.
    return frame.astype(
        {
            "cited_source_index_at_audit": "int32",
            "label_confirmed_by_cited_source": object,
            "missed_source_could_have_corroborated": object,
        }
    )


# Define ``build_corrections``: turn weak claims into corrections and issues.
def build_corrections(
    claims: pd.DataFrame, reports: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build ``correction_log_df`` and ``material_issues_df``.

    Unsupported claims are removed, so they have no corrected text;
    overstated ones are qualified and broken citations repaired. Four
    reports also missed a material issue.

    Parameters
    ----------
    claims : pd.DataFrame
        The table from ``build_claims``.
    reports : pd.DataFrame
        Report and deck identifiers.
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The correction log and the material issues.
    """
    # Map each weak rating to its correction and to the share corrected.
    remedy: dict[str, tuple[str, float]] = {
        "not_supported": ("remove_or_replace_unsupported", 0.8),
        "partly_supported": ("qualify_overstated_or_partly_supported", 0.6),
        "source_not_accessible": ("repair_citation", 0.6),
    }
    # Collect the claims to correct, one row per claim.
    log: list[tuple[Any, ...]] = [
        (
            c.report_id,
            c.deck_id,
            remedy[c.reconciled_rating][0],
            c.claim_id,
            c.category,
            c.claim_text,
            (
                None
                if c.reconciled_rating == "not_supported"
                else f"Corrected: {c.claim_text}"
            ),
        )
        for c in claims.drop_duplicates("claim_id").itertuples()
        if c.reconciled_rating in remedy
        and rng.random() < remedy[c.reconciled_rating][1]
    ]
    # Draw the four reports that missed an issue.
    missed: pd.DataFrame = reports.iloc[
        sorted(rng.choice(N_REPORTS, 4, replace=False))
    ]
    # Add one correction for each; an addition carries neither text.
    log += [
        (
            r.report_id,
            r.deck_id,
            "add_omitted_material_issue",
            None,
            "traction",
            None,
            None,
        )
        for r in missed.itertuples()
    ]
    # Build the correction log.
    corrections: pd.DataFrame = pd.DataFrame(
        log,
        columns=[
            "report_id",
            "deck_id",
            "correction_type",
            "claim_id",
            "category",
            "original_claim_text",
            "corrected_claim_text",
        ],
    )
    # Insert the primary key.
    corrections.insert(
        0, "correction_id", [f"C{k:03d}" for k in range(len(corrections))]
    )
    # Record who corrected the report and when; severity was not rated.
    corrections = corrections.assign(
        analyst_id="A",
        timestamp_utc=pd.Timestamp("2026-10-05 09:00"),
        severity_rated=False,
    )
    # Build the issues table.
    issues: pd.DataFrame = pd.DataFrame(
        {
            "issue_id": [f"I{k:02d}" for k in range(1, 5)],
            "report_id": list(missed["report_id"]),
            "deck_id": list(missed["deck_id"]),
            "category": "traction",
            "issue_description": "A pilot customer has left.",
            "source_url": [
                f"https://news.example.org/{d}/pilot"
                for d in missed["deck_id"]
            ],
            "is_after_reconciliation": True,
            "would_have_affected_category_score": [True, False, False, True],
            "identified_by_reviewer_id": "REV-A",
            "identified_at_timestamp_utc": pd.Timestamp("2026-10-04 09:00"),
        }
    )
    # Return both tables.
    return corrections, issues
```

The last cell of this step builds the eight tables and collects them in `frames`:

```python
# Seed Faker.
Faker.seed(SEED)
# Create the generator of names, with British data.
fake: Faker = Faker("en_GB")
# Create the generator of numbers.
rng: np.random.Generator = np.random.default_rng(SEED)

# Build the portfolio export.
portfolio_export_df: pd.DataFrame = build_portfolio(fake, rng)
# Build the decks, their manifest and their facts.
deck_batch_df, pdf_bytes_by_deck_id, deck_facts = build_decks(
    portfolio_export_df, fake, rng
)
# Draw the evidence labels.
labels: dict[tuple[str, str], str] = draw_labels(deck_facts, rng)
# Name the twenty reports, one for each of the first twenty decks.
reports: pd.DataFrame = pd.DataFrame(
    {
        "report_id": [f"RPT{k:03d}" for k in range(1, N_REPORTS + 1)],
        "deck_id": list(deck_facts["deck_id"][:N_REPORTS]),
        "application_id": [f"APP{k:02d}" for k in range(1, N_REPORTS + 1)],
    }
)
# Build the claims with both reviewers' ratings.
claim_rating_raw_df: pd.DataFrame = build_claims(reports, rng)
# Build the corrections and the missed issues from the claims.
correction_log_df, material_issues_df = build_corrections(
    claim_rating_raw_df, reports, rng
)
# Count the corrections of each report.
n_corrections: pd.Series = (
    reports["report_id"]
    .map(correction_log_df["report_id"].value_counts())
    .fillna(0)
)
# Complete the reports table.
generated_report_df: pd.DataFrame = reports.assign(
    n_claims_total=np.int16(12),
    n_ceiling_eligible_labels=np.int16(4),
    report_text_hash=[
        hashlib.sha256(r.encode()).hexdigest() for r in reports["report_id"]
    ],
    generation_timestamp_utc=pd.Timestamp("2026-08-25"),
    n_corrections_applied=n_corrections.astype("int16"),
    report_needed_correction=n_corrections > 0,
)

# Collect the eight input tables under the names that the pipeline reads.
frames: dict[str, pd.DataFrame] = {
    "portfolio_export_df": portfolio_export_df,
    "deck_batch_df": deck_batch_df,
    "analyst_timing_raw_df": build_timing(rng),
    "generated_report_df": generated_report_df,
    "claim_rating_raw_df": claim_rating_raw_df,
    "label_audit_df": build_audit(reports, labels, rng),
    "correction_log_df": correction_log_df,
    "material_issues_df": material_issues_df,
}
# Show the size of each table.
for name, table in frames.items():
    # Print one line per table.
    print(f"{name:24s} {len(table):4d} rows {table.shape[1]:3d} columns")
# Show the first investment, one column per line.
print(portfolio_export_df.iloc[0].to_string())
```

Output:

```text
portfolio_export_df       245 rows  20 columns
deck_batch_df             142 rows  12 columns
analyst_timing_raw_df      40 rows  19 columns
generated_report_df        20 rows   9 columns
claim_rating_raw_df       480 rows  13 columns
label_audit_df             80 rows  10 columns
correction_log_df          36 rows  11 columns
material_issues_df          4 rows  10 columns
portfolio_record_id                                   P000
company_name                         Baldwin SteelBlue Ltd
capital_invested_gbp                              227498.8
initial_cheque_gbp                               151958.74
funding_rounds_from_fund                                 4
realised_proceeds_gbp                                  0.0
current_unrealised_mark_gbp                            0.0
total_value_gbp                                        0.0
total_value_multiple                                   0.0
first_investment_date                  2023-03-30 00:00:00
exit_date                              2026-06-01 00:00:00
all_shares_exited                                     True
exit_flag                                             True
stage_at_entry                                        seed
sector                                              energy
sector_canonical                                    energy
dividend_and_non_exit_returns_gbp                      0.0
mark_as_of_date                        2026-07-08 00:00:00
share_class                                       ordinary
company_number_registry                           15769908
```

### **Step 2: Loading the Configuration (`config.yaml`)**

**Methodology:**

1.  **Read.** `yaml.safe_load` reads the file into the dictionary `config` and never runs code from it.
2.  **Check.** The function compares the six category weights and the three ceilings with the paper, and refuses a file that is missing or malformed.
3.  **Leave unchanged.** Task 1 checks the settings against the paper's design, including the 10,000 bootstrap resamples, so the example uses the file as it is.

```python
# Import the path type.
from pathlib import Path

# Import PyYAML to read the configuration.
import yaml


# Define ``load_study_configuration``: read and check config.yaml.
def load_study_configuration(
    path: Path | str = "config.yaml",
) -> dict[str, Any]:
    """
    Read ``config.yaml`` into the ``config`` dictionary.

    Parameters
    ----------
    path : Path | str, optional
        The file, by default ``config.yaml`` in the working directory.

    Returns
    -------
    dict[str, Any]
        The study configuration.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not valid YAML, or a weight or ceiling differs
        from the paper.
    """
    # Turn the argument into a path.
    source: Path = Path(path)
    # Require the file, because a default would hide a missing study setting.
    if not source.is_file():
        # Name the missing file.
        raise FileNotFoundError(f"{source.resolve()} does not exist")
    # Try to read the file.
    try:
        # Parse the YAML text without running any code in it.
        loaded: Any = yaml.safe_load(source.read_text(encoding="utf-8"))
    # Catch a syntax error.
    except yaml.YAMLError as error:
        # Name the file and keep the cause.
        raise ValueError(f"{source} is not valid YAML: {error}") from error
    # Read the scoring settings.
    scoring: dict[str, Any] = loaded["scoring_pipeline"]
    # Add the six weights of Eq. (1).
    total: float = sum(scoring["composite"]["category_weights"].values())
    # Compare them with the paper, together with the ceilings of Eq. (2).
    if total != 9.0 or scoring["ceiling"]["ceiling_by_tier"] != {
        "early": 78,
        "unknown": 70,
        "growth": 60,
    }:
        # Refuse a changed instrument.
        raise ValueError("the weights or the ceilings differ from the paper")
    # Return the settings.
    return loaded


# Read config.yaml into the config dictionary.
config: dict[str, Any] = load_study_configuration("config.yaml")
# Print the main settings.
print("blocks:", len(config))
# Print the model and its temperature.
print(
    "model:",
    config["llm"]["identity"]["scoring_model_id"],
    "at temperature",
    config["llm"]["sampling"]["temperature"],
)
# Print the six weights of Eq. (1).
print("weights:", config["scoring_pipeline"]["composite"]["category_weights"])
# Print the three ceilings of Eq. (2).
print("ceilings:", config["scoring_pipeline"]["ceiling"]["ceiling_by_tier"])
# Print the bootstrap settings.
print(
    "resamples:",
    config["evaluation"]["inference"]["bootstrap_resamples"],
    "with seed",
    config["evaluation"]["inference"]["bootstrap_seed"],
)
```

Output:

```text
blocks: 16
model: gpt-6-luna at temperature 0.1
weights: {'vision': 1.0, 'market': 1.5, 'financials_and_valuation': 1.5, 'founders': 2.0, 'traction': 1.5, 'differentiation': 1.5}
ceilings: {'early': 78, 'unknown': 70, 'growth': 60}
resamples: 10000 with seed 42
```

### **Step 3: Replacing the Outside Services**

**Methodology:**

1.  **Services.** The pipeline receives every outside service as an ordinary function. `SyntheticServices` supplies functions that answer from the deck facts in the same shape as the real services.
2.  **A planted signal.** The invented score of a category is mostly chance, plus up to 12 points that grow with the deal's multiple. The scores therefore rank the outcomes better than chance *by construction*.
3.  **Isolation.** Task 10 seals the evidence only when it has proof that retrieval and scoring cannot reach each other. `task_import_graph` supplies that proof by reading the notebook's code.

```python
# Import the JSON tools for the model replies.
import json


# Define ``SyntheticServices``: offline stand-ins for the outside services.
class SyntheticServices:
    """
    Answer every outside call of the pipeline from the deck facts.

    The replies have the same shape as those of the real services. They
    are invented, so they show that the pipeline works and nothing more.

    Attributes
    ----------
    facts : list[dict[str, Any]]
        The deck facts from ``build_decks``.
    labels : dict[tuple[str, str], str]
        The evidence label by deck and category.
    """

    # Define ``__init__``: keep the facts and the labels.
    def __init__(
        self, facts: pd.DataFrame, labels: dict[tuple[str, str], str]
    ) -> None:
        """
        Keep the facts and the labels.

        Parameters
        ----------
        facts : pd.DataFrame
            The deck facts.
        labels : dict[tuple[str, str], str]
            The labels.

        Raises
        ------
        ValueError
            If there are no facts.
        """
        # Require at least one deck.
        if facts.empty:
            # Refuse an empty table.
            raise ValueError("facts must hold at least one deck")
        # Keep the facts as plain dictionaries.
        self.facts: list[dict[str, Any]] = facts.to_dict("records")
        # Keep the labels.
        self.labels: dict[tuple[str, str], str] = labels

    # Define ``_fact``: find the company that a text is about.
    def _fact(self, text: str) -> dict[str, Any]:
        """Return the facts of the company named in ``text``."""
        # Visit each company.
        for fact in self.facts:
            # Test whether the text names it.
            if fact["company_name"] in text:
                # Return its facts.
                return fact
        # Refuse a text about no known company.
        raise LookupError("the text names no synthetic company")

    # Define ``_draw``: a repeatable number from a text.
    @staticmethod
    def _draw(key: str, size: int) -> int:
        """Return a repeatable whole number from 0 to ``size - 1``."""
        # Hash the text and reduce it to the range.
        return int(hashlib.sha256(key.encode()).hexdigest(), 16) % size

    # Define ``profile``: the profiling pass.
    def profile(self, prompt: str) -> str:
        """Return the seven profile fields of a deck as JSON."""
        # Find the company.
        fact: dict[str, Any] = self._fact(prompt)
        # Return the fields that the schema requires.
        return json.dumps(
            {
                "company_name": fact["company_name"],
                "sector": fact["sector"],
                "stage": fact["stage"],
                "capital_ask": fact["ask"],
                "revenue_band": None,
                "geography": fact["geography"],
                "founders": [{"name": fact["founder"], "role": "CEO"}],
            }
        )

    # Define ``complete``: the scoring pass and the sceptic pass.
    def complete(self, messages: list[dict[str, str]], **settings: Any) -> str:
        """Return six scores, or the sceptic's six proposals, as JSON."""
        # Join the messages into one text.
        text: str = " ".join(message["content"] for message in messages)
        # Find the company.
        fact: dict[str, Any] = self._fact(text)
        # Read its deck identifier.
        deck: str = fact["deck_id"]
        # Collect the answer.
        answer: dict[str, Any] = {}
        # Visit the six categories.
        for category in CATEGORIES:
            # Name this deck and category.
            key: str = f"{deck}:{category}"
            # Recognise the sceptic's prompt by its role marker.
            if "SCEPTIC REVIEW" in text:
                # Object to about one category in four.
                objects: bool = self._draw(f"sceptic:{key}", 4) == 0
                # Propose a lower score, or 100, which changes nothing.
                answer[category] = {
                    "proposed_score": (
                        40 + self._draw(f"low:{key}", 25) if objects else 100
                    ),
                    "named_contradiction": (
                        "Source 2 contradicts it." if objects else None
                    ),
                }
                # Go to the next category.
                continue
            # Read the evidence label.
            label: str = self.labels[(deck, category)]
            # Mix chance with a planted trace of the outcome.
            score: int = (
                45
                + self._draw(f"score:{key}", 40)
                + int(4 * min(fact["multiple"], 3))
            )
            # Add the score, the label, its source and a reason.
            answer[category] = {
                "score": min(score, 100),
                "label": label,
                "citation": {"external": 2, "registry": 1}.get(label),
                "justification": f"Synthetic reason for {category}.",
            }
        # Wrap the sceptic's proposals; return the scores as they are.
        return json.dumps(
            {"categories": answer} if "SCEPTIC REVIEW" in text else answer
        )

    # Define ``search``: the web search.
    def search(self, query: str) -> list[dict[str, str]]:
        """Return five invented results for ``query``."""
        # Give each query its own address.
        site: str = f"https://news{self._draw(query, 10**9)}.example.org"
        # Return the results in rank order.
        return [
            {
                "title": f"Result {rank}: {query}",
                "url": f"{site}/{rank}",
                "snippet": "Synthetic.",
                "backend": "synthetic",
            }
            for rank in range(1, 6)
        ]

    # Define ``crawl``: the page download.
    def crawl(self, url: str) -> dict[str, Any]:
        """Return an invented page for ``url``."""
        # Return the four fields that the crawl step reads.
        return {
            "http_status": 200,
            "content_type": "text/html",
            "page_published_date": None,
            "raw_text": f"Synthetic article at {url}. "
            + "It describes the market. " * 20,
        }

    # Define ``registry``: the company registry.
    def registry(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Return the invented registry record of the requested company."""
        # Visit each company.
        for fact in self.facts:
            # Compare the company numbers.
            if fact["company_number"] == request.get("company_number"):
                # Return the fields that the study passes to the model, and
                # empty values for the fields that it excludes.
                return {
                    "company_number": fact["company_number"],
                    "registered_name": fact["company_name"],
                    "company_status": "active",
                    "incorporation_date": "2015-01-15",
                    "charge_count": 0,
                    "outstanding_count": 0,
                    "satisfied_count": 0,
                    "active_officers": [
                        {
                            "officer_name": fact["founder"],
                            "appointed_on": "2015-01-15",
                            "resigned_on": None,
                            "is_active": True,
                        }
                    ],
                    "filing_history": [],
                    "accounts": {},
                    "insolvency": None,
                    "persons_with_significant_control": [],
                    "prior_names": [],
                }
        # Report that the company is unknown.
        return None


# Create the stand-ins.
services: SyntheticServices = SyntheticServices(deck_facts, labels)
```

The second cell builds the proof of isolation:

```python
# Import the parser that reads the notebook's code without running it.
import ast

# Name the notebook that defines the pipeline.
NOTEBOOK: str = (
    "evidence_gated_agentic_harness_for_venture_capital_deal_triage"
    "_draft.ipynb"
)


# Define ``task_import_graph``: find which task cells use which others.
def task_import_graph(notebook: Path | str) -> dict[str, list[str]]:
    """
    Map every task cell to the task cells whose names it uses.

    Task 10 seals the evidence only if retrieval (Tasks 7 to 9) and
    scoring (Tasks 11 to 13) cannot reach each other. In one notebook
    there are no imports to inspect, so this map supplies the proof.

    Parameters
    ----------
    notebook : Path | str
        The notebook file.

    Returns
    -------
    dict[str, list[str]]
        ``task_N`` to the sorted names of the tasks it uses.

    Raises
    ------
    FileNotFoundError
        If the notebook does not exist.
    ValueError
        If the notebook does not define all 27 orchestrators.
    """
    # Turn the argument into a path.
    source: Path = Path(notebook)
    # Require the file.
    if not source.is_file():
        # Name the missing file.
        raise FileNotFoundError(f"{source.resolve()} does not exist")
    # Read the notebook.
    cells: list[dict[str, Any]] = json.loads(
        source.read_text(encoding="utf-8")
    )["cells"]
    # Hold the code of each task, and the task that owns each name.
    trees: dict[str, ast.Module] = {}
    # Hold the owner of each top-level name.
    owner: dict[str, str] = {}
    # Visit the code cells.
    for cell in (c for c in cells if c["cell_type"] == "code"):
        # Parse the cell.
        tree: ast.Module = ast.parse("".join(cell["source"]))
        # List its functions and classes.
        names: list[str] = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
        # List its constants.
        names += [
            t.id
            for n in tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            if isinstance(t, ast.Name)
        ]
        # Find the orchestrator that names the task.
        task: str | None = next(
            (n[4:] for n in names if n.startswith("run_task_")), None
        )
        # Skip a cell without one, such as the import cell.
        if task is not None:
            # Keep the code.
            trees[task] = tree
            # Record the owner of each name.
            owner.update({name: task for name in names})
    # Require all 27 tasks.
    if len(trees) != 27:
        # Give the number found.
        raise ValueError(f"expected 27 task cells, found {len(trees)}")
    # Return, for each task, the other tasks whose names it reads.
    return {
        task: sorted(
            {
                owner[n.id]
                for n in ast.walk(tree)
                if isinstance(n, ast.Name) and n.id in owner
            }
            - {task}
        )
        for task, tree in trees.items()
    }


# Build the map.
module_graph: dict[str, list[str]] = task_import_graph(NOTEBOOK)
# Show the retrieval tasks and the scoring tasks.
for task_number in (7, 8, 9, 11, 12, 13):
    # Print what each one uses.
    print(f"task_{task_number} uses {module_graph[f'task_{task_number}']}")
```

Output:

```text
task_7 uses ['task_6']
task_8 uses ['task_6']
task_9 uses ['task_6']
task_11 uses []
task_12 uses ['task_1', 'task_11']
task_13 uses ['task_1', 'task_11']
```

Retrieval (Tasks 7 to 9) uses only Task 6, the profiling pass, and scoring (Tasks 11 to 13) uses only Tasks 1 and 11, so neither side can call the other.

### **Step 4: Executing the Pipeline (`run_task_27`)**

**Methodology:**

1.  **Request.** `PipelineRequest` checks its fields when it is created.
2.  **Order.** The sealing time must come before the scoring time, because the evidence is frozen first.
3.  **Failures.** With `stop_on_failure=False`, a failed task is recorded and the later tasks still run, as long as their inputs exist. A task that needs a missing result ends the run with a `PipelineBindingError`.
4.  **Time.** The run took about seven minutes on the test machine. Most of that goes to Task 14, which writes the audit store, and to the 10,000 bootstrap resamples of Tasks 16 to 18.

```python
# Import the temporary folder tool.
import tempfile

# Create a new folder for the files of this run.
output_dir: Path = Path(tempfile.mkdtemp(prefix="dealsflow_"))
# Describe the run.
request: PipelineRequest = PipelineRequest(
    # Pass the eight tables, the settings and the deck files.
    frames=frames,
    study_configuration=config,
    pdf_bytes_by_deck_id=pdf_bytes_by_deck_id,
    # Pass the output folder and the working folder.
    output_dir=output_dir,
    module_dir=Path.cwd(),
    # Pass the seven services.
    completion_client=services.complete,
    profiling_completion_fn=services.profile,
    search_fn=services.search,
    crawl_fn=services.crawl,
    robots_fn=lambda url: None,
    sleep_fn=lambda seconds: None,
    registry_lookup_fn=services.registry,
    # Name the configuration, the model and the tenant.
    configuration_id="full",
    model_id=config["llm"]["identity"]["scoring_model_id"],
    tenant_id="11111111-1111-4111-8111-111111111111",
    # Seal the evidence three hours before the first scoring call.
    assembly_timestamp_utc="2026-11-03T09:00:00Z",
    run_timestamp_utc="2026-11-03T12:00:00Z",
    # Bound the prompt and the evidence, in tokens.
    max_prompt_tokens=100_000,
    total_budget_tokens=4_000,
    # Remove text that tries to instruct the model.
    instruction_patterns=[r"(?i)ignore (all )?previous instructions"],
    # Name the sites that must not be crawled (none here).
    tos_restricted_domains=[],
    # Pass no expected fingerprint of the settings.
    expected_configuration_hash=None,
    # Pass the proof that retrieval and scoring are separate.
    module_graph=module_graph,
    # Continue after a failed stage and record it.
    stop_on_failure=False,
)

# Run Tasks 1 to 26 in order.
study: dict[str, Any] = run_task_27(request)
# Print the overall status.
print("status:", study["status"], "| first failed task:", study["halted_at"])
# Print the finished tasks.
print("finished tasks:", study["executed_tasks"])
# Visit the stages that failed.
for stage in study["stage_outcomes"]:
    # Test the status.
    if stage["status"] != "ok":
        # Print the reason.
        print(f"task {stage['task_index']}: {stage['error'][:300]}")
# Print the decks removed during the run and the number of files.
print(
    "removed decks:",
    len(study["excluded_decks"]),
    "| files:",
    len(study["written_paths"]),
)
```

Output:

```text
status: halted | first failed task: 25
finished tasks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26]
task 25: execution_gate is false: 36 bucket d target(s): auc0_full, auc2_full, claims_fully_supported_pct, claims_inaccessible_pct, claims_partly_supported_pct, corrections_by_type.qualify, corrections_by_type.repair, corrections_total, corroboration_rate_2x_plus, corroboration_rate_overall, corroboration_ra
removed decks: 0 | files: 83
```

The status `halted` is the correct outcome here. Task 25 compares the results with those printed in the paper, finds that 36 of them differ, and closes its gate. Invented scores and reviews cannot reproduce the published results, and a pipeline that reported success on them would be at fault. The other 25 tasks finished, and no deck was removed.

**Running with real services.** The notebook also holds builders for the real services. They were constructed offline for this guide but not called, so test them on a few decks first. The real calls cost money and send deck text to outside providers.

```python
# Build the scoring client. It reads AZURE_OPENAI_KEY, AZURE_OPENAI_ENDPOINT
# and AZURE_OPENAI_API_VERSION from the environment.
completion_client = build_azure_completion_client_task_11(config)
# Build the profiling function from the same three variables.
profiling_completion_fn = build_azure_completion_fn_task_6(study_configuration=config)
# Build the registry lookup. It reads COMPANIES_HOUSE_API_KEY.
registry_lookup_fn = build_companies_house_lookup_task_9(config)
```

For live web retrieval, install the two optional packages listed in `requirements.txt`, `ddgs` and `crawl4ai`, and pass your own `search_fn`, `crawl_fn` and `robots_fn`.

### **Step 5: Reading the Results**

The function returns a dictionary. Its main entries are:

*   `status`, `executed_tasks`, `failed_tasks` and `halted_at`: how the run went;
*   `stage_outcomes`: the status, the time and any error of every task;
*   `task_results`: the result of every finished task, by task number;
*   `written_paths`: the files that the run wrote beneath `output_dir`;
*   `hand_off_disclosures`: the assumptions that the run made and had to disclose.

```python
# Read the results by task number.
results: dict[int, Any] = study["task_results"]
# Read the outcome classes (Task 3).
classes: pd.DataFrame = results[3]["class_reconciliation"]
# Print the count and the aggregate multiple of each class (Table 1).
print(
    classes[["outcome_class_derived", "n", "aggregate_multiple"]]
    .round(2)
    .to_string(index=False)
)
# Read the point estimates and the intervals (Task 16).
estimates: pd.DataFrame = results[16]["marginal_estimates"].merge(
    results[16]["bootstrap_intervals"], on=["configuration", "statistic"]
)
# Select the full pipeline and the score without guardrails.
chosen: pd.DataFrame = estimates[
    estimates["configuration"].isin(["unconstrained", "full"])
]
# Print the three statistics of both, with 95% intervals.
print(
    chosen[["configuration", "statistic", "point_estimate", "lower", "upper"]]
    .round(3)
    .to_string(index=False)
)
# Read the paired comparisons (Task 18).
contrasts: pd.DataFrame = results[18]["contrasts"]
# Print the effect of the guardrails on each statistic.
print(
    contrasts.loc[
        contrasts["contrast_id"] == "full_minus_unconstrained",
        ["metric", "point_estimate", "ci_low", "ci_high"],
    ]
    .round(3)
    .to_string(index=False)
)
# Read what each guardrail did to the composite score.
guardrails: pd.DataFrame = results[18]["guardrail_accounting"]
# Print the decks lowered, the mean reduction and the number of increases.
print(
    guardrails[
        [
            "guardrail",
            "n_affected",
            "mean_reduction_all_deals",
            "n_composite_increases",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
# Read the leakage diagnostic (Task 19).
kruskal: dict[str, Any] = results[19]["kruskal_wallis"]
# Print the Kruskal-Wallis test over the outcome buckets (Table 4).
print(
    f"corroboration by outcome: H({kruskal['df']}) = {kruskal['H']:.2f}, "
    f"p = {kruskal['p_value']:.3f}"
)
# Read the timing study (Task 22).
saving: dict[str, Any] = results[22]["saving"]
# Print the mean minutes and the paired saving.
print(
    f"minutes: manual {saving['manual_mean']:.1f}, "
    f"assisted {saving['assisted_total_mean']:.1f}, "
    f"saved {saving['paired_delta_mean']:.1f}"
)
# Print the raw agreement of the two reviewers (Task 23).
print(
    f"claims rated: {results[23]['n_claims']}, "
    f"agreement {results[23]['observed_agreement']:.3f}"
)
# Print the size of the correction log (Task 24).
print(
    f"corrections: {results[24]['n_corrections']} in "
    f"{results[24]['n_reports_with_correction']} reports"
)
```

Output:

```text
outcome_class_derived   n  aggregate_multiple
      active_breakout  15                4.61
     active_up_valued  50                1.67
  active_held_at_cost 102                1.00
      active_impaired  14                0.54
        exited_profit   3                4.44
       exited_at_cost   2                1.00
          exited_loss  10                0.30
          written_off  47                0.00
configuration    statistic  point_estimate  lower  upper
unconstrained spearman_rho           0.638  0.519  0.735
unconstrained        auc_0           0.769  0.683  0.849
unconstrained        auc_2           0.933  0.878  0.976
         full spearman_rho           0.561  0.422  0.675
         full        auc_0           0.754  0.666  0.835
         full        auc_2           0.832  0.715  0.929
      metric  point_estimate  ci_low  ci_high
spearman_rho          -0.077  -0.176    0.012
       auc_0          -0.015  -0.070    0.039
       auc_2          -0.101  -0.206   -0.020
guardrail  n_affected  mean_reduction_all_deals  n_composite_increases
  ceiling          71                      1.58                      0
  sceptic         106                      2.89                      0
corroboration by outcome: H(4) = 3.55, p = 0.470
minutes: manual 46.1, assisted 17.3, saved 28.8
claims rated: 240, agreement 0.929
corrections: 36 in 20 reports
```

The first table counts the deals of each outcome class. The next two hold the ranking statistics and the paired comparisons: $\rho$ is the rank correlation between the score and the multiple, `auc_0` separates the deals that kept some value from the write-offs, and `auc_2` separates the deals above twice the money from the rest. The fourth table shows what each guardrail did to the scores, and the last four lines summarise the leakage diagnostic and the human studies.

**How to read these numbers.**

*   **Classes.** The counts and multiples equal those of Table 1, because the synthetic portfolio was built from them.
*   **Ranking.** The full pipeline reaches $\rho$ = 0.561 and an `auc_0` of 0.754. This is the signal planted in Step 3, seen through the pipeline's arithmetic. It says nothing about the skill of a real model.
*   **Guardrails.** Both may only lower a score, and neither raised one: the last column is zero. The ceiling lowered 71 of the 142 decks and the sceptic pass 106.
*   **Cost of the guardrails.** All three statistics fall when the guardrails are added. Only the interval for `auc_2` excludes zero; the other two do not.
*   **Leakage diagnostic.** The test finds no link between corroboration and outcome (p = 0.470). None was planted, because the evidence labels were drawn without looking at the outcome.
*   **Human studies.** The minutes, the agreement rate and the corrections are invented inputs, so the 28.8 minutes saved is not a finding.

### **Summary of the Execution Flow**

1.  **Data generation:** eight synthetic tables and 142 PDF decks are built, with the portfolio matched to the paper's published counts and totals.
2.  **Configuration:** `config.yaml` is read into `config` and checked against the paper's weights and ceilings.
3.  **Services:** offline stand-ins replace the language model, the web and the registry, and the notebook's own code proves that retrieval and scoring are separate.
4.  **Validation and outcomes (Tasks 1 to 4):** the inputs are validated, the portfolio is reconciled, the eight outcome classes are assigned, and the right-censoring of young deals is diagnosed.
5.  **Decks and evidence (Tasks 5 to 10):** the decks are read and profiled, the evidence is searched, crawled and looked up in the registry, and each deck's evidence is sealed before any scoring.
6.  **Scoring (Tasks 11 to 13):** one pass rates the six categories, code applies the ceiling of Eq. (2) and the composite of Eq. (1), and the sceptic pass may lower a score but never raise it.
7.  **Record (Task 14):** every score, source and decision is written to an append-only audit store.
8.  **Evaluation (Tasks 15 to 18):** the baselines are fitted, and the statistics, their bootstrap intervals and the paired comparisons are computed.
9.  **Diagnostics and human studies (Tasks 19 to 24):** the leakage test, the label audit, the timing study, the claim ratings and the corrections are analysed.
10. **Comparison and assembly (Tasks 25 and 26):** the results are compared with the paper, which closes the gate for invented data, and the final artefacts are assembled.
