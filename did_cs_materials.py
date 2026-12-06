"""Material-specific Callaway–Sant'Anna estimates for the DRS panel data."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from csdid.att_gt import ATTgt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "did_output_materials"
FIG_DIR = ROOT / "figures"
MATERIALS = ("plastic", "metal", "glass")
ANTICIPATION = 1
SEED = 12345
CONTROL_GROUP = "notyettreated"


def _material_sample(material: str) -> tuple[str, pd.DataFrame, dict[str, int], pd.DataFrame, pd.DataFrame]:
    outcome = f"{material}_recycling_rate"
    data = pd.read_csv(DATA_DIR / f"drs_recycling_panel_{material}_2024.csv")
    if data.duplicated(["geo", "year"]).any():
        raise ValueError(f"{material}: duplicate country-year observations")
    if not data["has_drs"].dropna().isin([0, 1]).all():
        raise ValueError(f"{material}: has_drs must be binary")
    for geo, country_panel in data.sort_values("year").groupby("geo"):
        treatment_path = country_panel["has_drs"].fillna(0)
        if treatment_path.diff().lt(0).any():
            raise ValueError(f"{material}: treatment is not absorbing for {geo}")

    raw_outcome = data[outcome].copy()
    invalid = raw_outcome.notna() & ~raw_outcome.between(0, 100)
    invalid_rows = data.loc[
        invalid, ["geo", "country", "year", outcome, "rate_flag"]
    ].copy()
    data.loc[invalid, outcome] = np.nan

    start_col = f"{material}_drs_start"
    first_treated = data.loc[data["has_drs"].eq(1)].groupby("geo")["year"].min()
    data["g"] = data["geo"].map(first_treated).fillna(0).astype(int)
    cohorts = (
        data.groupby("geo")
        .agg(
            country=("country", "first"),
            g=("g", "first"),
            material_start=(start_col, "first"),
            drs_start_used=("drs_start_used", "first"),
            drs_start_deck=("drs_start_deck", "first"),
            start_check=("drs_start_check", "first"),
        )
        .reset_index()
    )

    observed_years = data.dropna(subset=[outcome]).groupby("geo")["year"].apply(
        lambda years: set(years.astype(int))
    )
    units = data.groupby("geo").agg(country=("country", "first"), g=("g", "first"))
    units["first_obs"] = observed_years.map(min)
    units["last_obs"] = observed_years.map(max)
    units = units[units["first_obs"].notna()].copy()
    units["pre_obs"] = [
        sum(year < g for year in observed_years[geo]) if g > 0 else np.nan
        for geo, g in units["g"].items()
    ]
    reference_year = units["g"] - 1 - ANTICIPATION
    units["has_reference"] = [
        g == 0 or int(reference_year.loc[geo]) in observed_years[geo]
        for geo, g in units["g"].items()
    ]

    already_treated = units.index[
        (units["g"] > 0) & (units["g"] <= units["first_obs"])
    ]
    insufficient_pre = units.index[
        (units["g"] > 0)
        & ~units.index.isin(already_treated)
        & ((units["pre_obs"] < ANTICIPATION + 1) | ~units["has_reference"])
    ]
    excluded = already_treated.union(insufficient_pre)
    treated_after_outcome = units.index[
        (units["g"] > 0)
        & ~units.index.isin(excluded)
        & (units["g"] > units["last_obs"])
    ]
    units.loc[treated_after_outcome, "g"] = 0

    sample = data.loc[~data["geo"].isin(excluded)].copy()
    sample["g"] = sample["geo"].map(units["g"])
    sample = sample.dropna(subset=[outcome]).copy()
    sample["id"] = pd.factorize(sample["geo"])[0] + 1
    sample = sample.sort_values(["id", "year"]).reset_index(drop=True)

    kept_units = units.loc[~units.index.isin(excluded)]
    audit = {
        "material": material,
        "panel_rows": len(data),
        "countries_with_outcome": len(units),
        "valid_outcome_country_years": int(data[outcome].notna().sum()),
        "invalid_rate_values_removed": int(invalid.sum()),
        "countries_excluded_no_preperiod": len(excluded),
        "treated_countries_in_estimation": int(kept_units["g"].gt(0).sum()),
        "not_yet_or_never_treated_controls": int(kept_units["g"].eq(0).sum()),
        "estimation_rows": len(sample),
    }
    cohorts["treatment_start_check"] = np.select(
        [
            cohorts["g"].eq(0),
            cohorts["material_start"].le(2000),
            cohorts["material_start"].eq(cohorts["g"]),
        ],
        ["not treated in panel", "treatment predates panel", "matches panel"],
        default="CHECK: start-year mismatch",
    )
    return outcome, sample, audit, invalid_rows, cohorts


def _quantity_sample(
    material: str, outcome: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Prepare quantity outcomes on the same eligible sample as the rate model."""
    _, rate_sample, rate_audit, _, _ = _material_sample(material)
    quantities = pd.read_csv(DATA_DIR / "eurostat_packaging_quantities_kg_per_capita.csv")
    quantities = quantities.loc[
        quantities["material"].eq(material),
        ["geo", "year", "generated_kg_per_capita", "recycled_kg_per_capita"],
    ]
    sample = rate_sample[["geo", "country", "year", "g", "id"]].merge(
        quantities,
        on=["geo", "year"],
        how="inner",
        validate="one_to_one",
    )
    if sample[outcome].dropna().lt(0).any():
        raise ValueError(f"{material}: negative values in {outcome}")
    sample = sample.dropna(subset=[outcome]).copy()
    sample = sample.sort_values(["id", "year"]).reset_index(drop=True)
    audit = {
        "material": material,
        "outcome": outcome,
        "countries_with_rate_sample": int(rate_sample["geo"].nunique()),
        "outcome_country_years": int(len(sample)),
        "countries_excluded_no_preperiod": rate_audit["countries_excluded_no_preperiod"],
        "treated_countries": rate_audit["treated_countries_in_estimation"],
        "not_yet_or_never_treated_controls": rate_audit[
            "not_yet_or_never_treated_controls"
        ],
    }
    if sample.empty or sample["g"].gt(0).sum() == 0:
        raise ValueError(f"{material}: no usable treated observations for {outcome}")
    return sample, audit


def _aggregate(model: ATTgt, kind: str) -> dict:
    np.random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        return model.aggte(kind, na_rm=True, clustervars=["id"]).atte


def _draw_dag() -> None:
    nodes = {
        "EU rules\nand targets": (1.2, 5.4, "cause"),
        "EPR\nschemes": (3.5, 5.4, "cause"),
        "Waste\ninfrastructure": (1.2, 4.1, "cause"),
        "Pre-DRS\nrecycling": (1.2, 2.8, "cause"),
        "Geography": (1.2, 0.9, "cause"),
        "Population\ndensity": (3.6, 2.0, "cause"),
        "Tourism\nintensity": (3.6, 0.7, "cause"),
        "Demographics": (6.2, 0.7, "cause"),
        "DRS\n(treatment)": (4.8, 4.0, "treatment"),
        "Ease of recycling\n(access)": (7.2, 3.2, "mediator"),
        "Recycling rate\n(outcome)": (9.8, 4.0, "outcome"),
    }
    edges = [
        ("EU rules\nand targets", "EPR\nschemes", 0.0),
        ("EU rules\nand targets", "DRS\n(treatment)", -0.08),
        ("EU rules\nand targets", "Recycling rate\n(outcome)", -0.16),
        ("EPR\nschemes", "DRS\n(treatment)", 0.0),
        ("EPR\nschemes", "Recycling rate\n(outcome)", -0.08),
        ("Waste\ninfrastructure", "DRS\n(treatment)", -0.06),
        ("Waste\ninfrastructure", "Recycling rate\n(outcome)", -0.12),
        ("Pre-DRS\nrecycling", "DRS\n(treatment)", 0.04),
        ("Pre-DRS\nrecycling", "Recycling rate\n(outcome)", 0.06),
        ("Geography", "Population\ndensity", 0.0),
        ("Geography", "Tourism\nintensity", 0.0),
        ("Geography", "DRS\n(treatment)", -0.07),
        ("Population\ndensity", "DRS\n(treatment)", 0.06),
        ("Population\ndensity", "Ease of recycling\n(access)", 0.0),
        ("Population\ndensity", "Recycling rate\n(outcome)", -0.08),
        ("Tourism\nintensity", "DRS\n(treatment)", -0.08),
        ("Tourism\nintensity", "Recycling rate\n(outcome)", -0.14),
        ("Demographics", "DRS\n(treatment)", -0.06),
        ("Demographics", "Recycling rate\n(outcome)", 0.0),
        ("DRS\n(treatment)", "Ease of recycling\n(access)", 0.0),
        ("DRS\n(treatment)", "Recycling rate\n(outcome)", -0.08),
        ("Ease of recycling\n(access)", "Recycling rate\n(outcome)", 0.0),
    ]
    colors = {
        "cause": "#4d4d4b",
        "treatment": "#483d8b",
        "mediator": "#087f68",
        "outcome": "#483d8b",
    }
    width, height = 1.85, 0.78
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 11.1)
    ax.set_ylim(0, 6.3)
    ax.axis("off")

    for source, target, curve in edges:
        x1, y1, _ = nodes[source]
        x2, y2, _ = nodes[target]
        arrow = FancyArrowPatch(
            (x1 + width / 2, y1),
            (x2 - width / 2, y2),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.3,
            color="#656565",
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=4,
            shrinkB=4,
            zorder=1,
        )
        ax.add_patch(arrow)

    for label, (x, y, kind) in nodes.items():
        box = FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.2,
            edgecolor="#b6b6b3",
            facecolor=colors[kind],
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=9.5, zorder=3)

    legend = [
        Patch(facecolor=colors["treatment"], label="Treatment / outcome"),
        Patch(facecolor=colors["mediator"], label="Mediator"),
        Patch(facecolor=colors["cause"], label="Potential common cause"),
    ]
    ax.legend(handles=legend, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    ax.set_title(
        "Working DAG: total effect of deposit-return systems on recycling",
        loc="left",
        weight="bold",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.035,
        "Access is a possible mediator; do not control for post-treatment access when estimating the total effect.",
        ha="center",
        color="#444444",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(FIG_DIR / "drs_causal_dag.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _draw_dag()

    material_results: dict[str, dict] = {}
    summary_rows: list[dict] = []
    audit_rows: list[dict] = []
    cohort_tables: list[pd.DataFrame] = []
    cohort_effect_tables: list[pd.DataFrame] = []
    invalid_rows_by_material: list[pd.DataFrame] = []

    for material in MATERIALS:
        print(f"Preparing and estimating {material}...")
        outcome, sample, audit, invalid_rows, cohorts = _material_sample(material)
        audit_rows.append(audit)
        cohort_tables.append(cohorts.assign(material=material))
        invalid_rows_by_material.append(invalid_rows.assign(material=material))

        np.random.seed(SEED)
        with warnings.catch_warnings(record=True) as estimator_warnings:
            warnings.simplefilter("always")
            with contextlib.redirect_stdout(io.StringIO()):
                model = ATTgt(
                    yname=outcome,
                    tname="year",
                    idname="id",
                    gname="g",
                    xformla=f"{outcome} ~ 1",
                    data=sample,
                    control_group=CONTROL_GROUP,
                    anticipation=ANTICIPATION,
                    panel=True,
                    allow_unbalanced_panel=True,
                    clustervar="id",
                ).fit(est_method="dr", base_period="universal")
        empty_cells = 0
        for warning in estimator_warnings:
            message = str(warning.message)
            if message.startswith("No (treated or control) units for group"):
                empty_cells += 1
            else:
                print(f"{material}: estimator warning: {message}")
        if empty_cells:
            print(
                f"{material}: csdid omitted {empty_cells} cohort-time cells "
                "without treated or control units."
            )

        simple = _aggregate(model, "simple")
        dynamic = _aggregate(model, "dynamic")
        by_cohort = _aggregate(model, "group")
        att = float(simple["overall_att"])
        se = float(np.ravel(simple["overall_se"])[0])
        summary_rows.append(
            {
                "material": material,
                "att_pp": att,
                "se": se,
                "ci_low_95": att - 1.96 * se,
                "ci_high_95": att + 1.96 * se,
                "event_study_average_pp": float(dynamic["overall_att"]),
                "event_study_average_se": float(np.ravel(dynamic["overall_se"])[0]),
                "n_countries": int(sample["geo"].nunique()),
                "n_treated": audit["treated_countries_in_estimation"],
            }
        )

        event = pd.DataFrame(
            {
                "material": material,
                "event_time": np.ravel(dynamic["egt"]),
                "att_pp": np.ravel(np.asarray(dynamic["att_egt"], dtype=float)),
                "se": np.ravel(np.asarray(dynamic["se_egt"], dtype=float)),
            }
        )
        critical = dynamic.get("crit_val_egt")
        event["critical_value"] = (
            float(np.ravel(critical)[0]) if critical is not None else 1.96
        )
        cohort_effect = pd.DataFrame(
            {
                "material": material,
                "cohort": np.ravel(by_cohort["egt"]),
                "att_pp": np.ravel(np.asarray(by_cohort["att_egt"], dtype=float)),
                "se": np.ravel(np.asarray(by_cohort["se_egt"], dtype=float)),
            }
        )
        cohort_names = (
            sample.loc[sample["g"].gt(0)]
            .groupby("g")["country"]
            .agg(lambda names: ", ".join(sorted(names.unique())))
        )
        cohort_effect["countries"] = cohort_effect["cohort"].map(cohort_names)
        cohort_effect["ci_low_95"] = cohort_effect["att_pp"] - 1.96 * cohort_effect["se"]
        cohort_effect["ci_high_95"] = cohort_effect["att_pp"] + 1.96 * cohort_effect["se"]
        cohort_effect_tables.append(cohort_effect)
        material_results[material] = {
            "sample": sample,
            "event": event,
            "cohort_effect": cohort_effect,
            "model": model,
        }

    summary = pd.DataFrame(summary_rows)
    audit = pd.DataFrame(audit_rows)
    event_study = pd.concat(
        [result["event"] for result in material_results.values()],
        ignore_index=True,
    )
    cohort_effects = pd.concat(cohort_effect_tables, ignore_index=True)
    cohorts = pd.concat(cohort_tables, ignore_index=True)
    invalid = pd.concat(invalid_rows_by_material, ignore_index=True)

    summary.to_csv(OUT_DIR / "material_att_summary.csv", index=False)
    audit.to_csv(OUT_DIR / "material_sample_audit.csv", index=False)
    event_study.to_csv(OUT_DIR / "material_event_study.csv", index=False)
    cohort_effects.to_csv(OUT_DIR / "material_cohort_effects.csv", index=False)
    cohorts.to_csv(OUT_DIR / "material_cohort_audit.csv", index=False)
    invalid.to_csv(OUT_DIR / "out_of_range_rates.csv", index=False)
    leads = event_study.loc[
        event_study["event_time"].between(-6, -3) & event_study["se"].notna()
    ].copy()
    leads["ci_low_95"] = leads["att_pp"] - leads["critical_value"] * leads["se"]
    leads["ci_high_95"] = leads["att_pp"] + leads["critical_value"] * leads["se"]
    leads["ci_excludes_zero"] = (leads["ci_low_95"] > 0) | (leads["ci_high_95"] < 0)
    pretrend = (
        leads.groupby("material")
        .agg(
            preperiod_estimates=("event_time", "count"),
            pointwise_ci_excludes_zero=("ci_excludes_zero", "sum"),
            mean_absolute_lead_att=("att_pp", lambda values: values.abs().mean()),
        )
        .reset_index()
    )
    pretrend.to_csv(OUT_DIR / "material_pretrend_checks.csv", index=False)

    print(
        "Callaway–Sant'Anna | DR | not-yet-treated controls | "
        f"anticipation={ANTICIPATION} | no covariates"
    )
    print("Invalid recycling rates outside [0, 100] are missing in estimation and saved for review.")
    print("\nSample audit")
    print(audit.to_string(index=False))
    print("\nOverall ATT (percentage points; normal 95% confidence intervals)")
    print(summary.round(2).to_string(index=False))
    print("\nPre-treatment lead diagnostics (pointwise intervals; diagnostic only)")
    print(pretrend.round(2).to_string(index=False))
    print(f"\nOut-of-range observations across all materials: {len(invalid)}")
    if len(invalid):
        print(invalid.to_string(index=False))
    disputed = cohorts[cohorts["treatment_start_check"].eq("CHECK: start-year mismatch")]
    print("\nMaterial-specific start-year discrepancies needing verification")
    print(disputed.to_string(index=False) if len(disputed) else "None")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(summary))
    ax.errorbar(
        summary["att_pp"],
        y,
        xerr=[
            summary["att_pp"] - summary["ci_low_95"],
            summary["ci_high_95"] - summary["att_pp"],
        ],
        fmt="o",
        color="#315a8a",
        ecolor="#7894b5",
        capsize=4,
        markersize=7,
    )
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(y, summary["material"].str.title())
    ax.invert_yaxis()
    ax.set_xlabel("Overall ATT on recycling rate (percentage points), 95% CI")
    ax.set_title("DRS effect by material", loc="left", weight="bold")
    ax.grid(axis="x", color="#e4e3df")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cs_att_by_material.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharey=True)
    for ax, material in zip(axes, MATERIALS):
        event = material_results[material]["event"].sort_values("event_time")
        event = event[event["event_time"].between(-8, 8)]
        critical = event["critical_value"].fillna(1.96)
        ax.errorbar(
            event["event_time"],
            event["att_pp"],
            yerr=critical * event["se"],
            fmt="o-",
            color="#315a8a",
            ecolor="#7894b5",
            capsize=3,
            markersize=4,
        )
        ax.axhline(0, color="#555555", lw=1)
        ax.axvline(-1, color="#999999", lw=1, ls="--")
        ax.axvline(0, color="#c65d32", lw=1, ls=":")
        ax.set_title(material.title(), weight="bold")
        ax.set_xlabel("Years from DRS start")
        ax.grid(color="#e4e3df")
    axes[0].set_ylabel("ATT (percentage points), 95% CI")
    fig.suptitle("Event study: pre-trends and post-launch effects", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cs_event_study_by_material.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharex=True)
    for ax, material in zip(axes, MATERIALS):
        country_effects = material_results[material]["cohort_effect"].sort_values("att_pp")
        y = np.arange(len(country_effects))
        ax.errorbar(
            country_effects["att_pp"],
            y,
            xerr=[
                country_effects["att_pp"] - country_effects["ci_low_95"],
                country_effects["ci_high_95"] - country_effects["att_pp"],
            ],
            fmt="o",
            color="#315a8a",
            ecolor="#7894b5",
            capsize=3,
            markersize=4,
        )
        ax.axvline(0, color="#555555", lw=1)
        ax.set_yticks(y, country_effects["countries"])
        ax.set_title(material.title(), weight="bold")
        ax.grid(axis="x", color="#e4e3df")
    axes[0].set_ylabel("Adoption cohort (country or countries)")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlabel("Cohort ATT (percentage points), 95% CI")
    fig.suptitle("Cohort effects reveal country-level heterogeneity", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cs_cohort_effects_by_material.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    glass = invalid[invalid["material"].eq("glass")]
    if len(glass):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.scatter(
            glass["year"],
            glass["glass_recycling_rate"],
            color="#bd4a35",
            alpha=0.8,
        )
        for row in glass.itertuples(index=False):
            ax.annotate(
                row.geo,
                (row.year, row.glass_recycling_rate),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=8,
            )
        ax.axhline(100, color="#555555", lw=1, ls="--")
        ax.set(
            xlabel="Year",
            ylabel="Reported glass recycling rate (%)",
            title="Glass rates outside the possible 0–100% range",
        )
        ax.grid(axis="y", color="#e4e3df")
        fig.tight_layout()
        fig.savefig(
            FIG_DIR / "glass_out_of_range_rates.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)

    quantity_rows: list[dict] = []
    quantity_audit_rows: list[dict] = []
    quantity_events: list[pd.DataFrame] = []
    for material in MATERIALS:
        for quantity_outcome in ("recycled_kg_per_capita", "generated_kg_per_capita"):
            sample, quantity_audit = _quantity_sample(material, quantity_outcome)
            quantity_audit_rows.append(quantity_audit)
            np.random.seed(SEED)
            with warnings.catch_warnings(record=True) as estimator_warnings:
                warnings.simplefilter("always")
                with contextlib.redirect_stdout(io.StringIO()):
                    model = ATTgt(
                        yname=quantity_outcome,
                        tname="year",
                        idname="id",
                        gname="g",
                        xformla=f"{quantity_outcome} ~ 1",
                        data=sample,
                        control_group=CONTROL_GROUP,
                        anticipation=ANTICIPATION,
                        panel=True,
                        allow_unbalanced_panel=True,
                        clustervar="id",
                    ).fit(est_method="dr", base_period="universal")
            empty_cells = sum(
                str(warning.message).startswith("No (treated or control) units for group")
                for warning in estimator_warnings
            )
            for warning in estimator_warnings:
                message = str(warning.message)
                if not message.startswith("No (treated or control) units for group"):
                    print(
                        f"{material} {quantity_outcome}: estimator warning: {message}"
                    )
            if empty_cells:
                print(
                    f"{material} {quantity_outcome}: csdid omitted {empty_cells} "
                    "cohort-time cells without treated or control units."
                )

            simple = _aggregate(model, "simple")
            dynamic = _aggregate(model, "dynamic")
            att = float(simple["overall_att"])
            se = float(np.ravel(simple["overall_se"])[0])
            quantity_rows.append(
                {
                    **quantity_audit,
                    "att_kg_per_capita": att,
                    "se": se,
                    "ci_low_95": att - 1.96 * se,
                    "ci_high_95": att + 1.96 * se,
                }
            )
            event = pd.DataFrame(
                {
                    "material": material,
                    "outcome": quantity_outcome,
                    "event_time": np.ravel(dynamic["egt"]),
                    "att_kg_per_capita": np.ravel(
                        np.asarray(dynamic["att_egt"], dtype=float)
                    ),
                    "se": np.ravel(np.asarray(dynamic["se_egt"], dtype=float)),
                }
            )
            quantity_events.append(event)

    quantity_summary = pd.DataFrame(quantity_rows)
    quantity_audit = pd.DataFrame(quantity_audit_rows)
    quantity_event_study = pd.concat(quantity_events, ignore_index=True)
    quantity_summary.to_csv(
        OUT_DIR / "material_quantity_att_summary.csv", index=False
    )
    quantity_audit.to_csv(
        OUT_DIR / "material_quantity_sample_audit.csv", index=False
    )
    quantity_event_study.to_csv(
        OUT_DIR / "material_quantity_event_study.csv", index=False
    )
    print("\nSupplementary Callaway–Sant'Anna outcomes (kg per capita)")
    print(quantity_summary.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    labels = {
        "recycled_kg_per_capita": "Recycled packaging",
        "generated_kg_per_capita": "Generated packaging",
    }
    for ax, quantity_outcome in zip(axes, labels):
        plot_data = quantity_summary.loc[
            quantity_summary["outcome"].eq(quantity_outcome)
        ].set_index("material").reindex(MATERIALS)
        y = np.arange(len(plot_data))
        ax.errorbar(
            plot_data["att_kg_per_capita"],
            y,
            xerr=[
                plot_data["att_kg_per_capita"] - plot_data["ci_low_95"],
                plot_data["ci_high_95"] - plot_data["att_kg_per_capita"],
            ],
            fmt="o",
            color="#315a8a",
            ecolor="#7894b5",
            capsize=4,
            markersize=6,
        )
        ax.axvline(0, color="#555555", lw=1)
        ax.set_yticks(y, [material.title() for material in MATERIALS])
        ax.invert_yaxis()
        ax.set_xlabel("ATT (kg per person/year), 95% CI")
        ax.set_title(labels[quantity_outcome], weight="bold")
        ax.grid(axis="x", color="#e4e3df")
    fig.suptitle(
        "DRS effects on packaging quantities: supplementary outcomes",
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "cs_att_quantities_kg_per_capita.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
