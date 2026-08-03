"""Marketer-facing decision workspace for the Hillstrom campaign experiment.

This app productizes saved analysis artifacts. It deliberately does not fit a
model, tune a policy, or recompute final-holdout evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import altair as alt
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Hillstrom Decision Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/hillstrom_conversion.csv"
COMPARISON_PATH = PROJECT_ROOT / "reports/writeups/notebook3_model_comparison.csv"
RANKING_PATH = PROJECT_ROOT / "reports/writeups/notebook3_uplift_ranking_curves.csv"
SCORES_PATH = PROJECT_ROOT / "data/processed/notebook3_selected_policy_scores.csv"
MODEL_PATH = PROJECT_ROOT / "models/notebook3_selected_x_learner.joblib"

GLOBAL_POLICY = "Mens E-Mail"
GLOBAL_POLICY_LABEL = "Men’s email"


FALLBACK_POLICY_COMPARISON = pd.DataFrame(
    [
        {
            "policy": "Mens email for everyone",
            "policy_value": 0.012578,
            "lift_vs_no_email_pp": 0.676,
            "lift_vs_mens_global_pp": 0.000,
            "global_lift_ci_low_pp": pd.NA,
            "global_lift_ci_high_pp": pd.NA,
            "policy_auuc_pp": pd.NA,
        },
        {
            "policy": "Womens email for everyone",
            "policy_value": 0.008790,
            "lift_vs_no_email_pp": 0.297,
            "lift_vs_mens_global_pp": -0.379,
            "global_lift_ci_low_pp": pd.NA,
            "global_lift_ci_high_pp": pd.NA,
            "policy_auuc_pp": pd.NA,
        },
        {
            "policy": "No email for everyone",
            "policy_value": 0.005820,
            "lift_vs_no_email_pp": 0.000,
            "lift_vs_mens_global_pp": -0.676,
            "global_lift_ci_low_pp": pd.NA,
            "global_lift_ci_high_pp": pd.NA,
            "policy_auuc_pp": pd.NA,
        },
        {
            "policy": "Gradient-boosted X-learner",
            "policy_value": 0.010692,
            "lift_vs_no_email_pp": 0.487,
            "lift_vs_mens_global_pp": -0.189,
            "global_lift_ci_low_pp": -0.409,
            "global_lift_ci_high_pp": 0.032,
            "policy_auuc_pp": 0.230,
        },
    ]
)


POLICY_LABELS = {
    "No email for everyone": "No email",
    "Mens email for everyone": "Men’s email",
    "Womens email for everyone": "Women’s email",
    "Gradient-boosted X-learner": "Model-recommended",
}


RANKING_NOTES = {
    "No email for everyone": "Baseline: no outreach.",
    "Mens email for everyone": "Strongest validated global action.",
    "Womens email for everyone": "Positive lift, but below men’s email.",
    "Gradient-boosted X-learner": (
        "Exploratory ranking; selected in development but lost to the "
        "global policy on final evaluation."
    ),
}


THEME_DESCRIPTIONS = {
    "Prior purchase value": "How much the customer purchased previously.",
    "Purchase recency": "How recently the customer purchased.",
    "Prior purchase channel": "Whether prior purchases came through phone, web, or both.",
    "Geography category": "The coarse geography category in the source data.",
    "New versus established customer": "Whether the customer has an established purchase history.",
    "Prior merchandise mix": "Prior men’s and women’s merchandise indicators.",
    "Recency and prior-value interaction": "How recent activity changes with prior value.",
    "Customer tenure and prior-value interaction": "How prior value differs for new and established customers.",
    "Prior-value segment and channel interaction": "How value bands behave across purchase channels.",
    "Prior-value segment and recency interaction": "How value bands behave across recency windows.",
    "Geography and prior-value interaction": "How value bands vary across coarse geography categories.",
    "Other customer context": "Additional customer-history context.",
}


st.markdown(
    """
    <style>
    :root {
        --ink: #102a43;
        --muted: #627d98;
        --surface: #f7fafc;
        --line: #d9e2ec;
        --teal: #0f8b8d;
        --teal-soft: #e8f7f5;
        --amber: #e59f23;
        --amber-soft: #fff7e6;
    }
    .stApp {
        background:
            radial-gradient(circle at 88% 4%, rgba(15,139,141,.07), transparent 24rem),
            #ffffff;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 1.4rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.02em; }
    [data-testid="stSidebar"] {
        background: #f7fafc;
        border-right: 1px solid var(--line);
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 8px 24px rgba(16,42,67,.05);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    .hero {
        background: linear-gradient(120deg, #102a43 0%, #174d61 64%, #0f8b8d 130%);
        color: white;
        padding: 1.45rem 1.6rem;
        border-radius: 20px;
        box-shadow: 0 18px 44px rgba(16,42,67,.16);
        margin: .25rem 0 1.1rem 0;
    }
    .hero-kicker {
        color: #9fe4dc;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 700;
        font-size: .72rem;
        margin-bottom: .45rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 760;
        line-height: 1.25;
        margin-bottom: .4rem;
    }
    .hero-subtitle { color: #d9eaf0; font-size: .96rem; }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,.12);
        border: 1px solid rgba(255,255,255,.2);
        border-radius: 999px;
        padding: .25rem .65rem;
        margin-top: .75rem;
        font-size: .8rem;
    }
    .section-label {
        color: var(--teal);
        text-transform: uppercase;
        letter-spacing: .1em;
        font-size: .72rem;
        font-weight: 750;
        margin-bottom: .2rem;
    }
    .decision-card {
        border: 1px solid var(--line);
        border-left: 5px solid var(--teal);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        background: white;
        margin: .6rem 0 1rem 0;
    }
    .caveat-card {
        border: 1px solid #f3d18a;
        background: var(--amber-soft);
        border-radius: 14px;
        padding: .9rem 1rem;
        color: #6b4b0c;
    }
    .soft-card {
        border: 1px solid var(--line);
        background: var(--surface);
        border-radius: 14px;
        padding: 1rem;
    }
    .small-muted { color: var(--muted); font-size: .86rem; }
    div[data-baseweb="tab-list"] { gap: .4rem; }
    button[data-baseweb="tab"] {
        border-radius: 10px;
        padding-left: .8rem;
        padding-right: .8rem;
    }
    .stDownloadButton button {
        border-radius: 10px;
        border-color: #0f8b8d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_raw_data(path: Path) -> pd.DataFrame:
    """Load customer-level experiment data used for audience filtering."""
    data = pd.read_csv(path)
    data.index.name = "customer_id"
    data["zip_code"] = data["zip_code"].replace({"Surburban": "Suburban"})
    data["customer_tenure"] = data["newbie"].map(
        {1: "New customer", 0: "Established customer"}
    )
    return data


@st.cache_data(show_spinner=False)
def load_policy_comparison(path: Path) -> tuple[pd.DataFrame, bool]:
    """Load Notebook 3's final summary, falling back to its recorded values."""
    if path.exists():
        try:
            return pd.read_csv(path), False
        except (OSError, ValueError, pd.errors.ParserError):
            pass
    return FALLBACK_POLICY_COMPARISON.copy(), True


@st.cache_data(show_spinner=False)
def load_ranking_curves(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_policy_scores(path: Path) -> pd.DataFrame:
    """Load saved exploratory scores; never score or retrain in the app."""
    if not path.exists():
        return pd.DataFrame()
    try:
        scores = pd.read_csv(path).set_index("customer_index")
        scores.index.name = "customer_id"
        return scores
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return pd.DataFrame()


def _business_theme(transformed_feature: str) -> str:
    feature = transformed_feature.split("__", 1)[-1]
    if "recency_x_history" in feature:
        return "Recency and prior-value interaction"
    if "newbie_x_history" in feature:
        return "Customer tenure and prior-value interaction"
    if "history_segment_x_channel" in feature:
        return "Prior-value segment and channel interaction"
    if "history_segment_x_recency" in feature:
        return "Prior-value segment and recency interaction"
    if "zip_code_x_history_segment" in feature:
        return "Geography and prior-value interaction"
    if "history" in feature:
        return "Prior purchase value"
    if "recency" in feature:
        return "Purchase recency"
    if "channel" in feature:
        return "Prior purchase channel"
    if "zip_code" in feature:
        return "Geography category"
    if "newbie" in feature:
        return "New versus established customer"
    if feature.startswith(("mens", "womens", "prior_category_count")):
        return "Prior merchandise mix"
    return "Other customer context"


@st.cache_data(show_spinner=False)
def load_business_importance(path: Path) -> pd.DataFrame:
    """Translate saved model-native importance into marketer-friendly themes."""
    if not path.exists():
        return pd.DataFrame()
    try:
        bundle = joblib.load(path)
        research_model = bundle["model"]
        pipelines = list(research_model["response_models"].values())
        pipelines += [
            pipeline
            for pair in research_model["effect_models"].values()
            for pipeline in pair
        ]
        rows: list[tuple[str, float]] = []
        for pipeline in pipelines:
            names = pipeline.named_steps["preprocess"].get_feature_names_out()
            values = pipeline.named_steps["model"].feature_importances_
            rows.extend(zip(names, values))
        importance = pd.DataFrame(rows, columns=["feature", "importance"])
        importance["theme"] = importance["feature"].map(_business_theme)
        themes = (
            importance.groupby("theme", as_index=False)["importance"]
            .sum()
            .sort_values("importance", ascending=False)
        )
        themes["attention_share"] = themes["importance"] / themes["importance"].sum()
        themes["business_meaning"] = themes["theme"].map(THEME_DESCRIPTIONS)
        return themes
    except (OSError, KeyError, AttributeError, ValueError):
        return pd.DataFrame()


def require_columns(data: pd.DataFrame, columns: Iterable[str]) -> bool:
    return set(columns).issubset(data.columns)


def apply_audience_filters(
    data: pd.DataFrame,
    recency_range: tuple[int, int],
    history_range: tuple[float, float],
    tenure: str,
    channels: list[str],
    history_segments: list[str],
    zip_codes: list[str],
    treatment_groups: list[str],
) -> pd.DataFrame:
    """Apply only pre-existing audience fields; no outcome-based targeting."""
    mask = data["recency"].between(*recency_range)
    mask &= data["history"].between(*history_range)
    if tenure != "All customers":
        mask &= data["customer_tenure"].eq(tenure)
    mask &= data["channel"].isin(channels)
    mask &= data["history_segment"].isin(history_segments)
    mask &= data["zip_code"].isin(zip_codes)
    mask &= data["segment"].isin(treatment_groups)
    return data.loc[mask].copy()


def policy_row(comparison: pd.DataFrame, policy: str) -> pd.Series:
    matched = comparison.loc[comparison["policy"].eq(policy)]
    if matched.empty:
        return pd.Series(dtype=float)
    return matched.iloc[0]


def audience_export(filtered: pd.DataFrame) -> pd.DataFrame:
    """Create a campaign handoff without post-treatment conversion leakage."""
    export_columns = [
        "recency",
        "history_segment",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
        "segment",
    ]
    available = [column for column in export_columns if column in filtered.columns]
    export = filtered[available].copy()
    export = export.rename(columns={"segment": "historical_experiment_group"})
    export.insert(0, "customer_id", export.index)
    export["recommended_action"] = GLOBAL_POLICY
    export["policy_status"] = "Validated global policy"
    return export


def to_csv_bytes(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8")


def display_section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


if not RAW_DATA_PATH.exists():
    st.error(
        "The customer dataset is unavailable. Expected "
        f"`{RAW_DATA_PATH.relative_to(PROJECT_ROOT)}`."
    )
    st.stop()

customers = load_raw_data(RAW_DATA_PATH)
comparison, using_comparison_fallback = load_policy_comparison(COMPARISON_PATH)
ranking_curves = load_ranking_curves(RANKING_PATH)
policy_scores = load_policy_scores(SCORES_PATH)
business_importance = load_business_importance(MODEL_PATH)

required_raw_columns = [
    "recency",
    "history_segment",
    "history",
    "zip_code",
    "newbie",
    "channel",
    "segment",
]
if not require_columns(customers, required_raw_columns):
    st.error("The customer data is missing fields required by the audience builder.")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar audience controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Campaign audience")
    st.caption("Define who is eligible for this decision review.")

    recency_min, recency_max = int(customers["recency"].min()), int(
        customers["recency"].max()
    )
    selected_recency = st.slider(
        "Purchase recency (months)",
        min_value=recency_min,
        max_value=recency_max,
        value=(recency_min, recency_max),
        help="Months since the customer’s most recent purchase.",
    )

    history_min = float(customers["history"].min())
    history_max = float(customers["history"].max())
    selected_history = st.slider(
        "Prior purchase value",
        min_value=history_min,
        max_value=history_max,
        value=(history_min, history_max),
        step=10.0,
        format="$%.0f",
    )

    selected_tenure = st.selectbox(
        "Customer tenure",
        ["All customers", "Established customer", "New customer"],
    )

    all_channels = sorted(customers["channel"].dropna().unique().tolist())
    selected_channels = st.multiselect(
        "Prior purchase channel",
        all_channels,
        default=all_channels,
    )

    all_history_segments = sorted(
        customers["history_segment"].dropna().unique().tolist()
    )
    selected_segments = st.multiselect(
        "Customer value segment",
        all_history_segments,
        default=all_history_segments,
    )

    all_zip_codes = sorted(customers["zip_code"].dropna().unique().tolist())
    selected_zip_codes = st.multiselect(
        "ZIP category",
        all_zip_codes,
        default=all_zip_codes,
    )

    all_treatment_groups = [
        action
        for action in ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
        if action in customers["segment"].unique()
    ]
    selected_treatment_groups = st.multiselect(
        "Historical experiment group",
        all_treatment_groups,
        default=all_treatment_groups,
        help=(
            "This is the action assigned in the historical experiment, not "
            "the new campaign recommendation."
        ),
    )

    if not selected_channels or not selected_segments or not selected_zip_codes:
        filtered_audience = customers.iloc[0:0].copy()
    elif not selected_treatment_groups:
        filtered_audience = customers.iloc[0:0].copy()
    else:
        filtered_audience = apply_audience_filters(
            customers,
            selected_recency,
            selected_history,
            selected_tenure,
            selected_channels,
            selected_segments,
            selected_zip_codes,
            selected_treatment_groups,
        )

    audience_count = len(filtered_audience)
    audience_share = audience_count / len(customers) if len(customers) else 0
    st.divider()
    st.metric("Live audience", f"{audience_count:,}")
    st.caption(f"{audience_share:.1%} of the {len(customers):,} available customers")
    if audience_count == 0:
        st.warning("No customers match these filters. Widen the audience criteria.")
    st.markdown(
        '<div class="small-muted">Filters update every screen and export.</div>',
        unsafe_allow_html=True,
    )


mens_policy = policy_row(comparison, "Mens email for everyone")
no_email_policy = policy_row(comparison, "No email for everyone")
expected_conversion = float(mens_policy.get("policy_value", 0.012578))
expected_lift_pp = float(mens_policy.get("lift_vs_no_email_pp", 0.676))
expected_responders = round(audience_count * expected_conversion)


st.markdown(
    f"""
    <div class="hero">
        <div class="hero-kicker">Hillstrom decision workspace</div>
        <div class="hero-title">Recommended action: Send men’s email to this audience</div>
        <div class="hero-subtitle">
            Expected lift: +{expected_lift_pp:.3f} points vs no email
            &nbsp;•&nbsp; Personalization is exploratory; the global policy remains strong.
        </div>
        <div class="hero-badge">{audience_count:,} customers in the current audience</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if using_comparison_fallback:
    st.info(
        "The saved policy summary could not be loaded, so the app is using "
        "the final values recorded by Notebook 3."
    )


overview_tab, audience_tab, comparison_tab, insight_tab, export_tab = st.tabs(
    [
        "1 · Decision overview",
        "2 · Audience builder",
        "3 · Policy comparison",
        "4 · Customer & segment insight",
        "5 · Export",
    ]
)


# ---------------------------------------------------------------------------
# Screen 1: Decision overview
# ---------------------------------------------------------------------------
with overview_tab:
    display_section_label("What should I do right now?")
    st.header("Use the strongest validated action")
    st.write(
        "For customers who pass consent, suppression, frequency, and eligibility "
        "rules, the best defensible action is the **men’s email**."
    )

    kpi_one, kpi_two, kpi_three = st.columns(3)
    with kpi_one:
        st.metric("Expected conversion", f"{expected_conversion:.3%}")
    with kpi_two:
        st.metric("Lift vs no email", f"+{expected_lift_pp:.3f} pp")
    with kpi_three:
        st.metric("Expected responders", f"{expected_responders:,}")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            """
            <div class="decision-card">
                <strong>Business decision</strong><br>
                Use one global campaign action today. Keep the personalized
                X-learner as a research challenger for a future randomized test,
                not as an override for campaign operations.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Operating checklist")
        st.markdown(
            """
            - Confirm consent and contact eligibility.
            - Apply suppression and frequency-cap rules.
            - Use the men’s-email creative for the remaining audience.
            - Track conversion, margin, opt-outs, complaints, and fatigue.
            """
        )
    with right:
        st.markdown(
            """
            <div class="caveat-card">
                <strong>Confidence and caveat</strong><br>
                The experiment supports the men’s email as the best average
                action. The development-selected personalized policy lost on the
                untouched final evaluation. Customer-level uplift is uncertain
                and should not be described as causal proof.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "“Men’s email” is a treatment label. It is not a verified statement "
            "about customer gender."
        )


# ---------------------------------------------------------------------------
# Screen 2: Audience builder
# ---------------------------------------------------------------------------
with audience_tab:
    display_section_label("Who am I targeting?")
    st.header("Build and review the campaign audience")

    count_col, share_col, response_col = st.columns(3)
    count_col.metric("Selected customers", f"{audience_count:,}")
    share_col.metric("Share of source audience", f"{audience_share:.1%}")
    response_col.metric("Expected responders", f"{expected_responders:,}")

    if filtered_audience.empty:
        st.warning("No audience to preview. Adjust the filters in the sidebar.")
    else:
        st.markdown("#### Current audience profile")
        profile_one, profile_two, profile_three, profile_four = st.columns(4)
        profile_one.metric(
            "Median recency",
            f"{filtered_audience['recency'].median():.0f} months",
        )
        profile_two.metric(
            "Median prior value",
            f"${filtered_audience['history'].median():,.0f}",
        )
        profile_three.metric(
            "New customers",
            f"{filtered_audience['newbie'].mean():.1%}",
        )
        most_common_channel = filtered_audience["channel"].mode().iloc[0]
        profile_four.metric("Largest channel", most_common_channel)

        preview = filtered_audience[
            [
                "recency",
                "history_segment",
                "history",
                "customer_tenure",
                "channel",
                "zip_code",
                "segment",
            ]
        ].head(100)
        st.dataframe(
            preview,
            width="stretch",
            hide_index=False,
            column_config={
                "recency": st.column_config.NumberColumn(
                    "Recency", format="%d months"
                ),
                "history": st.column_config.NumberColumn(
                    "Prior value", format="$%.2f"
                ),
                "segment": "Historical experiment group",
            },
        )
        st.caption(
            "Preview is limited to 100 rows. Downloads include the complete "
            "filtered audience."
        )


# ---------------------------------------------------------------------------
# Screen 3: Policy comparison
# ---------------------------------------------------------------------------
with comparison_tab:
    display_section_label("Which action is best?")
    st.header("Compare the available intervention policies")

    policies_to_show = list(POLICY_LABELS)
    policy_table = comparison.loc[
        comparison["policy"].isin(policies_to_show)
    ].copy()
    policy_table["Policy"] = policy_table["policy"].map(POLICY_LABELS)
    policy_table["Conversion rate"] = policy_table["policy_value"]
    policy_table["Lift vs no email (pp)"] = policy_table[
        "lift_vs_no_email_pp"
    ]
    policy_table["Expected responders"] = (
        policy_table["policy_value"] * audience_count
    ).round().astype(int)
    policy_table["Ranking quality note"] = policy_table["policy"].map(
        RANKING_NOTES
    )
    policy_table["Status"] = policy_table["policy"].map(
        {
            "Mens email for everyone": "Recommended",
            "No email for everyone": "Baseline",
            "Womens email for everyone": "Alternative",
            "Gradient-boosted X-learner": "Exploratory",
        }
    )
    policy_table = policy_table.sort_values("Conversion rate", ascending=False)

    chart_data = policy_table[["Policy", "Conversion rate"]].copy()
    chart_data["Expected conversion (%)"] = 100 * chart_data["Conversion rate"]
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Policy:N", sort="-y", title=None),
            y=alt.Y(
                "Expected conversion (%):Q",
                title="Expected conversion (%)",
                scale=alt.Scale(zero=True),
            ),
            color=alt.condition(
                alt.datum.Policy == GLOBAL_POLICY_LABEL,
                alt.value("#0f8b8d"),
                alt.value("#b8c7d4"),
            ),
            tooltip=[
                "Policy:N",
                alt.Tooltip("Expected conversion (%):Q", format=".3f"),
            ],
        )
        .properties(height=330)
    )
    st.altair_chart(chart, width="stretch")

    st.dataframe(
        policy_table[
            [
                "Policy",
                "Status",
                "Conversion rate",
                "Lift vs no email (pp)",
                "Expected responders",
                "Ranking quality note",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Conversion rate": st.column_config.NumberColumn(format="%.3%%"),
            "Lift vs no email (pp)": st.column_config.NumberColumn(format="%.3f"),
            "Expected responders": st.column_config.NumberColumn(format="%d"),
        },
    )

    model_policy = policy_row(comparison, "Gradient-boosted X-learner")
    model_difference = float(model_policy.get("lift_vs_mens_global_pp", -0.189))
    st.markdown(
        f"""
        <div class="caveat-card">
            <strong>Decision readout:</strong> the development-selected
            personalized policy finished {abs(model_difference):.3f} percentage
            points below the men’s-email global policy on final evaluation.
            Ranking quality is useful for research, but not strong enough to
            change today’s action.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Screen 4: Customer and segment insight
# ---------------------------------------------------------------------------
with insight_tab:
    display_section_label("Why is the app recommending this?")
    st.header("Understand the evidence and its limits")

    driver_col, uncertainty_col = st.columns([1.2, 1])
    with driver_col:
        st.markdown("#### What the research model paid attention to")
        if business_importance.empty:
            st.info(
                "The optional model artifact is unavailable. The global policy "
                "still rests on the experiment-level policy comparison."
            )
        else:
            top_themes = business_importance.head(8).copy()
            driver_chart = (
                alt.Chart(top_themes)
                .mark_bar(cornerRadiusEnd=5, color="#0f8b8d")
                .encode(
                    x=alt.X(
                        "attention_share:Q",
                        title="Share of model attention",
                        axis=alt.Axis(format="%"),
                    ),
                    y=alt.Y("theme:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("theme:N", title="Business theme"),
                        alt.Tooltip(
                            "attention_share:Q",
                            title="Attention share",
                            format=".1%",
                        ),
                        alt.Tooltip(
                            "business_meaning:N", title="Business meaning"
                        ),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(driver_chart, width="stretch")
            st.caption(
                "Model attention is not direction, profit, or causal impact. "
                "It only describes where the exploratory model split most often."
            )
    with uncertainty_col:
        st.markdown("#### How strong is personalization?")
        st.markdown(
            """
            <div class="caveat-card">
                <strong>Weak and unstable.</strong><br>
                The strongest personalized point estimate changed the global
                action for only about 1% of customers, and its uncertainty range
                included no improvement. The model chosen during development
                lost on final evaluation.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("##### Business implication")
        st.write(
            "Use the global action now. If customer-level targeting matters "
            "commercially, test the saved ranking prospectively against the "
            "global policy with a randomized challenger."
        )
        if not business_importance.empty:
            st.markdown("##### Primary business themes")
            for row in business_importance.head(4).itertuples():
                st.markdown(
                    f"**{row.theme}**  \n"
                    f"<span class='small-muted'>{row.business_meaning}</span>",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("#### Which customer groups responded better historically?")
    grouping_label = st.selectbox(
        "Group the current audience by",
        [
            "Customer value segment",
            "Channel",
            "Recency band",
            "Customer tenure",
            "ZIP category",
        ],
        key="insight_grouping",
    )
    grouping_columns = {
        "Customer value segment": "history_segment",
        "Channel": "channel",
        "Recency band": "recency_band",
        "Customer tenure": "customer_tenure",
        "ZIP category": "zip_code",
    }
    insight_data = filtered_audience.copy()
    insight_data["recency_band"] = pd.cut(
        insight_data["recency"],
        bins=[0, 3, 6, 9, float("inf")],
        labels=["1–3 months", "4–6 months", "7–9 months", "10–12 months"],
        include_lowest=True,
    )
    grouping_column = grouping_columns[grouping_label]

    if insight_data.empty:
        st.info("Adjust the audience filters to see segment response patterns.")
    else:
        segment_response = (
            insight_data.groupby(
                [grouping_column, "segment"],
                observed=True,
                dropna=False,
            )["conversion"]
            .agg(customers="size", observed_conversion_rate="mean")
            .reset_index()
            .rename(
                columns={
                    grouping_column: grouping_label,
                    "segment": "Historical action",
                }
            )
        )
        segment_response["Observed conversion"] = segment_response[
            "observed_conversion_rate"
        ]
        st.dataframe(
            segment_response[
                [
                    grouping_label,
                    "Historical action",
                    "customers",
                    "Observed conversion",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "customers": st.column_config.NumberColumn(
                    "Customers", format="%d"
                ),
                "Observed conversion": st.column_config.NumberColumn(
                    format="%.2%%"
                ),
            },
        )
        st.caption(
            "Descriptive experiment history only. Small groups are noisy, and "
            "these rates are not new causal or final-holdout evaluation."
        )

    st.divider()
    st.markdown("#### Illustrative customer decisions")
    if policy_scores.empty:
        st.info(
            "Saved customer-level research scores are unavailable. The global "
            "policy remains usable without them."
        )
    else:
        audience_scores = policy_scores.loc[
            policy_scores.index.intersection(filtered_audience.index)
        ].copy()
        example_indices: list[int] = []
        for action in ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]:
            action_scores = audience_scores.loc[
                audience_scores["recommended_treatment"].eq(action)
            ]
            if not action_scores.empty:
                if action == "No E-Mail":
                    chosen = action_scores["predicted_email_uplift"].idxmin()
                else:
                    chosen = action_scores["predicted_email_uplift"].idxmax()
                example_indices.append(int(chosen))

        if not example_indices:
            st.info(
                "No scored research examples overlap the current audience. "
                "Widen the filters to view examples."
            )
        else:
            examples = filtered_audience.loc[
                example_indices,
                [
                    "recency",
                    "history",
                    "customer_tenure",
                    "channel",
                    "zip_code",
                ],
            ].join(
                policy_scores[
                    ["recommended_treatment", "predicted_email_uplift"]
                ]
            )
            examples["Exploratory uplift (pp)"] = (
                100 * examples["predicted_email_uplift"]
            )
            examples["Operating action"] = GLOBAL_POLICY
            examples = examples.drop(columns="predicted_email_uplift")
            st.dataframe(
                examples,
                width="stretch",
                column_config={
                    "history": st.column_config.NumberColumn(
                        "Prior value", format="$%.2f"
                    ),
                    "recommended_treatment": "Exploratory model suggestion",
                    "Exploratory uplift (pp)": st.column_config.NumberColumn(
                        format="%.3f"
                    ),
                },
            )
            st.caption(
                "These rows explain model logic; they do not override the "
                "validated global action or prove individual treatment effects."
            )


# ---------------------------------------------------------------------------
# Screen 5: Export and handoff
# ---------------------------------------------------------------------------
with export_tab:
    display_section_label("How do I use this in campaign operations?")
    st.header("Export a clean campaign handoff")
    st.write(
        "Downloads include the current audience and validated operating action. "
        "Historical conversion is intentionally excluded from the target list."
    )

    if filtered_audience.empty:
        st.warning("There is no audience to export. Adjust the sidebar filters.")
    else:
        export_data = audience_export(filtered_audience)
        policy_summary = pd.DataFrame(
            [
                {
                    "recommended_action": GLOBAL_POLICY,
                    "policy_status": "Validated global policy",
                    "audience_size": audience_count,
                    "expected_conversion_rate": expected_conversion,
                    "expected_lift_vs_no_email_pp": expected_lift_pp,
                    "expected_responders": expected_responders,
                    "personalization_status": (
                        "Exploratory; not proven superior to global policy"
                    ),
                }
            ]
        )
        treatment_breakdown = (
            filtered_audience.groupby("segment")
            .size()
            .rename("customers")
            .reset_index()
            .rename(columns={"segment": "historical_experiment_group"})
        )
        treatment_breakdown["recommended_action"] = GLOBAL_POLICY

        export_one, export_two, export_three = st.columns(3)
        with export_one:
            st.markdown(
                """
                <div class="soft-card">
                    <strong>Audience list</strong><br>
                    <span class="small-muted">Pre-treatment fields and the
                    campaign action.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download audience CSV",
                data=to_csv_bytes(export_data),
                file_name="hillstrom_campaign_audience.csv",
                mime="text/csv",
                width="stretch",
            )
        with export_two:
            st.markdown(
                """
                <div class="soft-card">
                    <strong>Policy summary</strong><br>
                    <span class="small-muted">Decision, lift, size, and expected
                    responders.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download policy summary",
                data=to_csv_bytes(policy_summary),
                file_name="hillstrom_policy_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        with export_three:
            st.markdown(
                """
                <div class="soft-card">
                    <strong>Treatment-group handoff</strong><br>
                    <span class="small-muted">Audience counts by historical
                    experiment group.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download group summary",
                data=to_csv_bytes(treatment_breakdown),
                file_name="hillstrom_treatment_group_summary.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()
        st.markdown("#### Export one historical treatment group")
        export_group = st.selectbox(
            "Historical group",
            ["All groups"] + all_treatment_groups,
            key="export_group",
        )
        if export_group == "All groups":
            grouped_export = export_data
            grouped_filename = "hillstrom_all_historical_groups.csv"
        else:
            grouped_export = export_data.loc[
                export_data["historical_experiment_group"].eq(export_group)
            ]
            grouped_filename = (
                "hillstrom_"
                + export_group.lower().replace(" ", "_").replace("-", "_")
                + ".csv"
            )
        st.write(f"**{len(grouped_export):,} customers** in this export.")
        st.download_button(
            "Download selected group",
            data=to_csv_bytes(grouped_export),
            file_name=grouped_filename,
            mime="text/csv",
        )

        with st.expander("Preview export schema"):
            st.dataframe(export_data.head(25), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="caveat-card">
            <strong>Before activation:</strong> campaign operations must apply
            current consent, suppression, deliverability, and frequency rules.
            This workspace supports a decision; it is not a substitute for
            customer-protection controls or causal proof.
        </div>
        """,
        unsafe_allow_html=True,
    )
