"""Production pipeline for the Hillstrom decision-intelligence project.

The pipeline turns the randomized Hillstrom email experiment into a reproducible
decision artifact. It performs six explicit stages:

1. Load and validate the raw experiment against a strict data contract.
2. Create leakage-safe pre-treatment features and documented interactions.
3. Create a treatment/outcome-stratified train/validation split.
4. Fit a gradient-boosted, three-action X-learner on the training partition.
5. Evaluate constant and personalized policies with held-out inverse-propensity
   scoring (IPS), uplift-ranking curves, and paired uncertainty intervals.
6. Select the deployable policy with a conservative promotion rule and write
   versioned, machine-readable artifacts atomically.

The promotion rule is intentionally stricter than choosing the largest point
estimate: personalization is deployed only when the lower bound of its paired
confidence interval is above the configured minimum improvement over the best
global policy. Otherwise, the best training-selected global action is used.
For the current Hillstrom data, that guardrail preserves the men's-email global
policy, matching the final notebook conclusion.

No post-treatment outcome is ever used as a customer feature. The validation
partition is not used for model fitting or global-policy selection.

Examples
--------
Run the full pipeline with default project paths::

    python src/end_to_end_pipeline.py

Write artifacts to a separate directory::

    python src/end_to_end_pipeline.py --output-dir artifacts/hillstrom_run

Validate the data and feature contract without fitting models::

    python src/end_to_end_pipeline.py --validate-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor


LOGGER = logging.getLogger("hillstrom_pipeline")

SCHEMA_VERSION = "1.0.0"
MODEL_NAME = "Gradient-boosted X-learner"
CONTROL_ACTION = "No E-Mail"
EMAIL_ACTIONS = ("Mens E-Mail", "Womens E-Mail")
ACTIONS = (CONTROL_ACTION, *EMAIL_ACTIONS)

RAW_FEATURE_COLUMNS = (
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
)
TREATMENT_COLUMN = "segment"
OUTCOME_COLUMN = "conversion"
REQUIRED_COLUMNS = (*RAW_FEATURE_COLUMNS, OUTCOME_COLUMN, TREATMENT_COLUMN)

NUMERIC_MODEL_FEATURES = (
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "history_log1p",
    "history_segment_rank",
    "prior_category_count",
    "recency_x_history",
    "newbie_x_history",
)
CATEGORICAL_MODEL_FEATURES = (
    "history_segment",
    "zip_code",
    "channel",
    "recency_band",
    "history_segment_x_channel",
    "history_segment_x_recency",
    "zip_code_x_history_segment",
)


class PipelineContractError(ValueError):
    """Raised when input data violates the pipeline's required contract."""


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for one deterministic pipeline run."""

    input_path: Path
    output_dir: Path
    validation_share: float = 0.25
    random_state: int = 42
    confidence_level: float = 0.95
    minimum_personalization_lift_pp: float = 0.0
    minimum_rows: int = 1_000
    ranking_depths: tuple[float, ...] = (
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    )

    def validate(self) -> None:
        """Validate configuration before accessing data or writing artifacts."""
        if not 0.05 <= self.validation_share <= 0.5:
            raise PipelineContractError(
                "validation_share must be between 0.05 and 0.50."
            )
        if not 0.8 <= self.confidence_level < 1.0:
            raise PipelineContractError(
                "confidence_level must be at least 0.80 and less than 1.0."
            )
        if self.minimum_rows < 1:
            raise PipelineContractError("minimum_rows must be positive.")
        if self.minimum_personalization_lift_pp < 0:
            raise PipelineContractError(
                "minimum_personalization_lift_pp cannot be negative."
            )
        if sorted(self.ranking_depths) != list(self.ranking_depths):
            raise PipelineContractError("ranking_depths must be sorted.")
        if not self.ranking_depths:
            raise PipelineContractError("ranking_depths cannot be empty.")
        if len(set(self.ranking_depths)) != len(self.ranking_depths):
            raise PipelineContractError("ranking_depths must be unique.")
        if any(depth < 0.0 or depth > 1.0 for depth in self.ranking_depths):
            raise PipelineContractError("ranking_depths must stay within [0, 1].")
        if self.ranking_depths[0] != 0.0 or self.ranking_depths[-1] != 1.0:
            raise PipelineContractError(
                "ranking_depths must start at 0.0 and end at 1.0."
            )


@dataclass(frozen=True)
class DatasetProfile:
    """Auditable summary of the validated raw experiment."""

    rows: int
    columns: int
    duplicate_rows: int
    conversions: int
    conversion_rate: float
    treatment_counts: dict[str, int]
    treatment_conversion_rates: dict[str, float]


@dataclass(frozen=True)
class DataSplit:
    """Train/validation objects with aligned indices."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    treatment_train: pd.Series
    treatment_validation: pd.Series
    outcome_train: pd.Series
    outcome_validation: pd.Series


@dataclass(frozen=True)
class PolicyStatistics:
    """Held-out policy statistics produced from per-customer IPS contributions."""

    policy_value: float
    lift_vs_no_email_pp: float
    lift_vs_global_pp: float
    global_lift_ci_low_pp: float
    global_lift_ci_high_pp: float
    standard_error_vs_global_pp: float
    matched_observations: int
    matched_share: float


@dataclass(frozen=True)
class DeploymentDecision:
    """Result of applying the conservative policy-promotion guardrail."""

    deployed_policy: str
    deployed_action: str | None
    personalization_promoted: bool
    reason: str
    expected_conversion_rate: float
    expected_lift_vs_no_email_pp: float


@dataclass(frozen=True)
class PipelineResult:
    """High-level result returned to Python callers and the CLI."""

    run_id: str
    output_dir: Path
    deployment_decision: DeploymentDecision
    artifact_paths: dict[str, Path]
    elapsed_seconds: float


def project_root() -> Path:
    """Return the repository root based on this module's location."""
    return Path(__file__).resolve().parents[1]


def configure_logging(level: str = "INFO") -> None:
    """Configure concise, timestamped CLI logging."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown log level: {level}")
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a stable SHA-256 checksum without loading the file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    """Convert common scientific Python values to JSON-safe equivalents."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime,)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _atomic_target(path: Path) -> tuple[Path, Path]:
    """Create a temporary path beside its final target for atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    return Path(temporary_name), path


def atomic_write_csv(data: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    """Write a CSV completely before atomically replacing the destination."""
    temporary, destination = _atomic_target(path)
    try:
        data.to_csv(temporary, index=index)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    """Write formatted JSON atomically."""
    temporary, destination = _atomic_target(path)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=_json_default)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_joblib_dump(payload: Any, path: Path) -> None:
    """Serialize a model bundle atomically."""
    temporary, destination = _atomic_target(path)
    try:
        joblib.dump(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the source CSV without silently coercing missing values away."""
    if not path.exists():
        raise FileNotFoundError(f"Input dataset does not exist: {path}")
    LOGGER.info("Loading raw experiment from %s", path)
    try:
        data = pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as exc:
        raise PipelineContractError(f"Unable to read input CSV: {exc}") from exc
    if data.empty:
        raise PipelineContractError("Input dataset is empty.")
    data.index.name = "customer_index"
    return data


def validate_raw_data(data: pd.DataFrame, minimum_rows: int = 1_000) -> DatasetProfile:
    """Validate schema, domains, treatment support, and outcome support.

    Duplicate customer rows are reported but not rejected because the source
    dataset does not contain a stable customer identifier and legitimate
    customers may share identical observed fields.
    """
    errors: list[str] = []
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        errors.append(f"missing required columns: {missing_columns}")
    if len(data) < minimum_rows:
        errors.append(f"expected at least {minimum_rows:,} rows; found {len(data):,}")
    if not data.index.is_unique:
        errors.append("dataframe index must be unique")

    if errors:
        raise PipelineContractError("; ".join(errors))

    missing_counts = data.loc[:, REQUIRED_COLUMNS].isna().sum()
    if missing_counts.any():
        failures = missing_counts[missing_counts.gt(0)].to_dict()
        errors.append(f"missing values detected: {failures}")

    numeric_columns = ("recency", "history", "mens", "womens", "newbie", OUTCOME_COLUMN)
    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            errors.append(f"{column!r} must be numeric")

    if not set(data[OUTCOME_COLUMN].dropna().unique()).issubset({0, 1}):
        errors.append("conversion must be binary with values 0 and 1")
    for column in ("mens", "womens", "newbie"):
        if not set(data[column].dropna().unique()).issubset({0, 1}):
            errors.append(f"{column} must be binary with values 0 and 1")
    if (data["recency"] < 0).any():
        errors.append("recency cannot be negative")
    if (data["history"] < 0).any():
        errors.append("history cannot be negative")

    observed_actions = set(data[TREATMENT_COLUMN].dropna().astype(str).unique())
    if observed_actions != set(ACTIONS):
        errors.append(
            f"treatment labels must be exactly {sorted(ACTIONS)}; "
            f"found {sorted(observed_actions)}"
        )

    treatment_outcome_counts = data.groupby(
        [TREATMENT_COLUMN, OUTCOME_COLUMN], observed=True
    ).size()
    for action in ACTIONS:
        for outcome in (0, 1):
            count = int(treatment_outcome_counts.get((action, outcome), 0))
            if count < 2:
                errors.append(
                    f"treatment/outcome cell ({action!r}, {outcome}) has {count} "
                    "rows; at least 2 are required for stratified splitting"
                )

    extracted_ranks = data["history_segment"].astype(str).str.extract(
        r"^(\d+)", expand=False
    )
    if extracted_ranks.isna().any():
        errors.append("history_segment values must begin with an integer rank")

    if errors:
        raise PipelineContractError("Raw data contract failed: " + "; ".join(errors))

    treatment_summary = data.groupby(TREATMENT_COLUMN, observed=True)[OUTCOME_COLUMN]
    profile = DatasetProfile(
        rows=len(data),
        columns=data.shape[1],
        duplicate_rows=int(data.duplicated().sum()),
        conversions=int(data[OUTCOME_COLUMN].sum()),
        conversion_rate=float(data[OUTCOME_COLUMN].mean()),
        treatment_counts={
            str(key): int(value)
            for key, value in data[TREATMENT_COLUMN].value_counts().to_dict().items()
        },
        treatment_conversion_rates={
            str(key): float(value)
            for key, value in treatment_summary.mean().to_dict().items()
        },
    )
    LOGGER.info(
        "Validated %s rows, %s conversions, %.3f%% conversion rate",
        f"{profile.rows:,}",
        f"{profile.conversions:,}",
        100 * profile.conversion_rate,
    )
    if profile.duplicate_rows:
        LOGGER.info(
            "Observed %s duplicate rows; retained because no customer ID exists",
            f"{profile.duplicate_rows:,}",
        )
    return profile


def prepare_customer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build reproducible decision-time features without treatment or outcome.

    Fixed recency bands are safe to construct before splitting. Data-derived
    quantile bands are deliberately omitted because fitting them on the full
    dataset would leak distributional information into validation.
    """
    features = data.loc[:, RAW_FEATURE_COLUMNS].copy()
    features["recency_band"] = pd.cut(
        features["recency"],
        bins=[-np.inf, 3, 6, 9, np.inf],
        labels=("1-3 months", "4-6 months", "7-9 months", "10-12 months"),
        include_lowest=True,
    )
    features["history_log1p"] = np.log1p(features["history"])
    features["history_segment_rank"] = (
        features["history_segment"]
        .astype(str)
        .str.extract(r"^(\d+)", expand=False)
        .astype("int64")
    )
    features["prior_category_count"] = features["mens"] + features["womens"]

    # Explicit business interactions requested during model development.
    features["recency_x_history"] = (
        features["recency"] * features["history_log1p"]
    )
    features["newbie_x_history"] = (
        features["newbie"] * features["history_log1p"]
    )
    features["history_segment_x_channel"] = (
        features["history_segment"].astype(str)
        + " | "
        + features["channel"].astype(str)
    )
    features["history_segment_x_recency"] = (
        features["history_segment"].astype(str)
        + " | "
        + features["recency_band"].astype(str)
    )
    features["zip_code_x_history_segment"] = (
        features["zip_code"].astype(str)
        + " | "
        + features["history_segment"].astype(str)
    )

    forbidden = {TREATMENT_COLUMN, OUTCOME_COLUMN}.intersection(features.columns)
    if forbidden:
        raise PipelineContractError(
            f"Feature preparation leaked forbidden columns: {sorted(forbidden)}"
        )
    if features.isna().any().any():
        failures = features.isna().sum()
        raise PipelineContractError(
            "Prepared features contain missing values: "
            f"{failures[failures.gt(0)].to_dict()}"
        )
    LOGGER.info(
        "Prepared %s rows and %d decision-time features",
        f"{features.shape[0]:,}",
        features.shape[1],
    )
    return features


def make_treatment_aware_split(
    features: pd.DataFrame,
    treatment: pd.Series,
    outcome: pd.Series,
    *,
    validation_share: float,
    random_state: int,
) -> DataSplit:
    """Split indices while preserving every treatment/outcome combination."""
    if not (features.index.equals(treatment.index) and features.index.equals(outcome.index)):
        raise PipelineContractError("Feature, treatment, and outcome indices are not aligned.")
    strata = treatment.astype(str) + "__outcome_" + outcome.astype(str)
    train_index, validation_index = train_test_split(
        features.index,
        test_size=validation_share,
        random_state=random_state,
        stratify=strata,
    )
    split = DataSplit(
        X_train=features.loc[train_index].copy(),
        X_validation=features.loc[validation_index].copy(),
        treatment_train=treatment.loc[train_index].astype(str).copy(),
        treatment_validation=treatment.loc[validation_index].astype(str).copy(),
        outcome_train=outcome.loc[train_index].astype("int64").copy(),
        outcome_validation=outcome.loc[validation_index].astype("int64").copy(),
    )
    if set(split.X_train.index).intersection(split.X_validation.index):
        raise PipelineContractError("Train and validation indices overlap.")
    LOGGER.info(
        "Created treatment-aware split: %s train / %s validation",
        f"{len(split.X_train):,}",
        f"{len(split.X_validation):,}",
    )
    return split


def make_preprocessor() -> ColumnTransformer:
    """Return a fresh preprocessing graph for one response/effect model."""
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(NUMERIC_MODEL_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_MODEL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_response_pipeline(random_state: int) -> Pipeline:
    """Create the shallow, regularized boosted response learner."""
    classifier = XGBClassifier(
        n_estimators=250,
        max_depth=2,
        learning_rate=0.035,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=15.0,
        reg_alpha=0.2,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline([("preprocess", make_preprocessor()), ("model", classifier)])


def make_effect_pipeline(random_state: int) -> Pipeline:
    """Create the shallow, regularized boosted treatment-effect learner."""
    regressor = XGBRegressor(
        n_estimators=200,
        max_depth=2,
        learning_rate=0.03,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=20.0,
        reg_alpha=0.2,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline([("preprocess", make_preprocessor()), ("model", regressor)])


def fit_response_models(
    X: pd.DataFrame,
    treatment: pd.Series,
    outcome: pd.Series,
    *,
    random_state: int,
) -> dict[str, Pipeline]:
    """Fit one potential-outcome response model for each randomized action."""
    template = make_response_pipeline(random_state)
    models: dict[str, Pipeline] = {}
    for action in ACTIONS:
        arm_rows = treatment.eq(action)
        arm_outcome = outcome.loc[arm_rows]
        if arm_outcome.nunique() < 2:
            raise PipelineContractError(
                f"Treatment arm {action!r} lacks both outcome classes in training."
            )
        LOGGER.info(
            "Fitting response model for %s on %s customers / %s conversions",
            action,
            f"{int(arm_rows.sum()):,}",
            f"{int(arm_outcome.sum()):,}",
        )
        model = clone(template)
        model.fit(X.loc[arm_rows], arm_outcome)
        models[action] = model
    return models


def fit_x_learner(
    X: pd.DataFrame,
    treatment: pd.Series,
    outcome: pd.Series,
    *,
    random_state: int,
) -> dict[str, Any]:
    """Fit a multi-action X-learner against the no-email control.

    For each email action, the learner imputes treatment effects separately in
    treated and control customers, fits two effect models, and combines them
    using the empirical pairwise randomization propensity.
    """
    response_models = fit_response_models(
        X, treatment, outcome, random_state=random_state
    )
    effect_models: dict[str, tuple[Pipeline, Pipeline]] = {}
    pairwise_propensities: dict[str, float] = {}

    for action_number, action in enumerate(EMAIL_ACTIONS, start=1):
        control_rows = treatment.eq(CONTROL_ACTION)
        treated_rows = treatment.eq(action)

        mu_control_on_treated = response_models[CONTROL_ACTION].predict_proba(
            X.loc[treated_rows]
        )[:, 1]
        mu_treated_on_control = response_models[action].predict_proba(
            X.loc[control_rows]
        )[:, 1]

        treated_effect = (
            outcome.loc[treated_rows].to_numpy() - mu_control_on_treated
        )
        control_effect = (
            mu_treated_on_control - outcome.loc[control_rows].to_numpy()
        )

        control_effect_model = make_effect_pipeline(random_state + action_number)
        treated_effect_model = make_effect_pipeline(random_state + action_number)
        control_effect_model.fit(X.loc[control_rows], control_effect)
        treated_effect_model.fit(X.loc[treated_rows], treated_effect)
        effect_models[action] = (control_effect_model, treated_effect_model)

        pairwise_count = int(control_rows.sum() + treated_rows.sum())
        pairwise_propensities[action] = float(treated_rows.sum() / pairwise_count)
        LOGGER.info("Fitted X-learner effect models for %s vs control", action)

    return {
        "response_models": response_models,
        "effect_models": effect_models,
        "pairwise_propensities": pairwise_propensities,
    }


def predict_x_learner(model: Mapping[str, Any], X: pd.DataFrame) -> pd.DataFrame:
    """Predict email-vs-control treatment effects for each customer."""
    scores = pd.DataFrame(0.0, index=X.index, columns=ACTIONS)
    for action in EMAIL_ACTIONS:
        control_model, treated_model = model["effect_models"][action]
        propensity = float(model["pairwise_propensities"][action])
        # Standard X-learner combination: propensity weights the control-imputed
        # effect model; one minus propensity weights the treated-imputed model.
        scores[action] = (
            propensity * control_model.predict(X)
            + (1.0 - propensity) * treated_model.predict(X)
        )
    if not np.isfinite(scores.to_numpy()).all():
        raise PipelineContractError("X-learner produced non-finite treatment scores.")
    return scores


def treatment_propensities(treatment: pd.Series) -> dict[str, float]:
    """Estimate randomized assignment probabilities from training only."""
    probabilities = treatment.astype(str).value_counts(normalize=True).to_dict()
    missing = set(ACTIONS) - set(probabilities)
    if missing:
        raise PipelineContractError(
            f"Training partition is missing treatment arms: {sorted(missing)}"
        )
    if any(probabilities[action] <= 0 for action in ACTIONS):
        raise PipelineContractError("All treatment propensities must be positive.")
    return {action: float(probabilities[action]) for action in ACTIONS}


def select_global_action(treatment: pd.Series, outcome: pd.Series) -> str:
    """Select the best constant action using training outcomes only."""
    rates = (
        pd.DataFrame({"treatment": treatment.astype(str), "outcome": outcome})
        .groupby("treatment", observed=True)["outcome"]
        .mean()
    )
    action = str(rates.idxmax())
    LOGGER.info(
        "Training-selected global action: %s (%.3f%% conversion)",
        action,
        100 * float(rates.loc[action]),
    )
    return action


def constant_policy(action: str, index: pd.Index) -> pd.Series:
    """Return a constant recommendation aligned to the requested index."""
    if action not in ACTIONS:
        raise PipelineContractError(f"Unknown action: {action}")
    return pd.Series(action, index=index, name="recommended_treatment")


def policy_contribution(
    recommendation: pd.Series,
    observed_treatment: pd.Series,
    observed_outcome: pd.Series,
    propensities: Mapping[str, float],
) -> pd.Series:
    """Return per-customer IPS contributions for offline policy evaluation."""
    recommendation = pd.Series(
        recommendation, index=observed_outcome.index, dtype="string"
    )
    observed_treatment = observed_treatment.astype("string")
    if not (
        recommendation.index.equals(observed_outcome.index)
        and observed_treatment.index.equals(observed_outcome.index)
    ):
        raise PipelineContractError(
            "Recommendation, treatment, and outcome indices must be aligned."
        )
    unknown = set(recommendation.dropna().unique()) - set(propensities)
    if unknown:
        raise PipelineContractError(
            f"Recommendations contain actions with no propensity: {sorted(unknown)}"
        )
    probability = recommendation.map(propensities).astype(float)
    if probability.isna().any() or probability.le(0).any():
        raise PipelineContractError("Invalid propensity encountered in evaluation.")
    matched = observed_treatment.eq(recommendation)
    return observed_outcome.astype(float) * matched.astype(float) / probability


def evaluate_policy(
    recommendation: pd.Series,
    observed_treatment: pd.Series,
    observed_outcome: pd.Series,
    propensities: Mapping[str, float],
    *,
    no_email_recommendation: pd.Series,
    global_recommendation: pd.Series,
    confidence_level: float,
) -> PolicyStatistics:
    """Evaluate a policy and its paired difference from the global benchmark."""
    contribution = policy_contribution(
        recommendation, observed_treatment, observed_outcome, propensities
    )
    no_email_contribution = policy_contribution(
        no_email_recommendation,
        observed_treatment,
        observed_outcome,
        propensities,
    )
    global_contribution = policy_contribution(
        global_recommendation,
        observed_treatment,
        observed_outcome,
        propensities,
    )
    paired_difference = contribution - global_contribution
    standard_error = float(paired_difference.std(ddof=1) / np.sqrt(len(contribution)))
    z_value = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    lift_vs_global = float(contribution.mean() - global_contribution.mean())
    matched = observed_treatment.astype(str).eq(recommendation.astype(str))
    return PolicyStatistics(
        policy_value=float(contribution.mean()),
        lift_vs_no_email_pp=100
        * float(contribution.mean() - no_email_contribution.mean()),
        lift_vs_global_pp=100 * lift_vs_global,
        global_lift_ci_low_pp=100 * (lift_vs_global - z_value * standard_error),
        global_lift_ci_high_pp=100 * (lift_vs_global + z_value * standard_error),
        standard_error_vs_global_pp=100 * standard_error,
        matched_observations=int(matched.sum()),
        matched_share=float(matched.mean()),
    )


def make_ranking_curve(
    scores: pd.DataFrame,
    observed_treatment: pd.Series,
    observed_outcome: pd.Series,
    propensities: Mapping[str, float],
    depths: Sequence[float],
) -> pd.DataFrame:
    """Evaluate budgeted policies ordered by predicted best-email uplift."""
    best_email_action = scores.loc[:, EMAIL_ACTIONS].idxmax(axis=1)
    predicted_email_uplift = (
        scores.loc[:, EMAIL_ACTIONS].max(axis=1) - scores[CONTROL_ACTION]
    )
    ranked_index = predicted_email_uplift.sort_values(ascending=False).index
    no_email = constant_policy(CONTROL_ACTION, scores.index)
    no_email_value = policy_contribution(
        no_email, observed_treatment, observed_outcome, propensities
    ).mean()
    rows: list[dict[str, float | int]] = []
    for depth in depths:
        target_count = int(round(float(depth) * len(scores)))
        recommendation = no_email.copy()
        selected_index = ranked_index[:target_count]
        recommendation.loc[selected_index] = best_email_action.loc[selected_index]
        value = policy_contribution(
            recommendation, observed_treatment, observed_outcome, propensities
        ).mean()
        rows.append(
            {
                "targeting_depth": float(depth),
                "customers_targeted": target_count,
                "policy_value": float(value),
                "incremental_lift_vs_no_email": float(value - no_email_value),
                "incremental_lift_vs_no_email_pp": 100
                * float(value - no_email_value),
            }
        )
    curve = pd.DataFrame(rows)
    curve["policy_auuc"] = np.trapezoid(
        curve["incremental_lift_vs_no_email"], curve["targeting_depth"]
    )
    return curve


def policy_summary_row(
    policy_name: str,
    recommendation: pd.Series,
    statistics: PolicyStatistics,
    *,
    policy_auuc: float | None = None,
) -> dict[str, Any]:
    """Convert a policy evaluation into the canonical comparison schema."""
    return {
        "policy": policy_name,
        "policy_value": statistics.policy_value,
        "lift_vs_no_email_pp": statistics.lift_vs_no_email_pp,
        "lift_vs_global_pp": statistics.lift_vs_global_pp,
        # Retained for compatibility with the current marketer app artifact.
        "lift_vs_mens_global_pp": statistics.lift_vs_global_pp,
        "global_lift_ci_low_pp": statistics.global_lift_ci_low_pp,
        "global_lift_ci_high_pp": statistics.global_lift_ci_high_pp,
        "standard_error_vs_global_pp": statistics.standard_error_vs_global_pp,
        "policy_auuc_pp": None if policy_auuc is None else 100 * policy_auuc,
        "matched_observations": statistics.matched_observations,
        "matched_share": statistics.matched_share,
        "recommendation_mix": json.dumps(
            recommendation.value_counts(normalize=True).round(6).to_dict(),
            sort_keys=True,
        ),
    }


def build_policy_comparison(
    scores: pd.DataFrame,
    split: DataSplit,
    propensities: Mapping[str, float],
    global_action: str,
    *,
    confidence_level: float,
    ranking_depths: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, PolicyStatistics]:
    """Compare all constant policies with the learned X-learner policy."""
    no_email = constant_policy(CONTROL_ACTION, split.X_validation.index)
    global_policy = constant_policy(global_action, split.X_validation.index)
    rows: list[dict[str, Any]] = []

    for action in ACTIONS:
        recommendation = constant_policy(action, split.X_validation.index)
        statistics = evaluate_policy(
            recommendation,
            split.treatment_validation,
            split.outcome_validation,
            propensities,
            no_email_recommendation=no_email,
            global_recommendation=global_policy,
            confidence_level=confidence_level,
        )
        label = {
            CONTROL_ACTION: "No email for everyone",
            "Mens E-Mail": "Mens email for everyone",
            "Womens E-Mail": "Womens email for everyone",
        }[action]
        rows.append(policy_summary_row(label, recommendation, statistics))

    model_recommendation = scores.idxmax(axis=1).rename("recommended_treatment")
    model_statistics = evaluate_policy(
        model_recommendation,
        split.treatment_validation,
        split.outcome_validation,
        propensities,
        no_email_recommendation=no_email,
        global_recommendation=global_policy,
        confidence_level=confidence_level,
    )
    ranking_curve = make_ranking_curve(
        scores,
        split.treatment_validation,
        split.outcome_validation,
        propensities,
        ranking_depths,
    )
    policy_auuc = float(ranking_curve["policy_auuc"].iloc[0])
    rows.append(
        policy_summary_row(
            MODEL_NAME,
            model_recommendation,
            model_statistics,
            policy_auuc=policy_auuc,
        )
    )
    comparison = (
        pd.DataFrame(rows)
        .sort_values("policy_value", ascending=False)
        .reset_index(drop=True)
    )
    return comparison, ranking_curve, model_recommendation, model_statistics


def choose_deployment_policy(
    comparison: pd.DataFrame,
    model_statistics: PolicyStatistics,
    global_action: str,
    *,
    minimum_personalization_lift_pp: float,
) -> DeploymentDecision:
    """Apply a confidence-bound gate before allowing personalization."""
    global_label = {
        CONTROL_ACTION: "No email for everyone",
        "Mens E-Mail": "Mens email for everyone",
        "Womens E-Mail": "Womens email for everyone",
    }[global_action]
    global_row = comparison.loc[comparison["policy"].eq(global_label)].iloc[0]
    no_email_row = comparison.loc[
        comparison["policy"].eq("No email for everyone")
    ].iloc[0]

    promoted = (
        model_statistics.lift_vs_global_pp > minimum_personalization_lift_pp
        and model_statistics.global_lift_ci_low_pp
        > minimum_personalization_lift_pp
    )
    if promoted:
        reason = (
            "Personalization promoted because its held-out point estimate and "
            "lower confidence bound both exceed the required improvement over "
            "the training-selected global policy."
        )
        return DeploymentDecision(
            deployed_policy=MODEL_NAME,
            deployed_action=None,
            personalization_promoted=True,
            reason=reason,
            expected_conversion_rate=model_statistics.policy_value,
            expected_lift_vs_no_email_pp=model_statistics.lift_vs_no_email_pp,
        )

    reason = (
        "Personalization not promoted: its paired held-out confidence interval "
        "does not establish the configured minimum improvement over the "
        "training-selected global policy."
    )
    return DeploymentDecision(
        deployed_policy=global_label,
        deployed_action=global_action,
        personalization_promoted=False,
        reason=reason,
        expected_conversion_rate=float(global_row["policy_value"]),
        expected_lift_vs_no_email_pp=100
        * float(global_row["policy_value"] - no_email_row["policy_value"]),
    )


def make_validation_scores(
    scores: pd.DataFrame,
    exploratory_recommendation: pd.Series,
    deployment: DeploymentDecision,
    split: DataSplit,
) -> pd.DataFrame:
    """Create an auditable validation scoring file for downstream analysis."""
    output = scores.rename(
        columns={
            CONTROL_ACTION: "score_no_email",
            "Mens E-Mail": "score_mens_email",
            "Womens E-Mail": "score_womens_email",
        }
    ).copy()
    output["predicted_email_uplift"] = (
        scores.loc[:, EMAIL_ACTIONS].max(axis=1) - scores[CONTROL_ACTION]
    )
    output["exploratory_model_recommendation"] = exploratory_recommendation
    if deployment.personalization_promoted:
        output["production_recommendation"] = exploratory_recommendation
    else:
        output["production_recommendation"] = deployment.deployed_action
    output["observed_treatment"] = split.treatment_validation
    output["observed_outcome"] = split.outcome_validation
    output.index.name = "customer_index"
    return output


def make_production_audience(
    raw_data: pd.DataFrame,
    deployment: DeploymentDecision,
    full_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create a campaign handoff containing pre-treatment data only."""
    audience = raw_data.loc[:, RAW_FEATURE_COLUMNS].copy()
    audience.insert(0, "customer_index", audience.index)
    if deployment.personalization_promoted:
        if full_scores is None:
            raise PipelineContractError(
                "Full-audience scores are required for a personalized deployment."
            )
        audience["recommended_action"] = full_scores.idxmax(axis=1).to_numpy()
    else:
        audience["recommended_action"] = deployment.deployed_action
    audience["policy_name"] = deployment.deployed_policy
    audience["policy_status"] = (
        "Validated personalized policy"
        if deployment.personalization_promoted
        else "Validated global policy"
    )
    # Treatment assignment and observed conversion are intentionally excluded.
    return audience


def split_profile(split: DataSplit) -> dict[str, Any]:
    """Summarize arm/outcome balance for run metadata."""
    result: dict[str, Any] = {}
    for name, treatment, outcome in (
        ("train", split.treatment_train, split.outcome_train),
        ("validation", split.treatment_validation, split.outcome_validation),
    ):
        table = (
            pd.DataFrame({"treatment": treatment, "outcome": outcome})
            .groupby("treatment", observed=True)["outcome"]
            .agg(customers="size", conversions="sum", conversion_rate="mean")
        )
        result[name] = {
            str(index): {
                "customers": int(row.customers),
                "conversions": int(row.conversions),
                "conversion_rate": float(row.conversion_rate),
            }
            for index, row in table.iterrows()
        }
    return result


def save_artifacts(
    *,
    config: PipelineConfig,
    run_id: str,
    raw_data: pd.DataFrame,
    features: pd.DataFrame,
    dataset_profile: DatasetProfile,
    split: DataSplit,
    evaluation_model: Mapping[str, Any],
    validation_scores: pd.DataFrame,
    comparison: pd.DataFrame,
    ranking_curve: pd.DataFrame,
    deployment: DeploymentDecision,
    global_action: str,
    propensities: Mapping[str, float],
    elapsed_seconds: float,
) -> dict[str, Path]:
    """Persist all reusable outputs and a complete lineage manifest."""
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": output_dir / "x_learner_model.joblib",
        "validation_scores": output_dir / "validation_policy_scores.csv",
        "policy_comparison": output_dir / "policy_comparison.csv",
        "ranking_curve": output_dir / "uplift_ranking_curve.csv",
        "production_audience": output_dir / "production_audience.csv",
        "metadata": output_dir / "run_metadata.json",
    }

    full_scores: pd.DataFrame | None = None
    deployment_model: Mapping[str, Any] | None = None
    if deployment.personalization_promoted:
        LOGGER.info("Refitting promoted X-learner on the complete experiment")
        full_treatment = raw_data[TREATMENT_COLUMN].astype(str)
        full_outcome = raw_data[OUTCOME_COLUMN].astype("int64")
        deployment_model = fit_x_learner(
            features,
            full_treatment,
            full_outcome,
            random_state=config.random_state,
        )
        full_scores = predict_x_learner(deployment_model, features)

    model_bundle = {
        "schema_version": SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "evaluation_model": evaluation_model,
        "deployment_model": deployment_model,
        "deployment_decision": asdict(deployment),
        "actions": ACTIONS,
        "control_action": CONTROL_ACTION,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "numeric_model_features": NUMERIC_MODEL_FEATURES,
        "categorical_model_features": CATEGORICAL_MODEL_FEATURES,
        "training_indices": split.X_train.index.to_numpy(),
        "validation_indices": split.X_validation.index.to_numpy(),
    }
    production_audience = make_production_audience(
        raw_data, deployment, full_scores=full_scores
    )

    atomic_joblib_dump(model_bundle, paths["model"])
    atomic_write_csv(validation_scores, paths["validation_scores"], index=True)
    atomic_write_csv(comparison, paths["policy_comparison"])
    atomic_write_csv(ranking_curve, paths["ranking_curve"])
    atomic_write_csv(production_audience, paths["production_audience"])

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "input": {
            "path": str(config.input_path.resolve()),
            "sha256": sha256_file(config.input_path),
        },
        "configuration": {
            **asdict(config),
            "input_path": str(config.input_path),
            "output_dir": str(config.output_dir),
        },
        "dataset_profile": asdict(dataset_profile),
        "split_profile": split_profile(split),
        "training_propensities": dict(propensities),
        "training_selected_global_action": global_action,
        "deployment_decision": asdict(deployment),
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
        },
        "artifacts": {name: str(path.resolve()) for name, path in paths.items()},
        "guardrails": {
            "outcome_used_as_feature": False,
            "treatment_used_as_customer_feature": False,
            "validation_used_for_fitting": False,
            "personalization_requires_positive_lower_confidence_bound": True,
        },
    }
    atomic_write_json(metadata, paths["metadata"])
    LOGGER.info("Saved %d artifacts to %s", len(paths), output_dir)
    return paths


def run_pipeline(config: PipelineConfig, *, validate_only: bool = False) -> PipelineResult | None:
    """Run the complete pipeline and return its deployment decision.

    Parameters
    ----------
    config:
        Validated paths, split settings, random state, and promotion threshold.
    validate_only:
        If true, stop after the raw-data and feature contracts pass.
    """
    started = time.perf_counter()
    config.validate()
    raw_data = load_raw_data(config.input_path)
    dataset_profile = validate_raw_data(raw_data, minimum_rows=config.minimum_rows)
    features = prepare_customer_features(raw_data)

    if validate_only:
        LOGGER.info("Validation-only run complete; no model or artifact was written")
        return None

    treatment = raw_data[TREATMENT_COLUMN].astype(str)
    outcome = raw_data[OUTCOME_COLUMN].astype("int64")
    split = make_treatment_aware_split(
        features,
        treatment,
        outcome,
        validation_share=config.validation_share,
        random_state=config.random_state,
    )
    global_action = select_global_action(
        split.treatment_train, split.outcome_train
    )
    propensities = treatment_propensities(split.treatment_train)

    LOGGER.info("Fitting %s", MODEL_NAME)
    model = fit_x_learner(
        split.X_train,
        split.treatment_train,
        split.outcome_train,
        random_state=config.random_state,
    )
    validation_effect_scores = predict_x_learner(model, split.X_validation)
    comparison, ranking_curve, model_recommendation, model_statistics = (
        build_policy_comparison(
            validation_effect_scores,
            split,
            propensities,
            global_action,
            confidence_level=config.confidence_level,
            ranking_depths=config.ranking_depths,
        )
    )
    deployment = choose_deployment_policy(
        comparison,
        model_statistics,
        global_action,
        minimum_personalization_lift_pp=config.minimum_personalization_lift_pp,
    )
    validation_scores = make_validation_scores(
        validation_effect_scores,
        model_recommendation,
        deployment,
        split,
    )
    elapsed = time.perf_counter() - started
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    paths = save_artifacts(
        config=config,
        run_id=run_id,
        raw_data=raw_data,
        features=features,
        dataset_profile=dataset_profile,
        split=split,
        evaluation_model=model,
        validation_scores=validation_scores,
        comparison=comparison,
        ranking_curve=ranking_curve,
        deployment=deployment,
        global_action=global_action,
        propensities=propensities,
        elapsed_seconds=elapsed,
    )
    total_elapsed = time.perf_counter() - started
    LOGGER.info(
        "Deployment decision: %s | personalized=%s | expected conversion=%.3f%%",
        deployment.deployed_policy,
        deployment.personalization_promoted,
        100 * deployment.expected_conversion_rate,
    )
    LOGGER.info("Pipeline completed in %.2f seconds", total_elapsed)
    return PipelineResult(
        run_id=run_id,
        output_dir=config.output_dir,
        deployment_decision=deployment,
        artifact_paths=paths,
        elapsed_seconds=total_elapsed,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line interface."""
    root = project_root()
    parser = argparse.ArgumentParser(
        description=(
            "Validate the Hillstrom experiment, fit the selected X-learner, "
            "evaluate policies honestly, and export deployment artifacts."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "data/raw/hillstrom_conversion.csv",
        help="Path to the raw Hillstrom CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "artifacts/pipeline_latest",
        help="Directory for model, evaluation, audience, and metadata outputs.",
    )
    parser.add_argument(
        "--validation-share",
        type=float,
        default=0.25,
        help="Fraction reserved for final held-out policy evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used by splitting and all learners.",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for paired policy-lift intervals.",
    )
    parser.add_argument(
        "--minimum-personalization-lift-pp",
        type=float,
        default=0.0,
        help=(
            "Minimum percentage-point lower confidence bound required to "
            "promote personalization over the best global policy."
        ),
    )
    parser.add_argument(
        "--minimum-rows",
        type=int,
        default=1_000,
        help="Minimum accepted source row count.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate data and feature contracts without fitting or writing.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Console logging verbosity.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Return a process status code instead of calling exit."""
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    configure_logging(arguments.log_level)
    config = PipelineConfig(
        input_path=arguments.input,
        output_dir=arguments.output_dir,
        validation_share=arguments.validation_share,
        random_state=arguments.random_state,
        confidence_level=arguments.confidence_level,
        minimum_personalization_lift_pp=(
            arguments.minimum_personalization_lift_pp
        ),
        minimum_rows=arguments.minimum_rows,
    )
    try:
        result = run_pipeline(config, validate_only=arguments.validate_only)
    except (FileNotFoundError, PipelineContractError, OSError, ValueError) as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        return 1
    except Exception:
        LOGGER.exception("Pipeline failed with an unexpected error")
        return 2

    if result is not None:
        summary = {
            "run_id": result.run_id,
            "output_dir": str(result.output_dir.resolve()),
            "deployed_policy": result.deployment_decision.deployed_policy,
            "personalization_promoted": (
                result.deployment_decision.personalization_promoted
            ),
            "expected_conversion_rate": (
                result.deployment_decision.expected_conversion_rate
            ),
            "expected_lift_vs_no_email_pp": (
                result.deployment_decision.expected_lift_vs_no_email_pp
            ),
            "elapsed_seconds": result.elapsed_seconds,
        }
        print(json.dumps(summary, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
