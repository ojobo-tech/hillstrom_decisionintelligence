## Business question and decision clarity

This project builds a decision intelligence system that helps a business choose the right intervention for the right customer and estimate the incremental effect of that intervention.

This is a decision intelligence project, not just a prediction task. The aim is to recommend the best intervention for each customer and estimate whether that action creates incremental lift.

In this project, the business is trying to make a better targeting decision:

- send a **“men’s email”**
- send a **“women’s email”**
- or send no email at all

The goal is to choose the action that is most likely to improve customer response and business outcome.

## Unit of analysis and treatment

Each row in the dataset represents one customer. The treatment is the marketing intervention assigned to that customer: mens email, womens email, or no email.

This project studies how customer outcomes change under different interventions, which makes it a decision intelligence problem rather than a plain classification problem.

## Outcome window and success definition

The outcome window is the post-intervention period in which customer response is measured.

Success is defined as incremental lift: the intervention should increase the likelihood of a valuable customer response compared with doing nothing. This focuses the project on the effect of an action rather than on response alone.

## How the data was collected and stored

The Hillstrom dataset comes from a randomized email marketing experiment. It includes 64,000 customers who last purchased within twelve months, and each customer was randomly assigned to one of three groups: mens email, womens email, or no email control. Customer outcomes were tracked for two weeks after the campaign.

For this project, the data is treated as a structured tabular dataset with one row per customer, one treatment assignment, and observed post-intervention outcomes.

## Data overview

This dataset contains a small set of customer-level features, a treatment assignment, and a conversion outcome. The available fields are sufficient for a decision-intelligence project because they describe customer history before treatment and the response after treatment.

The key variables are:
- recency: how recently the customer purchased
- history_segment: bucketed purchase history
- history: historical spend
- mens / womens: treatment assignment indicators
- zip_code: geography proxy
- newbie: whether the customer is new
- channel: customer channel
- conversion: the outcome variable
- segment: customer grouping variable

This structure is well suited for uplift-style reasoning because it contains both the intervention and the observed result.

## How the data supports decision intelligence

The dataset contains customer-level treatment assignments and post-intervention outcomes, which makes it suitable for studying incremental response.

Because the treatment is known and the outcome is observed after the intervention, the project can ask a decision intelligence question: which customers benefit from which action, and how should the business prioritize them?

## What would make the model useful or misleading

The model is useful when it helps a business choose the right intervention for the right customer and improves incremental lift.

It becomes misleading if it is used as a plain response predictor, if it ignores the control group, or if it is presented as proof of causation when it only shows association. The value of the project depends on whether it improves decisions, not just predictions.

## Workflow

1. Load the dataset and inspect the treatment/control structure
2. Define the business decision and success criteria
3. Separate pre-intervention features from outcome variables
4. Explore response patterns across treatment groups
5. Build and compare decision-oriented modeling approaches
6. Evaluate whether the model improves ranking and incremental lift
7. Add explainability and limitations
8. Deliver the result in a business-friendly dashboard or report

## Deliverables

The project delivers:

- a clear business framing of the intervention problem
- exploratory analysis of the Hillstrom treatment groups
- a documented feature boundary and target logic
- uplift-style or decision-oriented model experiments
- honest evaluation of weak and strong approaches
- explainability and business interpretation
- a final decision-support summary for marketers

## Run the marketer decision workspace

Install the project dependencies and launch Streamlit from the repository root:

```bash
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

For notebook development, install the optional analysis dependencies instead:

```bash
pip install -r requirements-dev.txt
```

The workspace lets a marketer filter an eligible audience, review the
recommended global policy, compare intervention options, inspect business-level
reasoning, and export a campaign-ready list. It uses the saved Notebook 3
artifacts and does not retrain models or re-evaluate the final holdout.

The operating recommendation is the men's-email global policy. Personalized
uplift scores are shown only as exploratory evidence because they did not
reliably outperform that global policy.

## Run the production pipeline

The end-to-end pipeline validates the raw experiment, creates leakage-safe
features, fits the selected gradient-boosted X-learner, evaluates intervention
policies on a treatment-aware holdout, applies the confidence-bound deployment
guardrail, and exports reusable artifacts:

```bash
python src/end_to_end_pipeline.py
```

Validate the input contract without fitting a model or writing artifacts:

```bash
python src/end_to_end_pipeline.py --validate-only
```

Write a run to a separate destination:

```bash
python src/end_to_end_pipeline.py --output-dir artifacts/hillstrom_run
```

Each full run writes a serialized evaluation model, validation scores, policy
comparison, uplift-ranking curve, production audience, and JSON lineage
manifest. Personalization is promoted only when its lower held-out confidence
bound clears the configured improvement threshold over the best global policy.

## Deploy on Streamlit Community Cloud

Create a Community Cloud app from this GitHub repository with:

- branch: `main`
- entrypoint: `app/streamlit_app.py`
- Python: `3.12`

The root `requirements.txt` contains only the pinned application runtime. No
secrets are required. Community Cloud will rebuild the app automatically after
new commits are pushed to `main`.

## Repository structure

```text
project-root/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_problem_statement_and_data_understanding.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling_and_validation.ipynb
│   └── 04_explainability_and_decision_logic.ipynb
├── reports/
│   ├── figures/
│   └── writeups/
├── src/
│   └── end_to_end_pipeline.py
├── README.md
└── requirements.txt
