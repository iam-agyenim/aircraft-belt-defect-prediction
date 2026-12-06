# Predicting aircraft belt defects from maintenance records

Aircraft engines use drive belts that are checked at regular maintenance screenings. Defects are rare (about 2.7% of
screenings) but expensive, so the useful question is: **which screenings are likely to find a defect, and why?**

This project predicts whether a belt screening on a fleet of 100 Boeing 787s will find a defect, using 10,000
historical maintenance records (tension, temperature, vibration, tool calibration, operating load, station,
supplier). It was built for **AI for Smart Maintenance** (Case 3: belt defects), a challenge convened by the UAE
Ministry of Industry and Advanced Technology, where our team represented NYU Abu Dhabi.

What we built:

1. **An ML pipeline** (LightGBM + CatBoost + logistic regression blend) validated two ways: shuffled
   cross-validation and a strict "train on the past, predict the future" holdout.
2. **A Streamlit fleet dashboard** that turns predictions into a ranked list of aircraft to inspect.
3. **An agentic maintenance workflow** in which AI agents turn model output into a human-approved action plan,
   with prompt-injection screening, number grounding, cost limits and an approval gate.

**Headline result:** F1 **0.751** (precision 0.745, recall 0.758) in cross-validation, and F1 **0.702** on the
most recent 20% of records. Inspecting the top 5% of screenings by model risk catches about **89%** of defects.

**Live app:** <https://gal-belt-dashboard.streamlit.app> (hosted on Streamlit Community Cloud. If it has been idle
it shows a "wake up" button and takes about a minute to start.)

| Dashboard | Agentic workflow |
|---|---|
| ![Fleet dashboard: KPI cards, fleet alert, aircraft needing attention and monthly defect rate](docs/images/dashboard.jpg) | ![Workflow page: animated pipeline of security agent, ML model and AI agents with run log](docs/images/workflow.jpg) |

---

## Contents

- [Results](#results)
- [Key findings from the data](#key-findings-from-the-data)
- [How the model works](#how-the-model-works)
- [Agentic maintenance workflow](#agentic-maintenance-workflow)
- [Project layout](#project-layout)
- [Setup and running](#setup-and-running)
- [What I learned, and limitations](#what-i-learned-and-limitations)
- [Team](#team)

---

## Results

### Validation

| Validation scheme | F1 | Precision | Recall |
|---|---|---|---|
| Shuffled: all 10,000 rows, 5-fold × 3 repeats (final model, chosen threshold) | **0.751** | 0.745 | 0.758 |
| Time-based: train on the oldest 8,000 rows, predict the newest 2,000 | **0.702** | 0.687 | 0.719 |

F1 is the main metric because defects are only 2.7% of rows: a model that always says "no defect" would be 97%
accurate and useless.

### Model comparison

Every model family was scored on both schemes. Single tree ensembles look good on shuffled data but drop sharply
on the time holdout (CatBoost falls from 0.729 to 0.537). The three-model blend was the best on both.

![Shuffled CV F1 vs time-holdout F1 for each model family](docs/images/model_comparison.png)

| Model | CV F1 | Time-holdout F1 |
|---|---|---|
| Logistic regression | 0.667 | 0.652 |
| Random forest | 0.612 | 0.514 |
| Extra trees | 0.651 | 0.414 |
| HistGradientBoosting | 0.723 | 0.640 |
| XGBoost | 0.712 | 0.609 |
| CatBoost | 0.729 | 0.537 |
| LightGBM (tuned) | 0.728 | 0.692 |
| **Blend: LightGBM + CatBoost + LogReg** | **0.761** | **0.702** |

*The comparison scores (from `scripts/compare_model_families.py` and `scripts/tune_lightgbm_and_ensembles.py`) use
2 CV repeats and each model's best threshold. The final model's 0.751 uses 3 repeats and the slightly lower,
recall-leaning threshold described below.*

### Threshold choice

The decision threshold is the **lowest threshold whose out-of-fold F1 is within 0.01 of the best**. This leans
toward recall, because missing a bad belt costs more than an extra inspection and the defect rate is rising.

![F1, precision and recall across thresholds with the chosen threshold marked](docs/images/threshold_tradeoff.png)

### Ranking value

On data the model never saw during training:

| Inspect the top… | Screenings | Defects caught |
|---|---|---|
| 2% by model risk | 200 | 61% |
| 3% | 300 | 78% |
| **5%** | **500** | **89%** |
| 10% | 1,000 | 97% |

### Predictions on the test period

The test period runs from late May to August 2025 (2,000 screenings, no labels). The model flags **106 of 2,000
(5.3%)**, about double the 2.7% training rate. That is expected: the test period covers the hot-season peak and a
build-up of overdue tool calibrations, both strong defect drivers (see `scripts/check_test_distribution_shift.py`).

![Monthly defect rate in training data and share flagged in the test period](docs/images/defect_trend.png)

> **Reproducibility note:** the validation metrics reproduce exactly. The number of flagged test rows can differ
> by a few between machines (for example 109 rows at threshold 0.5079 instead of 106 at 0.5087), because LightGBM
> and CatBoost multithreading is not bit-for-bit deterministic across CPUs and library builds.

---

## Key findings from the data

- **Overdue tool calibration is the main driver.** 39% of defects happened when the tension tool was overdue.
  Defect rate with an overdue tool: 18.9%. With a freshly calibrated tool: 1.6%.
- **Wrong tension is how the damage happens.** Belts more than 6% off target tension are 11% of screenings but
  68% of defects.
- **Heat doubles the risk.** 4.2% defect rate when ambient is above 35 °C, against 1.9% otherwise.
- **The apparent supplier effect is really a tool effect.** Supplier B looks worse overall (3.5% vs 1.8%), but with
  a calibrated tool both suppliers are the same (1.8% vs 1.7%).

These are associations in the data, not proven causes. See [BUSINESS_CASE.md](BUSINESS_CASE.md) for the full
analysis and the cost case built on it.

---

## How the model works

- **Final model:** equal-weight average of LightGBM, CatBoost and logistic regression probabilities, averaged over
  3 seeds.
- **Features:** all numeric inputs, plus tension error (N, %, absolute), calibration load (days × uses since
  calibration), hours per cycle, belt temperature above ambient, high-load share, missing-value flags, and
  station / tool / supplier / batch as categories.
- **Excluded:** `Technician_ID` and month, because both lowered validation F1 (likely overfitting to who and when
  rather than why).
- **Cleaning:** messy category spellings are normalized (`"tool 5"`, `"TOOL-05"` → `Tool-05`), and bad numeric
  entries become missing values with explicit flags.

---

## Agentic maintenance workflow

The app has two pages: a **Dashboard** of the findings, and a **Workflow** page where the ML model and AI agents
pass data and results to each other. It is shown as an animated diagram with a timestamped log.

```
Incoming data → Security agent → ML model → Orchestrator → Quality & Safety → Logistics → Commercial
             → Security check → Human approval → Outputs (work orders, PDF report, email)
```

**Safety design:**

| Risk | Defence |
|---|---|
| Prompt injection in the data | Security agent quarantines rows with instruction-like text before any model or agent sees them |
| Injection between agents | Hand-offs are wrapped as data, not instructions. Every tool output passes an allowlist |
| Made-up numbers | Every number an agent writes is checked against the model output, data and calculators |
| Too much power | Agents only have read-only tools. Work orders are created by code, and only after human approval |
| Runaway cost | Max 6 tool rounds per agent, capped output, 5 runs per session, daily token cap |
| Key leaks | API key only in a git-ignored `.env` or Streamlit Secrets, never in code, prompts or logs |

**Measured cost:** about $0.015–0.02 per full workflow run. With no API key set, the app replays a recorded real run
(`outputs/workflow_runs/sample_run.json`).

| File | Role |
|---|---|
| `belt_defect/agents/workflow.py` | The pipeline: intake, security rules, model scoring, routing, 3 agents, output check, approval, work orders, event log |
| `belt_defect/agents/tools.py` | Read-only tools and calculators (batch risk, aircraft, tools, locations, parts and staff, flights, costs) |
| `belt_defect/agents/agent.py` | Capped tool-calling loop (OpenAI Responses API), number-grounding check, event callbacks |
| `belt_defect/agents/guard.py` | Prompt-injection screening, output allowlist, grounding |
| `belt_defect/agents/cost.py`, `settings.py` | Token and cost meter, prices, models, spend limits |
| `dashboard/workflow_view.py` | Animated workflow visual (HTML/SVG/JS) replaying the real timestamped events |
| `dashboard/report_share.py` | PDF report, work-order CSV and email link |

---

## Project layout

```
Alpha/
├── belt_defect/                     # reusable package
│   ├── config.py                    # paths, column groups, seeds, validation settings
│   ├── preprocessing.py             # load data, fix category spellings, coerce types
│   ├── feature_engineering.py       # engineered features, feature selection, category alignment
│   ├── models.py                    # model builders + final 3-model blend
│   ├── evaluation.py                # CV, temporal holdout, F1 threshold selection
│   ├── fleet_analysis.py            # dashboard numbers: trends, abnormal readings, tools, aircraft status
│   └── agents/                      # agentic workflow (see table above)
│       ├── workflow.py  agent.py  tools.py  guard.py  cost.py  settings.py
├── dashboard/
│   ├── app.py                       # Streamlit app (Dashboard + Workflow pages)
│   ├── workflow_view.py             # animated workflow diagram
│   └── report_share.py              # PDF / CSV / email outputs
├── scripts/
│   ├── train_and_predict.py              # final model → predictions + metrics
│   ├── compare_model_families.py         # LogReg / RF / ExtraTrees / HistGB / LightGBM / XGBoost / CatBoost
│   ├── tune_lightgbm_and_ensembles.py    # LightGBM variants + ensembles (chose the final blend)
│   ├── check_test_distribution_shift.py  # test inputs vs recent training data
│   └── make_readme_charts.py             # builds the charts in docs/images/
├── tests/                           # offline tests for agents, guard, cost meter and reports (no API calls)
├── data/raw/                        # training data, test inputs, submission template
├── docs/images/                     # README charts
├── outputs/
│   ├── predictions/                 # case_3_predictions.csv, test_probabilities.csv
│   ├── metrics/                     # oof_metrics.json, oof_probabilities.npy
│   ├── experiments/                 # model comparison and tuning results
│   └── workflow_runs/sample_run.json
├── BUSINESS_CASE.md                 # findings, fixes and cost case
└── requirements.txt
```

---

## Setup and running

Requires **Python 3.12**.

**macOS**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install libomp            # needed by LightGBM / XGBoost
```

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
# LightGBM needs OpenMP. On Debian/Ubuntu: sudo apt-get install libgomp1
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python` in the commands below.

**Train and predict**

```bash
.venv/bin/python scripts/train_and_predict.py               # data/raw → outputs/predictions + outputs/metrics
.venv/bin/python scripts/check_test_distribution_shift.py   # optional sanity check
.venv/bin/python scripts/make_readme_charts.py              # optional: rebuild README charts
```

Custom paths: `scripts/train_and_predict.py <train.xlsx> <test_inputs.csv> <template.csv> <predictions.csv>`

**Dashboard**

```bash
.venv/bin/streamlit run dashboard/app.py    # opens http://localhost:8501
```

**AI agents (optional):** put `OPENAI_API_KEY=...` in a `.env` file in the project root (it is git-ignored), or in
Streamlit Cloud under **Settings → Secrets**. Without a key the Workflow page replays the recorded sample run.

**Tests**

```bash
.venv/bin/python -m pytest tests
```

---

## What I learned, and limitations

**Shuffled validation overstates real-world performance.** The model scores 0.75 F1 when rows are shuffled, but
0.70 when it has to predict the newest records from older ones. Defect patterns drift over time (new tools go
overdue, seasons change), so the time-based score is the honest estimate of how it would perform in deployment.
It also changed model choice: CatBoost alone looked as good as LightGBM on shuffled data, but collapsed on the
time holdout.

**Limitations:**

- **The data is synthetic** (provided for the challenge). A real deployment would need the operator's own records
  and re-validation.
- **Findings are associations, not proven causes.** The tool-calibration pattern repeats with three different
  tools, which is strong evidence, but each finding should be confirmed with a physical tool check.
- **Logistics and cost figures are planning assumptions, not data.** Belt stock, calibration lab slots, staffing,
  flight schedules and unit costs (for example $5,000 per defect and $100,000 per AOG event) are not in the
  dataset. They live in `OPS_ASSUMPTIONS` in `belt_defect/agents/tools.py`, are labelled as assumptions in the app,
  and all dollar values in `BUSINESS_CASE.md` are illustrative.
- **Decision support, not a certified maintenance system.** The output is meant to sit alongside an approved
  maintenance programme, with a person approving every action.
- **Prompt-injection screening is pattern-based** and can be fooled by clever wording. It is one layer of
  several: the real protections are that agents cannot act on their own and their numbers are verified.

---

## Team

Built by a team of NYU Abu Dhabi students for AI for Smart Maintenance.

| Member | Contribution |
|---|---|
| Richmond Agyenim-Boateng ([@iam-agyenim](https://github.com/iam-agyenim)) | Model pipeline and validation, agentic workflow, final Streamlit app |
| [@GharbinBern](https://github.com/GharbinBern) | First version of the fleet dashboard (charts, statistics and model views) and its data-driven layout |

---

## License

Code is released under the [MIT License](LICENSE). The challenge dataset in `data/raw/` is not covered by this
license and remains subject to the event's terms.
