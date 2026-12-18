# AI Optimizer — Setup & Run Guide

A pipeline that pulls foundry heat data from an ERPNext/Frappe site over the
REST API and recommends furnace "charge mix" percentages (cost LP), plus
auxiliary ML models predicting energy/duration/yield. Not a packaged Frappe
app — a configurable script bundle you run directly with Python.

## 1. Setup

```bash
cp .env.example .env
# edit .env: fill in FRAPPE_URL, FRAPPE_API_KEY, FRAPPE_API_SECRET,
# FRAPPE_COMPANY from your ERPNext instance (User > API Access to generate
# a key/secret pair).

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

There are no built-in defaults for site-specific values — every script fails
loud with a clear "SETUP ERROR" message if `.env` is missing or incomplete,
rather than silently falling back to a value that happened to be true for a
different foundry's bench.

## 2. Run order (fresh site)

```bash
python data_extractor.py                           # pulls heats -> output/steel_foundry_dataset_<ts>.parquet
python fix_grade_specs.py                          # optional: backfill grade/element-spec columns
python phase_b_trainer.py                          # trains per-grade/global ML models -> models/
python phase_c_optimizer.py --grade <GRADE> --mass <KG>   # charge-mix cost recommendation
python phase_d_recommendation.py create --grade <GRADE> --mass <KG>   # writes to ERPNext
python phase_e_melt_correction.py --melting <MELTING_NAME>            # optional, per-heat correction
```

Run `python phase_c_optimizer.py --grade bogus --mass 1` once with no real
grade to see the list of grades discovered live from `Grade Master`, or set
`TRAIN_GRADES` in `.env` to pin a specific list.

## 3. Minimum data requirements — what happens on a fresh/small site

`phase_c_optimizer.py`'s charge-mix bounds use a 3-tier estimator per
material (see its module docstring for the full rationale):

- **`percentile`** — 5th/95th percentile of real historical usage. Used only
  when a material has `>= MIN_HEATS_FOR_PERCENTILE` (default 30) nonzero
  historical heats for that grade.
- **`shrinkage` / `ceq` / `category_prior`** — used when history is sparse
  or absent. James-Stein/empirical-Bayes shrinkage toward a prior (known
  chemistry-informed target, category-pooled average, or equal-share, in
  that priority order) instead of an arbitrary flat default.

`phase_b_trainer.py` needs `>= MIN_ROWS_PER_SUBSET_TARGET` (default 30) rows
to train anything for a (subset, target) combination, and
`>= MIN_ROWS_PER_GRADE_MODEL` (default 100) rows for a grade to get its own
dedicated model (otherwise that grade is only covered by the global model).
On a brand-new site with 0 historical heats, it trains nothing, logs this
loudly, and exits cleanly — `phase_c_optimizer.py` does not depend on
`models/` at all (it's a pure cost LP over the bounds estimator above), so
charge-mix recommendations still work, just without the optional
energy/duration/yield predictions until enough heats have been logged.

All three thresholds are configurable via `.env` (see `.env.example`).

## 4. Optional components (not required for the main pipeline)

- `phase_c_synthetic.py` — SDV-based synthetic charge-mix candidate
  generation/scoring. Needs `sdv` (not installed by default — see the
  commented-out line in `requirements.txt`). Standalone script, not called
  by any other phase file.
- `phase_c_residual_model.py` — diagnostic double/debiased-ML residualization
  analysis. Standalone, run manually.

## 5. Config reference

All config lives in `config.py` / `.env`:

| Variable | Required | Purpose |
|---|---|---|
| `FRAPPE_URL` | yes | Base URL of your ERPNext site |
| `FRAPPE_API_KEY` / `FRAPPE_API_SECRET` | yes | API auth (User > API Access) |
| `FRAPPE_COMPANY` | yes | Company name used as a report filter |
| `FRAPPE_FROM_DATE` / `FRAPPE_TO_DATE` | no | Extraction date window (default: last 3 years) |
| `FURNACE_CAPACITY_KG` | no | Default furnace capacity check (default 1500) |
| `OUTPUT_DIR` / `MODELS_DIR` | no | Output locations (default `./output`, `./models`) |
| `TRAIN_GRADES` | no | Comma-separated grade codes; blank = auto-discover |
| `MIN_HEATS_FOR_PERCENTILE` | no | Percentile-tier sample threshold (default 30) |
| `MIN_ROWS_PER_GRADE_MODEL` | no | Per-grade model training threshold (default 100) |
| `MIN_ROWS_PER_SUBSET_TARGET` | no | Minimum rows to train any model (default 30) |

## 6. Rotating credentials

If you're setting this repo up from a copy that had real credentials
checked into `.env`/`.env.example` before this refactor, rotate the API
key/secret in ERPNext (User > API Access > regenerate) before relying on
this pipeline — a credential that once lived in a checked-in file should be
treated as compromised.
