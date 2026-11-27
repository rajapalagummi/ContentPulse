# ContentPulse — Content Diversity, Retention and Cross-Platform Podcast Signals

> A two-part analysis. Part 1 asks whether listening to a wider mix of genres brings users back, and shows how three standard causal estimators report an effect that is not there. Part 2 compares 150 real technology podcasts across Apple Podcasts, YouTube and Spotify using each platform's public API.

---

## Problem

Streaming teams want to know whether pushing more varied content keeps users coming back. The usual evidence is a session-level comparison: users who heard more genres returned more often, so diversity "works". Product decisions get made on lifts of a few percentage points.

The same teams also compare podcast performance across Apple, YouTube and Spotify, often from dashboards that mix real numbers with placeholders and fill gaps with zeros, so platforms look different for reasons that have nothing to do with the content.

## Approach

**Why the common approach falls short.** Session-level tests treat every listening session as an independent observation. In reality a few hundred users generate thousands of sessions, and a user's sessions share the same habits. Difference-in-Differences, propensity score matching and a Beta-Binomial A/B test all inherit this when run on sessions, so their p-values are too small. Cross-platform comparisons have a parallel problem: each API exposes different fields, and treating a missing field as zero manufactures differences.

**What this project set out to find.** Instead of asking "what is the lift?", Part 1 asks "would these methods find a lift even when none exists?". The data generator gives every user a diversity tendency and a visit rate drawn independently, so the true effect of diversity on return is exactly zero. Running each estimator on 40 independent simulated datasets measures how often it raises a false alarm, and a user-clustered regression tests whether accounting for repeated sessions fixes it. Part 2 uses only fields each API actually returns, keeps missing signals as null, and fails loudly if an API key is missing rather than substituting generated data.

## Solution

- **Session pipeline** — synthetic listening events for 200 users over 90 days across 18 genres, sessionised with a 30-minute gap rule, Shannon genre entropy per session, and a return flag for any session 1–3 days later (`returned_3day`).
- **Estimators** — DiD with a parallel trends check, propensity score matching on session covariates, Bayesian Beta-Binomial A/B in PyMC, and OLS with standard errors clustered by user (statsmodels).
- **Null simulation** — `python main.py --mode nullsim` reruns all four estimators on 40 seeds and writes false positive rates to `data/outputs/null_simulation.json`.
- **Collectors** — iTunes Search API (no key), YouTube Data API v3 (channel statistics and topic categories), Spotify Web API search with client credentials (paged 10 at a time, the development-mode limit). Responses are cached in `data/cache/api`.
- **Comparison** — KS tests and Cohen's d on episode counts, genre diversity as 1 − HHI, and a fingerprint that leaves unavailable signals null.
- **Dashboard** — FastAPI serves a D3.js v7 page with the causal results, return rate bars, entropy histogram, platform summary, KS table and radar chart.

## Outcome

### Part 1 — single run (seed 42, 4,410 sessions)

| Estimator | Estimate | p / probability | Verdict |
|---|---|---|---|
| Parallel trends | — | p = 0.899 | Assumption not rejected |
| DiD | −1.6pp, 95% CI [−4.5, 1.3] | p = 0.285 | Not significant |
| Propensity score matching | +3.8pp | p = 0.011 | Significant |
| Bayesian A/B | +3.0pp, 95% HDI [0.1, 5.9] | P(treatment > control) = 0.978 | "Effect" |
| Return rate | 58.4% high diversity vs 55.4% low | — | — |

Two of three estimators report a diversity effect on data where none exists.

### Part 1 — null simulation (40 seeds, true effect = 0)

| Estimator | False positive rate at α = 0.05 | Mean absolute estimate |
|---|---|---|
| DiD | 30.0% | 2.4pp |
| Propensity score matching | 32.5% | 2.7pp |
| Bayesian A/B | 22.5% | 2.0pp |
| User-clustered regression | 7.5% | 2.0pp |

Session-level estimators flag a false effect 4.5–6.5 times more often than the 5% they promise. Clustering standard errors by user brings the rate back close to nominal.

### Part 2 — 150 real technology podcasts (collected 27 Nov 2026)

| Platform | Shows | Median episodes / videos | Genre diversity (1 − HHI) | Engagement |
|---|---|---|---|---|
| Apple Podcasts | 50 | 305 | 0.22 (Apple genres) | Not returned by API |
| YouTube | 50 | 237 | 0.74 (topic categories) | Median about 602,000 views per channel |
| Spotify | 50 | 441.5 | Not returned by API | Not returned by API |

| Pair | KS statistic | p-value | Cohen's d |
|---|---|---|---|
| Apple vs YouTube | 0.12 | 0.869 | −0.27 |
| Apple vs Spotify | 0.20 | 0.272 | −0.30 |
| YouTube vs Spotify | 0.18 | 0.396 | 0.22 |

Catalog size does not differ significantly across platforms for the same topic. Apple and YouTube diversity use different taxonomies and are not directly comparable. API results change over time, so reruns on a later date will differ.

## Architecture

```mermaid
flowchart LR
    subgraph P1[Part 1 — Causal]
        G[Synthetic generator<br/>200 users × 90 days] --> S[Sessionise<br/>30-min gap]
        S --> F[Genre entropy<br/>3-day return]
        F --> E[DiD · PSM · Bayesian A/B<br/>clustered OLS]
        E --> N[Null simulation<br/>40 seeds]
    end
    subgraph P2[Part 2 — Cross-platform]
        A[iTunes Search API] --> C[Normalize<br/>missing = null]
        Y[YouTube Data API v3] --> C
        SP[Spotify Web API] --> C
        C --> K[KS tests · Cohen's d<br/>1 − HHI fingerprint]
    end
    E --> R[(results.json)]
    N --> NS[(null_simulation.json)]
    K --> R
    R --> API[FastAPI] --> D[D3.js dashboard]
    E --> M[MLflow]
```

## Stack

| Component | Technology |
|---|---|
| Causal inference | DiD, propensity score matching (scikit-learn), Bayesian Beta-Binomial (PyMC, ArviZ), clustered OLS (statsmodels) |
| Statistical tests | SciPy KS test, Cohen's d, parallel trends |
| Data | pandas, synthetic session generator, iTunes Search API, YouTube Data API v3, Spotify Web API |
| Serving | FastAPI, Jinja2, D3.js v7 |
| Tracking | MLflow |

## Setup

```bash
python3 -m venv ~/.venvs/contentpulse
source ~/.venvs/contentpulse/bin/activate
pip install -r requirements.txt
printf 'YOUTUBE_API_KEY=\nSPOTIFY_CLIENT_ID=\nSPOTIFY_CLIENT_SECRET=\n' > .env
```

Fill in `.env` (YouTube key from Google Cloud with YouTube Data API v3 enabled; Spotify client ID and secret from developer.spotify.com). The pipeline stops with an error if a key is missing.

```bash
export MLFLOW_ALLOW_FILE_STORE=true
python -m pytest tests -q
python main.py --mode demo
python main.py --mode nullsim
python main.py --mode api
```

Open http://localhost:8000 for the dashboard.

## References

Angrist, J.D. & Pischke, J.S. (2008). *Mostly Harmless Econometrics*. Princeton University Press.

Bertrand, M., Duflo, E. & Mullainathan, S. (2004). How much should we trust differences-in-differences estimates? *Quarterly Journal of Economics*, 119(1), 249–275.

Rosenbaum, P.R. & Rubin, D.B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41–55.
