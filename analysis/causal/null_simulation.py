import json
import logging
import pandas as pd
import statsmodels.formula.api as smf
from data.streaming_data import generate_user_profiles, generate_listening_events, build_sessions, compute_session_features
from analysis.causal.causal_engine import difference_in_differences, propensity_score_matching, bayesian_ab_test, OUTPUT_DIR

logger = logging.getLogger(__name__)


def simulate_sessions(seed, n_users=200, n_days=90):
    users = generate_user_profiles(n_users, seed=seed)
    users["avg_daily_sessions"] = users["avg_daily_sessions"] * 0.15
    return compute_session_features(build_sessions(generate_listening_events(users, n_days, seed=seed)))


def clustered_effect(df):
    fit = smf.ols("returned_3day ~ high_diversity", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["user_id"])[0]})
    return float(fit.params["high_diversity"]), float(fit.pvalues["high_diversity"])


def run_null_simulation(seeds=range(1, 41)):
    runs = []
    for seed in seeds:
        df = simulate_sessions(seed)
        did = difference_in_differences(df)
        psm = propensity_score_matching(df)
        bay = bayesian_ab_test(df)
        est, p = clustered_effect(df)
        runs.append({
            "seed": seed,
            "n_sessions": len(df),
            "did_estimate": did["did_estimate"], "did_p": did["p_value"],
            "psm_ate": psm["psm_ate"], "psm_p": psm["psm_p_value"],
            "bayes_delta": bay["median_delta"], "bayes_prob": bay["prob_treatment_better"],
            "cluster_estimate": round(est, 4), "cluster_p": round(p, 4),
        })
        logger.info(f"Null seed {seed}: {runs[-1]}")
    r = pd.DataFrame(runs)
    summary = {
        "true_effect": 0.0,
        "n_seeds": len(r),
        "false_positive_rate": {
            "did": round(float((r["did_p"] < 0.05).mean()), 4),
            "psm": round(float((r["psm_p"] < 0.05).mean()), 4),
            "bayesian": round(float(((r["bayes_prob"] > 0.975) | (r["bayes_prob"] < 0.025)).mean()), 4),
            "cluster_robust": round(float((r["cluster_p"] < 0.05).mean()), 4),
        },
        "mean_abs_estimate": {
            "did": round(float(r["did_estimate"].abs().mean()), 4),
            "psm": round(float(r["psm_ate"].abs().mean()), 4),
            "bayesian": round(float(r["bayes_delta"].abs().mean()), 4),
            "cluster_robust": round(float(r["cluster_estimate"].abs().mean()), 4),
        },
        "runs": runs,
    }
    (OUTPUT_DIR / "null_simulation.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"False positive rates at alpha 0.05: {summary['false_positive_rate']}")
    return summary
