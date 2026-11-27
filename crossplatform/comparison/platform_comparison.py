import logging
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path("data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_platform_data(platform_data: dict) -> dict:
    dfs = {}

    if platform_data.get("apple"):
        df = pd.DataFrame(platform_data["apple"])
        df = df.rename(columns={
            "episode_count": "content_count",
            "rating_count": "engagement_proxy",
            "avg_rating": "quality_signal",
        })
        df["platform"] = "apple"
        dfs["apple"] = df

    if platform_data.get("youtube"):
        df = pd.DataFrame(platform_data["youtube"])
        df = df.rename(columns={
            "video_count": "content_count",
            "view_count": "engagement_proxy",
            "subscriber_count": "quality_signal",
        })
        df["platform"] = "youtube"
        dfs["youtube"] = df

    if platform_data.get("spotify"):
        df = pd.DataFrame(platform_data["spotify"])
        df = df.rename(columns={
            "episode_count": "content_count",
            "followers": "engagement_proxy",
            "chart_position": "quality_signal",
        })
        if "quality_signal" in df.columns:
            df["quality_signal"] = 31 - df["quality_signal"]
        df["platform"] = "spotify"
        dfs["spotify"] = df

    return dfs


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce").dropna()


def _median(df: pd.DataFrame, col: str):
    s = _numeric(df, col)
    return float(s.median()) if len(s) else None


def compute_platform_fingerprint(dfs: dict) -> pd.DataFrame:
    fingerprints = []
    for platform, df in dfs.items():
        genres = df["genre"].dropna() if "genre" in df.columns else pd.Series(dtype=object)
        if len(genres):
            shares = genres.value_counts(normalize=True)
            diversity = round(float(1 - (shares ** 2).sum()), 4)
        else:
            diversity = np.nan

        if "release_frequency_days" in df.columns:
            consistency = round(float(1 / (1 + df["release_frequency_days"].std())), 4)
        else:
            consistency = np.nan

        fingerprints.append({
            "platform": platform,
            "content_volume_raw": _median(df, "content_count"),
            "engagement_raw": _median(df, "engagement_proxy"),
            "quality_raw": _median(df, "quality_signal"),
            "diversity": diversity,
            "consistency": consistency,
        })

    fp_df = pd.DataFrame(fingerprints)

    for col in ["content_volume_raw", "engagement_raw", "quality_raw"]:
        values = pd.to_numeric(fp_df[col], errors="coerce")
        fp_df[col.replace("_raw", "")] = values / values.max() if values.max() > 0 else np.nan

    return fp_df[["platform", "content_volume", "engagement",
                   "quality", "diversity", "consistency"]]


def statistical_comparison(dfs: dict) -> dict:
    results = {}
    platforms = list(dfs.keys())

    for i in range(len(platforms)):
        for j in range(i + 1, len(platforms)):
            p1, p2 = platforms[i], platforms[j]
            pair_key = f"{p1}_vs_{p2}"

            for metric in ["content_count", "engagement_proxy"]:
                s1 = _numeric(dfs[p1], metric)
                s2 = _numeric(dfs[p2], metric)

                if len(s1) < 3 or len(s2) < 3:
                    continue

                ks_stat, ks_pval = stats.ks_2samp(s1, s2)
                pooled_std = np.sqrt((s1.std() ** 2 + s2.std() ** 2) / 2)
                cohens_d = (s1.mean() - s2.mean()) / (pooled_std + 1e-9)

                results[f"{pair_key}_{metric}"] = {
                    "platform_1": p1,
                    "platform_2": p2,
                    "metric": metric,
                    "n_1": int(len(s1)),
                    "n_2": int(len(s2)),
                    "ks_statistic": round(float(ks_stat), 4),
                    "ks_pvalue": round(float(ks_pval), 4),
                    "cohens_d": round(float(cohens_d), 4),
                    "significant": bool(ks_pval < 0.05),
                    "p1_median": round(float(s1.median()), 2),
                    "p2_median": round(float(s2.median()), 2),
                }

    return results


def run_cross_platform_analysis(platform_data: dict) -> dict:
    dfs = normalize_platform_data(platform_data)
    if not dfs:
        logger.warning("No platform data available for comparison")
        return {}

    fingerprint = compute_platform_fingerprint(dfs)
    statistical = statistical_comparison(dfs)

    summary = {}
    for platform, df in dfs.items():
        summary[platform] = {
            "n_shows": len(df),
            "median_content_count": _median(df, "content_count"),
            "median_engagement": _median(df, "engagement_proxy"),
        }

    fingerprint.to_csv(OUTPUT_DIR / "platform_fingerprint.csv", index=False)
    logger.info(f"\nPlatform Fingerprint:\n{fingerprint.to_string()}")

    return {
        "fingerprint": fingerprint.astype(object).where(fingerprint.notna(), None).to_dict(orient="records"),
        "statistical_tests": statistical,
        "platform_summary": summary,
        "n_platforms": len(dfs),
        "topic": platform_data.get("topic", ""),
    }
