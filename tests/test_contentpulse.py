import json
import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.streaming_data import generate_user_profiles, generate_listening_events, build_sessions, compute_session_features
from crossplatform.comparison.platform_comparison import normalize_platform_data, compute_platform_fingerprint, run_cross_platform_analysis
from crossplatform.collectors import platform_collectors
from analysis.causal.null_simulation import clustered_effect


class TestDataGeneration:
    def test_user_profiles_shape(self):
        users = generate_user_profiles(10)
        assert len(users) == 10
        assert "user_id" in users.columns
        assert "diversity_tendency" in users.columns

    def test_diversity_tendency_bounded(self):
        users = generate_user_profiles(50)
        assert (users["diversity_tendency"] >= 0).all()
        assert (users["diversity_tendency"] <= 1).all()

    def test_listening_events_generated(self):
        users = generate_user_profiles(5)
        events = generate_listening_events(users, n_days=30)
        assert len(events) > 0
        assert "genre" in events.columns
        assert "duration_sec" in events.columns

    def test_sessions_built(self):
        users = generate_user_profiles(5)
        events = generate_listening_events(users, n_days=30)
        sessions = build_sessions(events)
        assert "session_id" in sessions.columns

    def test_session_gap_spans_days(self):
        events = pd.DataFrame({
            "user_id": ["u1", "u1"],
            "timestamp": [pd.Timestamp("2023-01-01 10:00"), pd.Timestamp("2023-01-02 10:05")],
            "genre": ["pop", "rock"],
        })
        assert build_sessions(events)["session_id"].nunique() == 2

    def test_genre_entropy_non_negative(self):
        users = generate_user_profiles(10)
        events = generate_listening_events(users, n_days=60)
        sessions = build_sessions(events)
        features = compute_session_features(sessions)
        assert (features["genre_entropy"] >= 0).all()

    def test_return_rate_binary(self):
        users = generate_user_profiles(10)
        events = generate_listening_events(users, n_days=60)
        sessions = build_sessions(events)
        features = compute_session_features(sessions)
        assert features["returned_3day"].isin([0, 1]).all()


class TestNullSimulation:
    def test_clustered_effect_null(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "user_id": np.repeat(np.arange(50), 20),
            "high_diversity": rng.integers(0, 2, 1000),
            "returned_3day": rng.integers(0, 2, 1000),
        })
        est, p = clustered_effect(df)
        assert abs(est) < 0.1
        assert 0 <= p <= 1


class TestCollectors:
    def test_youtube_requires_key(self, monkeypatch):
        monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
        with pytest.raises(RuntimeError):
            platform_collectors.collect_youtube_podcasts("technology")

    def test_spotify_requires_credentials(self, monkeypatch):
        monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
        with pytest.raises(RuntimeError):
            platform_collectors.collect_spotify_podcasts("technology")


class TestCrossPlatform:
    def setup_method(self):
        self.platform_data = {
            "apple": [{"show_name": f"Show {i}", "episode_count": 50 + i,
                       "rating_count": None, "avg_rating": None,
                       "genre": "Technology" if i % 2 else "News", "platform": "apple"} for i in range(10)],
            "youtube": [{"show_name": f"Channel {i}", "video_count": 30 + i,
                         "view_count": 10000 * i, "subscriber_count": 1000 * i,
                         "genre": "Technology", "platform": "youtube"} for i in range(10)],
            "spotify": [{"show_name": f"Podcast {i}", "episode_count": 40 + i,
                         "platform": "spotify"} for i in range(10)],
        }

    def test_normalize_returns_dfs(self):
        dfs = normalize_platform_data(self.platform_data)
        assert len(dfs) == 3
        assert "apple" in dfs
        assert "youtube" in dfs

    def test_fingerprint_dimensions(self):
        dfs = normalize_platform_data(self.platform_data)
        fp = compute_platform_fingerprint(dfs)
        assert len(fp) == 3
        assert "content_volume" in fp.columns
        assert "engagement" in fp.columns

    def test_fingerprint_values_bounded(self):
        dfs = normalize_platform_data(self.platform_data)
        fp = compute_platform_fingerprint(dfs)
        for col in ["content_volume", "engagement", "diversity", "consistency"]:
            values = fp[col].dropna()
            assert (values >= 0).all()
            assert (values <= 1).all()

    def test_missing_signals_are_null_not_zero(self):
        fp = compute_platform_fingerprint(normalize_platform_data(self.platform_data)).set_index("platform")
        assert pd.isna(fp.loc["spotify", "diversity"])
        assert pd.isna(fp.loc["apple", "engagement"])

    def test_results_json_safe(self):
        out = run_cross_platform_analysis(self.platform_data)
        json.dumps(out, allow_nan=False)
        assert not any(k.endswith("engagement_proxy") for k in out["statistical_tests"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
