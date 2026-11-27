import os
import json
import time
import logging
import hashlib
import requests
from pathlib import Path
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)
CACHE_DIR = Path("data/cache/api")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_DELAY = 0.5


def _cache_key(url: str, params: dict) -> str:
    key = url + json.dumps(params, sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()


def _cached_get(url: str, params: dict = None,
                headers: dict = None, ttl_hours: int = 24) -> Optional[dict]:
    params = params or {}
    cache_file = CACHE_DIR / f"{_cache_key(url, params)}.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        age_hours = (time.time() - cached["cached_at"]) / 3600
        if age_hours < ttl_hours:
            return cached["data"]

    resp = requests.get(url, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    cache_file.write_text(json.dumps({"cached_at": time.time(), "data": data}))
    time.sleep(REQUEST_DELAY)
    return data


def _require(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} not set in .env")
    return value


def collect_apple_podcasts(search_term: str, limit: int = 50) -> list:
    url = "https://itunes.apple.com/search"
    params = {
        "term": search_term,
        "media": "podcast",
        "limit": limit,
        "country": "US",
    }
    data = _cached_get(url, params)

    podcasts = []
    for item in data.get("results", []):
        podcasts.append({
            "platform": "apple",
            "show_name": item.get("collectionName", ""),
            "author": item.get("artistName", ""),
            "genre": item.get("primaryGenreName"),
            "episode_count": item.get("trackCount"),
            "rating_count": item.get("userRatingCount"),
            "avg_rating": item.get("averageUserRating"),
            "feed_url": item.get("feedUrl", ""),
            "collection_id": item.get("collectionId", ""),
            "release_date": item.get("releaseDate", ""),
        })

    logger.info(f"Apple Podcasts: collected {len(podcasts)} results for '{search_term}'")
    return podcasts


def collect_youtube_podcasts(search_term: str, max_results: int = 50) -> list:
    key = _require("YOUTUBE_API_KEY")
    data = _cached_get("https://www.googleapis.com/youtube/v3/search", {
        "part": "snippet",
        "q": f"{search_term} podcast",
        "type": "channel",
        "maxResults": min(max_results, 50),
        "key": key,
        "relevanceLanguage": "en",
    }, ttl_hours=168)

    channel_ids = [item["id"]["channelId"] for item in data.get("items", [])
                   if "channelId" in item.get("id", {})]

    stats_data = _cached_get("https://www.googleapis.com/youtube/v3/channels", {
        "part": "statistics,snippet,topicDetails",
        "id": ",".join(channel_ids),
        "key": key,
    }, ttl_hours=168)

    podcasts = []
    for item in stats_data.get("items", []):
        stats = item.get("statistics", {})
        snippet = item.get("snippet", {})
        topics = item.get("topicDetails", {}).get("topicCategories", [])
        podcasts.append({
            "platform": "youtube",
            "show_name": snippet.get("title", ""),
            "author": snippet.get("title", ""),
            "genre": topics[0].rsplit("/", 1)[-1] if topics else None,
            "subscriber_count": int(stats["subscriberCount"]) if "subscriberCount" in stats else None,
            "video_count": int(stats.get("videoCount", 0)),
            "view_count": int(stats.get("viewCount", 0)),
            "channel_id": item.get("id", ""),
            "description": snippet.get("description", "")[:200],
        })

    logger.info(f"YouTube: collected {len(podcasts)} channels for '{search_term}'")
    return podcasts


def collect_spotify_podcasts(search_term: str, limit: int = 50) -> list:
    token = requests.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "client_credentials"},
        auth=(_require("SPOTIFY_CLIENT_ID"), _require("SPOTIFY_CLIENT_SECRET")),
        timeout=10,
    )
    token.raise_for_status()
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    items = []
    for offset in range(0, limit, 10):
        data = _cached_get("https://api.spotify.com/v1/search", {
            "q": search_term,
            "type": "show",
            "market": "US",
            "limit": 10,
            "offset": offset,
        }, headers=headers)
        items += data.get("shows", {}).get("items", [])

    podcasts = []
    for item in items:
        if not item:
            continue
        podcasts.append({
            "platform": "spotify",
            "show_name": item.get("name", ""),
            "author": item.get("publisher", ""),
            "episode_count": item.get("total_episodes"),
            "show_id": item.get("id", ""),
        })

    logger.info(f"Spotify: collected {len(podcasts)} shows for '{search_term}'")
    return podcasts


def collect_all_platforms(search_term: str = "technology") -> dict:
    logger.info(f"Collecting cross-platform data for topic: '{search_term}'")
    return {
        "apple": collect_apple_podcasts(search_term),
        "youtube": collect_youtube_podcasts(search_term),
        "spotify": collect_spotify_podcasts(search_term),
        "topic": search_term,
        "collected_at": datetime.utcnow().isoformat(),
    }
