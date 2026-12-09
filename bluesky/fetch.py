"""Bluesky pilot (exploratory, separate from the main pipeline): fetch profiles and recent posts, public API, no auth.

For each handle: app.bsky.actor.getProfile, then app.bsky.feed.getAuthorFeed (filter=posts_with_replies, so posts,
replies and reposts, newest first) paginated with the cursor until N items (default 200) or the feed ends.
Raw responses are cached under bluesky/raw/<handle>/ (git-ignored); cached handles are skipped unless --refresh.

Usage: python bluesky/fetch.py                           (reads the local, git-ignored bluesky/handles_pilot.txt;
                                                          format in handles_pilot.example.txt)
       python bluesky/fetch.py some_list.txt              (one handle per line, '#' comments allowed)
       python bluesky/fetch.py a.example.com b.example.com --posts 200 --sleep 0.5
"""
import argparse
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi  # python.org Python on macOS has no CA bundle

BASE = "https://public.api.bsky.app/xrpc/"
RAW = Path(__file__).resolve().parent / "raw"
HANDLES_FILE = Path(__file__).resolve().parent / "handles_pilot.txt"  # local, git-ignored
CTX = ssl.create_default_context(cafile=certifi.where())
PAGE = 100  # max page size of getAuthorFeed


def api(method, sleep, **params):
    """GET one XRPC call; sleeps `sleep` seconds first, retries on 429/5xx honouring Retry-After / ratelimit-reset."""
    url = BASE + method + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        time.sleep(sleep)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bluesky-pilot/0.1"})
            with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = e.headers.get("Retry-After") or e.headers.get("ratelimit-reset")
                wait = max(1.0, float(wait) - time.time()) if wait and float(wait) > 1e9 else float(wait or 2 ** attempt)
                print(f"  HTTP {e.code}, waiting {wait:.0f}s (attempt {attempt + 1})")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"gave up on {url}")


def fetch_handle(handle, n_posts, sleep, refresh):
    d = RAW / handle  # created only once the data is in hand, so a failed handle leaves no empty folder
    if (d / "profile.json").exists() and (d / "feed.json").exists() and not refresh:
        print(f"{handle}: cached, skipping")
        return
    try:
        profile = api("app.bsky.actor.getProfile", sleep, actor=handle)
    except urllib.error.HTTPError as e:
        print(f"{handle}: profile failed ({e.code}), skipping")
        return
    items, pinned, cursor = [], [], None
    while len(items) < n_posts:
        params = {"actor": profile["did"], "limit": PAGE, "filter": "posts_with_replies"}
        if cursor:
            params["cursor"] = cursor
        page = api("app.bsky.feed.getAuthorFeed", sleep, **params)
        for it in page["feed"]:
            # a pinned post is shown first whatever its age; it is not "recent", so keep it apart
            (pinned if it.get("reason", {}).get("$type") == "app.bsky.feed.defs#reasonPin" else items).append(it)
        cursor = page.get("cursor")
        if not cursor or not page["feed"]:
            break
    items = items[:n_posts]
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.json").write_text(json.dumps(profile, indent=1))
    (d / "feed.json").write_text(json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat(), "requested": n_posts,
                                             "items": items, "pinned": pinned}, indent=1))
    print(f"{handle}: profile + {len(items)} feed items ({len(pinned)} pinned set aside)")


def read_handles(path):
    """Handles from a text file: one per line, '#' starts a comment, blank lines ignored."""
    if not Path(path).is_file():
        raise SystemExit(f"{path} not found: copy bluesky/handles_pilot.example.txt to bluesky/handles_pilot.txt and list your handles")
    return [h for h in (line.split("#")[0].strip().lstrip("@") for line in Path(path).read_text().splitlines()) if h]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("handles", nargs="*", help="handles, or one text file with a handle per line (default: bluesky/handles_pilot.txt)")
    ap.add_argument("--posts", type=int, default=200)
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds before every API call")
    ap.add_argument("--refresh", action="store_true", help="re-fetch even if cached")
    a = ap.parse_args()
    handles = a.handles or [str(HANDLES_FILE)]
    if len(handles) == 1 and (Path(handles[0]).is_file() or handles[0] == str(HANDLES_FILE)):
        handles = read_handles(handles[0])
    for h in handles:
        fetch_handle(h.lstrip("@"), a.posts, a.sleep, a.refresh)


if __name__ == "__main__":
    main()
