"""
Step 14a: collect public Google Play reviews for the 6 benchmark lenders' apps (about 500 reviews in total).
Logic: for each lender, find its Play Store app, then download the newest English-language reviews from India, the same number for each star rating (1 to 5), skipping empty or very short ones.
  Balanced stars matter: the newest reviews alone are mostly 5-star 'rate us' popups, which hides the real complaints.
  - Two app ids are known from the Play Store listings (KreditBee, Kissht); the others are found by searching the Play Store and taking
    the first result whose title contains the lender name. The chosen app id, title and developer are printed and saved to market/review_apps.csv
    so you can check they are the right apps. If one is wrong, put the correct id in APP_ID_OVERRIDE below and re-run.
  - Public review text only (no user profiles are stored). Requests are spaced out with a short random pause.
Run from the project folder (needs internet and:  pip install google-play-scraper):
    python market/scrape_reviews.py            (85 reviews per app, about 510 in total)
    python market/scrape_reviews.py 40         (a smaller test run)
Writes market/app_reviews.csv and market/review_apps.csv. Then run:  python market/load_market.py
"""
import csv
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from google_play_scraper import Sort, reviews, search

HERE = Path(__file__).resolve().parent
PER_APP = int(sys.argv[1]) if len(sys.argv) > 1 else 85
PER_STAR = max(1, PER_APP // 5)          # equal number of reviews for each star rating 1 to 5, so the sample is balanced
MIN_CHARS = 15                           # skip empty or one-word reviews
LENDERS = {"KreditBee": "KreditBee personal loan", "Moneyview": "Moneyview loans", "Navi": "Navi personal loan UPI",
           "Fibe": "Fibe instant personal loan", "CASHe": "CASHe instant loan", "Kissht": "Kissht instant loans"}
APP_ID_OVERRIDE = {"KreditBee": "com.kreditbee.android", "Kissht": "com.fastbanking"}     # add or correct ids here if a lookup picks the wrong app

def pause():
    time.sleep(random.uniform(2.0, 4.0))

def with_retries(fn, tries=3):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            print(f"    attempt {k + 1} failed: {type(e).__name__}: {str(e)[:100]}")
            time.sleep(5 * (k + 1))
    raise RuntimeError("giving up after retries")

apps, rows, seen = [], [], set()
fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
for lender, query in LENDERS.items():
    if lender in APP_ID_OVERRIDE:
        app_id, title, dev = APP_ID_OVERRIDE[lender], "(id given)", ""
    else:
        hits = with_retries(lambda: search(query, n_hits=8, lang="en", country="in"))
        match = [h for h in hits if lender.lower() in h["title"].lower()]
        if not match:
            print(f"{lender}: no Play Store result with the lender name in the title. Add its app id to APP_ID_OVERRIDE and re-run.")
            continue
        app_id, title, dev = match[0]["appId"], match[0]["title"], match[0].get("developer", "")
    print(f"{lender}: app {app_id} | {title} | {dev}")
    apps.append({"lender": lender, "app_id": app_id, "app_title": title, "developer": dev})
    pause()
    n0 = len(rows)
    for star in (1, 2, 3, 4, 5):
        result, _ = with_retries(lambda: reviews(app_id, lang="en", country="in", sort=Sort.NEWEST, count=PER_STAR * 4, filter_score_with=star))
        kept = 0
        for r in result:
            text = (r["content"] or "").replace("\r", " ").replace("\n", " ").strip()
            if r["reviewId"] in seen or len(text) < MIN_CHARS:
                continue
            seen.add(r["reviewId"])
            rows.append({"lender": lender, "app_id": app_id, "review_id": r["reviewId"], "rating": r["score"], "review_text": text,
                         "thumbs_up": r["thumbsUpCount"], "review_date": r["at"].strftime("%Y-%m-%d"), "app_version": r.get("appVersion") or "", "fetched_at": fetched_at})
            kept += 1
            if kept >= PER_STAR:
                break
        pause()
    print(f"    kept {len(rows) - n0} reviews")
    pause()

with open(HERE / "review_apps.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["lender", "app_id", "app_title", "developer"]); w.writeheader(); w.writerows(apps)
with open(HERE / "app_reviews.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["lender", "app_id", "review_id", "rating", "review_text", "thumbs_up", "review_date", "app_version", "fetched_at"]); w.writeheader(); w.writerows(rows)
print(f"\nWrote {len(rows)} reviews from {len(apps)} apps to market/app_reviews.csv. Next: python market/load_market.py")
