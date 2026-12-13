# Political Bot Detection

Data pipeline for a bot-detection project built on the Bot Repository's cresci-2017 and cresci-2015 datasets:
`genuine_accounts` (US humans), `social_spambots_1` (bots) and `E13` (Italian humans).

- Cleaning steps, key numbers and per-script docs: [docs/cleaning.md](docs/cleaning.md)
- Why each choice was made: [docs/decisions.md](docs/decisions.md)
- Cross-source bias test: results in [results/summary.md](results/summary.md), per-check results in [docs/bias_checks.md](docs/bias_checks.md)
- Team comparison of all final models (logistic: al8544; random forest, SVM, ensemble: thaiminhnguyen06-eng; 12-feature forest: ia2513-lang), a combined ensemble and a recommendation: first section of [results/summary.md](results/summary.md)
- Includes a profile-only model (users.csv fields, no tweets) compared with the tweet model: see the last section of [results/summary.md](results/summary.md)
- Settings (paths, 200-tweet cap, 20-tweet minimum, bot country rule): [src/config.py](src/config.py)

## How to reproduce

```bash
pip install -r requirements.txt
python run_all.py
```

This downloads about 665 MB into `data/raw/` (skipped if already there), then writes everything to `data/processed/`.
Needs roughly 6 GB of free disk and several minutes. `data/raw/` and the large cleaned tweet tables are git-ignored.
Each script can also be run on its own, in order: `python src/01_download.py`, `src/02_load_clean.py`, and so on.

## Bluesky pilot

An exploratory pilot, kept separate from the main pipeline, in [`bluesky/`](bluesky/): it checks which of our features can be computed from Bluesky's public API (no auth) for 10 hand-picked accounts. Start with [`bluesky/feature_mapping.md`](bluesky/feature_mapping.md) (available fields, how the self-applied `bot` label appears, feature mapping); decisions in [docs/decisions.md](docs/decisions.md) D28.

The raw API responses are **not** in the repo (`bluesky/raw/` is git-ignored). Re-fetch them, then compute the pilot features (the pilot's own handle list is not in the repo, D29):

```bash
cp bluesky/handles_pilot.example.txt bluesky/handles_pilot.txt   # then list your own handles (local, git-ignored)
python bluesky/fetch.py                             # profiles + latest 200 feed items, cached in bluesky/raw/
python bluesky/features.py                          # writes bluesky/pilot_features.csv
```

Per-account Bluesky outputs (`bluesky/pilot_features.csv`, `pilot_scores.csv`) are git-ignored and stay local (decisions D29). `python src/12_score_bluesky.py` scores the pilot accounts with the 14-feature Twitter model and writes aggregates only to `results/`.

This is not part of `run_all.py`, and nothing is collected at scale.
