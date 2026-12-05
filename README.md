# Political Bot Detection

Data pipeline for a bot-detection project built on the Bot Repository's cresci-2017 and cresci-2015 datasets:
`genuine_accounts` (US humans), `social_spambots_1` (bots) and `E13` (Italian humans).

- Cleaning steps, key numbers and per-script docs: [docs/cleaning.md](docs/cleaning.md)
- Why each choice was made: [docs/decisions.md](docs/decisions.md)
- Cross-source bias test: results in [results/summary.md](results/summary.md), per-check results in [docs/bias_checks.md](docs/bias_checks.md)
- Settings (paths, 200-tweet cap, 20-tweet minimum, bot country rule): [src/config.py](src/config.py)

## How to reproduce

```bash
pip install -r requirements.txt
python run_all.py
```

This downloads about 665 MB into `data/raw/` (skipped if already there), then writes everything to `data/processed/`.
Needs roughly 6 GB of free disk and several minutes. `data/raw/` and the large cleaned tweet tables are git-ignored.
Each script can also be run on its own, in order: `python src/01_download.py`, `src/02_load_clean.py`, and so on.
