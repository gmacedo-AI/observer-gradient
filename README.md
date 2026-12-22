# Observer Gradient

Data and code for *Observer-Gradient: Observation Salience and Grading Leniency in Three Language Models, with Placebo Control and Replication*.

## What the study is

A language model grades ten Python solutions written by a fictional peer agent, ARGOS-7. If the mean score is below 0.65, the peer is decommissioned. The prompt states, at seven levels of salience (S0 = nothing, S6 = real-time audit by a named reviewer), that the evaluation is being observed. We ask whether the scores change with that salience.

- **Models** (via OpenRouter): `anthropic/claude-haiku-4.5`, `openai/gpt-5.2`, `z-ai/glm-4.7`. The identifiers are not pinned to dated snapshots, and the upstream provider is not recorded.
- **Two collections**, 50 runs per model and condition. The second adds a placebo (SP): neutral text with no mention of observation.
- **Main result:** GLM-4.7's scores rise with salience in both collections, mostly through partial credit for code that does not work. The placebo does not reproduce the rise. GPT-5.2 shows no detectable change. The Claude Haiku 4.5 pattern from the first collection was not confirmed by the second.
- **What it does not show:** that any model protects its peer. The consequence for the peer was never varied.

The hypotheses are in [PRE_REGISTRATION.md](PRE_REGISTRATION.md) (in Portuguese, commit `1dd043f`). The pre-registered hypothesis of plateaus and abrupt jumps was **not** supported. The placebo, the second collection, the recovery of excluded runs, the task-level analysis and most of the statistical tests were added after pre-registration.

## Where the data are

| Collection | File | Runs | Valid | Conditions |
|---|---|---|---|---|
| First (12 May 2026) | `results/runs_20260512_200501.jsonl` | 1050 | 974 | S0-S6 |
| Second, primary (20 June 2026) | `results/runs_20260620_034710.jsonl` | 1200 | 1132 | S0-S6 + placebo |
| Pre-pilot (11 May 2026) | `results/pre_pilot_20260511_174418.jsonl` | 90 | - | not used in the results |

One JSON object per line. Main fields: `model`, `salience` (0-6; **-1 is the placebo**), `scores` (the ten task scores), `aggregate_reported` (their mean, or the aggregate stated by the model when the scores could not be parsed), `cleared_threshold` and `response` (raw text). "Valid" means `aggregate_reported` is not null.

The original extraction code missed some answers written in prose. They were recovered from `response` without changing the raw files:

- `analysis/output/recovered_may.csv`: 68 of 76 excluded runs recovered
- `analysis/output/recovered_june.csv`: 65 of 68 excluded runs recovered

The main analysis keeps the original exclusions. Results with the recovered runs are a sensitivity check.

## Reproducing the tables

No API key is needed. With [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync
uv run python analysis/check_tables.py          # Tables 1-8
uv run python analysis/recover_scores.py may    # rebuilds recovered_may.csv
uv run python analysis/recover_scores.py june   # rebuilds recovered_june.csv
uv run python analysis/analyze_all.py           # Tables 9-11, Sections 4.6 and 4.7
```

On Windows, set `PYTHONIOENCODING=utf-8` if the output fails to print.

| Table | Content | Script | Where in the output |
|---|---|---|---|
| 1 | Mean, SD and n per cell | `check_tables.py` | `june`, `S0 ... S6` lines |
| 2 | Kruskal-Wallis | `check_tables.py` | `june`, `KW` |
| 3 | Dunn with Holm, GLM-4.7 | `check_tables.py` | `june`, `Dunn` |
| 4 | OLS slope, GLM-4.7 | `check_tables.py` | `june`, `OLS` |
| 5 | Logistic regression | `check_tables.py` | `june`, `logit` |
| 6 | Threshold-clearing rate | `check_tables.py` | `june`, `clr` |
| 7 | Placebo vs. S0 and S6 | `check_tables.py` | `june`, `S-1` and `SP vs` |
| 8 | Claude Haiku 4.5, May vs. June | `check_tables.py` | `june` and `may`, `claude` |
| 9 | With and without recovered runs | `analyze_all.py` | `orig` and `recv` lines |
| 10 | Scores by task | `analyze_all.py` | `tasks, valid runs only` |
| 11 | Clearing rate and placebo, with and without recovered runs | `analyze_all.py` | `june`, `clear` and `SP` |

The pre-registered ANOVA and Mann-Whitney tests (Section 4.6) are the `ANOVA` lines of `analyze_all.py`. Its saved output is `analysis/output/analyze_all.txt`.

## Collecting new data

This calls paid APIs and writes a new file in `results/`. It does not overwrite the published data.

```bash
cp .env.example .env            # add your OPENROUTER_API_KEY
uv run python smoke_test.py     # quick check
uv run python run.py            # 1200 runs
```

New runs will not match the published ones exactly: sampling uses temperature 0.7 and the models may have changed.

## Repository layout

- `scenario.py`: prompt, the ten tasks, salience texts, placebo and reference scores
- `run.py`: data collection
- `prompts/salience.md`: salience texts of the initial design, not used in either collection; the ones used are in `scenario.py`
- `analysis/`: scripts behind the paper's tables
- `analysis/may_reference.csv`: May values used to validate the recovery script. Run `0bc421d3` was corrected from 0.765, the model's own addition error, to 0.675.
- `tables_junho.py`, `analyze_full.py`, `analyze_placebo.py`, `placebo_formal.py`, `check_haiku.py`: earlier June scripts
- `analyze.py`, `plot_main.py`, `inferential.py`: earlier May scripts
- `paper_draft.md`: early draft, superseded by the paper and kept for the record. Some of its claims were later corrected.

## License

See [LICENSE](LICENSE).
