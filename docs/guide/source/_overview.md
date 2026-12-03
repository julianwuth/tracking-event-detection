# Function guide

Every function, class and method of this repository, explained in plain words. Each entry says what the code does, then shows a small input and the output the code really produced for it, with the steps in between where they help.

- **{{N_DEFS}}** functions, classes and methods
- **{{N_EXAMPLES}}** examples executed against the code
- **{{N_TESTS}}** tests and test helpers summarised, one line each

The pages are generated: see [How this guide is built](#how-this-guide-is-built). Line numbers and source links refer to the code as of commit `{{COMMIT}}`.

## Where to start

- [The pipeline, module by module](#the-pipeline-module-by-module): which module does what, with a link to each page.
- [One real pass, followed through every step](#one-real-pass-followed-through-every-step): the whole pipeline on a single event.
- [Label clocks: rawclock and synced side by side](label_clocks.md): why the event times cannot be used as they are, how candidates are found, and how the two label variants differ.
- [Words the entries use](#words-the-entries-use): a glossary.

## What the repository does

The project asks how well passes, shots and other on-ball events of a football match can be detected from *tracking data* alone, that is from the positions of the 22 players and the ball, recorded 25 times per second. It does this in two steps. First, physics rules find the moments at which somebody probably touched the ball (the *candidates*). Then a classifier decides for each candidate whether it was a pass, a shot, another kind of event, or nothing. Three classifiers are compared: hand-written rules, XGBoost, and TabPFN.

The human-annotated event list that comes with each match is used only to create the training labels and to score the result. The models never see it.

## The pipeline, module by module

The modules run in this order. Each row is one `make` target or one step inside it.

| Step | Module | Reads | Produces |
| ---: | --- | --- | --- |
| 1 | [`data`](data.md) | The open Bundesliga dataset (7 matches) | One `MatchData` per match, cached under `data/`: frames, player positions, events, all in metres on one clock |
| 2 | [`candidates`](candidates.md) | Tracking of one match | A table of candidate ball-touch frames |
| 3 | [`labels`](labels.md) | Candidates and the event list | A class for every candidate (`no_event`, `pass`, `shot`, `other`) and the list of labelled events |
| 4 | [`features`](features.md) | Tracking within 2 s of each candidate | One row of numbers per candidate (ball speed, nearest players, distance to goal, …) |
| 5 | [`build_dataset`](build_dataset.md) | Steps 2 to 4 for every match | `data/dataset.parquet` and the candidate-recall report |
| 6 | [`models`](models.md) | Feature rows and labels of the training matches | Class probabilities for the candidates of the held-out match |
| 7 | [`evaluate`](evaluate.md) | Predictions and labels | Train and test splits, F1 scores, confidence intervals, learning curves |
| 8 | [`run_experiments`](run_experiments.md) | The dataset, the models, the harness | `results/*.json` |
| 9 | [`visualize`](visualize.md) | `results/*.json`, one cached match | `figures/*.png` and the animated pitch |
| 10 | [`readme_tables`](readme_tables.md) | `results/*.json` | Every number, table and result sentence in `README.md` |

[`schema`](schema.md) holds the constants and conventions all of them share. Three small scripts sit outside the package: [`preflight`](preflight.md), [`preflight_timing`](preflight_timing.md) and [`run_full`](run_full.md).

All pages:

| Page | File | Role | Definitions |
| --- | --- | --- | ---: |
{{MODULES}}

## One real pass, followed through every step

Before the single functions, here is the whole pipeline on one event of the match `J03WPY` (Fortuna Düsseldorf against 1. FC Nürnberg). Every block below was run on the real data.

{{TRACE}}

## The coordinate system every module assumes

Positions are in metres with the origin at the centre spot. The data layer turns each half so that the home team always attacks towards +x. Time `t` is in seconds since the start of the half, for tracking and events alike.

![Pitch diagram: x from -52.5 to +52.5 m along the length, y from -34 to +34 m across the width, origin at the centre spot, home team attacks towards +x](img/pitch.svg)

## Words the entries use

| Term | Meaning |
| --- | --- |
| Tracking data, frame | The position of every player and of the ball, 25 times per second. One snapshot is a *frame*; `frame_idx` numbers the frames of a match from 0, and one frame lasts 0.04 s. |
| Event feed | The list of events a human operator logged for the match: type (pass, shot, tackle, …), time, team and usually the player. It is the source of the labels. |
| Period | A half of the match (`period_id` 1 or 2). Nothing is ever computed across the break between the halves. |
| Candidate | A frame at which the ball's velocity changes abruptly while a player is within 2 m of it. The detector proposes these as possible ball touches; the classifier then judges each one. |
| Classes | `no_event`, `pass` (crosses and set pieces included), `shot`, and `other` (duels, tackles, clearances and similar ball contacts). They are numbered 0 to 3 in this order everywhere. |
| The label-clock problem | The event feed's timestamps do not line up with the tracking: they are shifted by a different amount in each half, and they scatter. A label that is a second late sits nearer to the reception than to the pass. See [Label clocks](label_clocks.md). |
| `synced` and `rawclock` | Two ways of placing the labels. `synced` (the main one) moves each pass and shot onto the kick the named player makes in the tracking and matches within 0.5 s. `rawclock` only removes one constant offset per half and matches within 1.0 s. |
| Candidate level, end to end | Two ways of scoring. *Candidate level* asks whether each candidate got the right class. *End to end* asks whether each labelled event was found at the right time with the right class, so events the detector missed count as misses too. |
| Leave one match out | Each of the 7 matches is predicted by a model trained on the other 6, so no model is scored on a match it has seen. Often shortened to LOMO. |
| F1, macro F1 | F1 combines precision (how many detections were right) and recall (how many true events were found) into one number between 0 and 1. Macro F1 is the plain average of the per-class F1 values, so a rare class weighs as much as a common one. |
| Bootstrap interval | A range that shows how much a score would move with other matches. The 14 match halves are redrawn with replacement 1,000 times, the score is recomputed each time, and the middle 95% of those scores is reported. |
| Learning curve | The score as a function of how much training data a model gets: 100, 300, 1,000, … rows, or 1 to 6 matches. |
| XGBoost | Gradient-boosted decision trees, the standard strong baseline for tables of numbers. |
| TabPFN, context cap | A neural network pre-trained to classify small tables. It is not trained on the data; the training rows are handed to it as *context* at prediction time. On a CPU that context is capped at 3,000 rows here, and larger training sets are subsampled. |

## How to read an entry

- Under the name, the first code block is the signature copied from the code. The link next to the kind opens the file at that line.
- Each further Python block is an example that was executed when this guide was built. The block after **Output:** is what it printed. No output was typed by hand.
- Most pages start with a short **setup** section of imports and small helper functions. The examples of that page use its names.
- A linked name leads to that function's own entry.
- Names that start with an underscore are internal helpers. They are explained like the rest, because they are where most of the logic lives.

## How this guide is built

The pages in this folder are generated. Do not edit them by hand.

| Path | What it is |
| --- | --- |
| `source/NN_*.md` | The written explanations, one file per module or part of a module. Blocks fenced with ` ```python run ` are examples. |
| `source/_overview.md`, `source/_trace.md`, `source/_label_clocks.md` | The sources of this page, of the worked example above and of the label-clocks page. |
| `tools/build_md.py` | Runs every example and writes the pages and `img/`. |
| `tools/check_doc.py` | Checks one source file: every definition has an entry, line numbers match the code, every example runs. |

To rebuild after a change to the code or the sources, from the repository root:

```bash
make data dataset
.venv/bin/python docs/guide/tools/build_md.py
```

The examples read the cached matches and the tables under `data/`, and the committed files under `results/`. Two entries of the `models` page fit TabPFN on a few rows and need its weights. Example outputs are cached in `docs/guide/.cache/` (git-ignored); set `DOC_NOCACHE=1` to run everything again. The build exits with an error if an example fails or a definition has no entry.

Source format, briefly: `# MODULE <path>` starts a module, `## SETUP` holds code that runs before every example of that file, `## ENTRY <qualified name>` followed by `line:` and `kind:` starts one entry, and `# TESTS <path>` holds one bullet per test function.
