# Beat the slime mould - compact resilient railway heuristic

`entry.py` is a self-contained, deterministic Python 3.12 program for the Taskmarket "beat the slime mould" railway-design task. It reads `{people, peaks}` from a city JSON and writes `{nodes, links, peaks}` to a network JSON; it uses only NumPy, SciPy and NetworkX, and no stored networks, place names, real-railway data or internet access.

## Submission text

Practice score: 67.2 (all 5 practice cities beaten; the slime mould scores 129.5).
The program builds a compact 2-edge-connected core over the 50 peaks with MST/TSP starts and multi-start ruin-and-recreate local search, splits core edges at about 1 km spacing, then covers 78% of the population with greedy/top-k LNS branches using exact grid masks and finishes by relocating nodes and reparenting subtrees to shorter attachment points. All choices use fixed seeds and count-based loops and only `{people, peaks}` as input, so the same city always produces the same network without city names, stored networks or the internet.
The change that saved the most track was splitting the core into ~1 km segments so coverage branches can attach anywhere along the core, together with exact-grid coverage accounting and coverage LNS: that alone cut the score from 71.5 to 68.0, and the final version removes 154.7 km of track versus the earlier peak-only coverage growth (Berlin 406.1 vs 436.8 km, Madrid 424.9 vs 447.1, Seoul 587.8 vs 640.0, Vienna 410.1 vs 433.5, Warsaw 469.4 vs 495.6).
It will fail where a hidden real railway already puts more than 78% of residents within 1 km of track, achieves a mean detour below about 1.34, or is much sparser than our fixed 78% coverage target assumes.

## Files

- `entry.py` - solver, self-contained, top level.
- `README.md` - this file (includes the 4-line submission text).

## Run

```bash
python entry.py city.json network.json
```

`city.json` needs `people` (`[[x, y, population], ...]`) and `peaks` (`[[x, y], ...]`). The kit runs the same way:

```bash
python score.py
```

## Method

1. **Resilient core (2-edge-connected spanner on the 50 peaks).** Multi-start ruin-and-recreate LNS (MST and TSP starts, three seeds, 70 iterations each) removes and reconnects long core edges and adds detour chords until the all-pairs shortest-path detour over all peaks is at most 1.34, then prunes redundant edges while preserving 2-edge-connectivity and the detour budget.
2. **Split core.** Every core edge is subdivided at about 1 km spacing so coverage branches can attach anywhere along the core, not only at the peaks.
3. **Exact-grid coverage growth.** Candidate vertices are the peaks, split-core points and the 1,600 highest-population grid cells, with candidate segments up to 6 km. Segment-to-population-distance masks are computed exactly in true 1 km grid coordinates (EPS = 0.998 km) so actual `people_near` stays at/above 0.78 while the track target is not overbuilt. Starting from the core, segments touching the current component are added greedily by newly-covered population per km; 100 deterministic LNS iterations (fixed seed 12345) ruin 18-40% of coverage edges spatially or randomly and regrow them with greedy or top-k softmax selection.
4. **Relocation and post-optimization.** Non-peak and bridge-block nodes are moved toward their neighbours' geometric median/projection where an exact coverage and detour feasibility scan allows; redundant edges are pruned, degree-2 nodes merged, and bridge subtrees reparented to closer core nodes or split points in two rounds.
5. **Determinism and limits.** Fixed seeds, fixed iteration counts, no time-based stopping and no city-file access. Python 3.12 with the kit's NumPy/SciPy/NetworkX. Practice runs take 39-239 seconds per city on the shared development machine; Seoul, the slowest city, takes 178 s with the solver restricted to 2 CPU cores and 2 BLAS threads and peaks at 138 MB RAM (limits: 600 s, 2 processors, 6 GB). Two reruns on stripped city inputs (Madrid, Vienna) produced byte-identical output JSON.

## Practice results (kit's `score.py`)

| city | score | track km | real km | people near (ours / real) | detour (ours / real) | cut off (ours / real) |
|---|---:|---:|---:|---:|---:|---:|
| berlin | 44.0 | 406 | 922 | 0.780 / 0.642 | 1.341 / 1.498 | 0.000 / 0.035 |
| madrid | 59.8 | 425 | 710 | 0.780 / 0.734 | 1.339 / 1.454 | 0.000 / 0.128 |
| seoul | 53.4 | 588 | 1101 | 0.780 / 0.725 | 1.343 / 1.422 | 0.000 / 0.048 |
| vienna | 67.4 | 410 | 609 | 0.780 / 0.680 | 1.339 / 1.596 | 0.000 / 0.271 |
| warsaw | 111.5 | 469 | 421 | 0.780 / 0.509 | 1.314 / 1.586 | 0.000 / 0.385 |

**Average score: 67.2** (previous entry: 71.5; slime mould baseline: 129.5; author recipe: 55.6; lower is better). All three tests are won in all five cities; `cut_off_share` is 0.000 in every city. Kit score 67.2 = 100 * our track / real track averaged over the five cities.
