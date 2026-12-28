# Beat the slime mould — compact resilient railway heuristic

`entry.py` is a self-contained, deterministic Python 3.12 program for the Taskmarket "beat the slime mould" railway-design task. It reads `{people, peaks}` from a city JSON and writes `{nodes, links, peaks}` to a network JSON; it uses only NumPy, SciPy and NetworkX, and no stored networks, place names, real-railway data or internet access.

## Submission text

Practice score: 71.5 (all 5 practice cities beaten; the slime mould scores 129.5).
The program builds a compact 2-edge-connected core over the 50 peaks with an MST, Delaunay augmentation, greedy detour chords and ruin-and-recreate local search, then grows coverage branches by greedily adding the segment with the best newly-covered population per km and merging redundant degree-2 nodes. All choices use fixed seeds and grid-based distance masks, so the same input always produces the same network without reading city names, the real railway or the internet.
The change that saved the most track was loosening the all-peaks detour target to 1.34 and repairing the core with multi-start LNS (about 137 km less core track across the five practice cities than the earlier 1.28 greedy core).
It will fail where a hidden real railway already puts more than 78% of residents within 1 km of track or achieves a mean detour below about 1.34, or where the fixed 78% coverage target overbuilds in a city whose real railway is much sparser.

## Files

- `entry.py` — solver, self-contained, top level.
- `README.md` — this file.

## Run

```bash
python entry.py city.json network.json
```

`city.json` needs `people` (`[[x, y, population], ...]`) and `peaks` (`[[x, y], ...]`). The kit runs the same way:

```bash
python score.py
```

## Method

1. **Resilient core (2-edge-connected spanner on the 50 peaks).** A Euclidean MST is augmented with Delaunay chords, then greedy chords are added until the mean all-pairs shortest-path detour is at most 1.34; longest redundant chords are pruned while preserving 2-edge-connectivity and the detour budget. Several starting targets and multi-start ruin-and-recreate LNS (remove 1–6 long edges, reconnect components and cover bridges, add detour chords, prune) improve the core. Because the core is 2-edge-connected over every peak, no bridge separates any peak, so the cut-off score is 0.
2. **Population coverage growth.** Candidate vertices are the peaks plus the 1,600 highest-population grid cells away from peaks, with candidate segments up to 6 km. A sparse grid mask precomputes which population cells lie within 0.998 km of each segment. Starting from the core, segments touching the current component are added greedily by newly-covered population per km until 78% of the population is within 1 km of track (a conservative margin against the sampler's 1.0 km threshold). Redundant segments are pruned and degree-2 cell vertices are merged into straight edges, then 40 LNS iterations remove groups of coverage segments and regrow them.
3. **Determinism and limits.** Fixed seeds, fixed iteration counts, no time-based stopping and no city-file access. Python 3.12 with the kit's NumPy/SciPy/NetworkX. The practice runs take about 28–39 seconds per city on the development machine (well under the 10 minute / 2 processor limit).

## Practice results (kit's `score.py`)

| city | score | track km | real km | people near (ours / real) | detour (ours / real) | cut off (ours / real) |
|---|---:|---:|---:|---:|---:|---:|
| berlin | 47.4 | 437 | 922 | 0.780 / 0.642 | 1.326 / 1.498 | 0.000 / 0.035 |
| madrid | 62.9 | 447 | 710 | 0.780 / 0.734 | 1.342 / 1.454 | 0.000 / 0.128 |
| seoul | 58.1 | 640 | 1101 | 0.780 / 0.725 | 1.346 / 1.422 | 0.000 / 0.048 |
| vienna | 71.2 | 434 | 609 | 0.780 / 0.680 | 1.329 / 1.596 | 0.000 / 0.271 |
| warsaw | 117.7 | 496 | 421 | 0.780 / 0.509 | 1.262 / 1.586 | 0.000 / 0.385 |

**Average score: 71.5** (slime mould baseline: 129.5; lower is better). All three tests are won in all five cities. Re-running on the same stripped city input produced byte-identical output JSON (SHA-256 match).
