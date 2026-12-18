# Observability of Black-Box Routing Protocols under Dual Observation Constraints

Code and data accompanying the manuscript *Observability of Black-Box Routing Protocols
under Dual Observation Constraints: A Multimodal Fisher-Information Framework with
Submodular Observation Design*.

The repository contains the protocol abstraction, the multimodal observation model, the
Fisher-information and observation-set design routines, the estimator used in the
experiments, and the scripts that regenerate every table and figure reported in
Section VII of the paper.

## Layout

```
src/                 library code
  protocol.py        metric families and routing fixed point
  topology.py        GraphML loading, feature synthesis
  observation.py     structural / physical / semantic channels, Fisher matrices
  selection.py       submodular greedy, cost-aware density rule, fractional relaxation
  estimation.py      maximum-likelihood and contamination-aware estimators
  integrity.py       routing-tree consistency check
  experiments.py     E1-E8 experiment definitions
  plotting.py        figures
scripts/
  run_experiments.py     runs the suite and writes results/tables + results/figures
  make_tables.py         renders the result tables as markdown
  rebuild_summary.py     rebuilds results/summary.json from the CSV tables
  e4_degree_companion.py degree-ranked baseline for the E4 comparison
data/                the 18 Internet Topology Zoo graphs used in the paper
results/tables/      one CSV per experiment
results/figures/     figures as PNG and PDF
results/summary.json aggregated numbers used in the text
paper/               manuscript source (Markdown + references) and figure files
```

## Requirements

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Reproducing the results

Run everything (about 40 minutes on one desktop core):

```
python scripts/run_experiments.py
```

Run a subset of the experiments, for example the cost-aware and redundancy experiments:

```
python scripts/run_experiments.py --only e7,e8 --reps-e7 20
```

`--quick` reduces the number of repetitions for a fast sanity check. The degree-ranked
companion run of E4 is separate:

```
python scripts/e4_degree_companion.py
```

Render the tables as markdown:

```
python scripts/make_tables.py
```

Rebuild the aggregated summary from the tables without recomputing anything:

```
python scripts/rebuild_summary.py
```

Rebuild the manuscript .docx from the Markdown source (needs pandoc, which pypandoc
downloads on first use):

```
python paper/build_docx.py paper1_observability
```

## Experiment index

| Id | Experiment | Table | Figure |
|---|---|---|---|
| E1 | efficiency of the maximum-likelihood estimator against the bound | II | 1 |
| E2 | observation-set design against seven baselines | III | 2 |
| E3 | modality ablation | V | 4 |
| E4 | robustness to gross reporting errors | VII | 5 |
| E5 | scalability on 18 topologies | IX | 7 |
| E6 | estimation-optimal versus discrimination-optimal design | VI | - |
| E7 | redundancy control (12 vs 39 structural observations) | VIII | 6 |
| E8 | cost-aware design and the fractional relaxation bound | IV | 3 |

## Determinism

Every stochastic quantity (parameter draws, observation noise, injected gross errors)
is generated from fixed seeds that are hard-coded in `src/experiments.py` and in the
scripts. The topology pool is defined by a size rule, not by sampling: it is every
network in the Internet Topology Zoo collection with 10 to 53 nodes (the ten topologies
used in the design experiments), and every network with at most 754 nodes for the
scalability experiment (eighteen topologies).
