# Fault or Event? Methodology decisions

## Design and split discipline

- 2023 is the development year.  Pearson peer rankings and the 75th-percentile definition of an unusual hourly change are fitted there only.
- 2024 is the validation year.  It chooses three versus four ranked peers using availability and relative peer agreement, and chooses the proposed model's rule scale from synthetic-fault F1.
- 2025 is reserved for a single frozen evaluation after the design is locked.  No peer ranking, threshold, rule scale, or fault range may be changed after that evaluation.

## Features

The temporal score uses the **previous** 24 observations and requires 18 valid past observations.  It never includes the current or a future value.  The rolling MAD is the median of absolute deviations from the rolling median.

Peer disagreement uses the simultaneous median from selected 2023-ranked peers and remains missing if fewer than two peers are available.  Event coherence requires an unusual hourly change at the target and a same-sign unusual change at a sufficient fraction of peers.  The unusual-change threshold is each station's 2023 75th percentile of absolute hourly changes.

Flatline evidence must also coincide with peer disagreement.  This avoids treating a genuinely stable high-pollution plateau as a hardware fault.

## Synthetic faults

Each injection is created in an in-memory copy.  The master CSV is never edited.  Episodes are seeded, non-overlapping within a station, avoid missing target data, require two valid peer readings, and have a full ledger of timing, parameters, original values, and injected values.

The synthetic-fault labels prove performance only against these simulated scenarios.  They do **not** confirm real CAAQMS hardware malfunctions.

The pilot now uses LOW, MEDIUM, and HIGH severity strata. Each proposed full run uses 100 episodes per fault type per severity, for 1,500 episodes in each evaluated split. The complete parameter ranges are kept in `source/fault_injector.py` and every episode records its severity and random seed.

## Scale-up readiness

Station columns are discovered from the input CSV when it is loaded. The same feature, peer, injection, and evaluation code therefore works with an arbitrary number of station columns, provided the CSV has `TIMESTAMP` plus at least three stations. The future full study should use a station-selection table that applies the predefined annual-completeness rule before this pipeline is run.

## Event evidence

`data/event_windows.csv` is a registry, not an event detector.  Every event used for a final Event Preservation Rate must have an independently documented source URL before its evidence status is changed to `INDEPENDENTLY_VERIFIED`.  The supplied Diwali 2023 window is presently marked provisional and must not be presented as final external validation.

## Important audit note

During software verification, small exploratory 2025 synthetic runs were made before the flatline rule was tightened.  Therefore do not call any existing 2025 output a final locked result.  Freeze the current version, document the decision, then run one new pre-registered 2025 injection seed exactly once; alternatively obtain a later hold-out period.  Keep the old output as an audit trail rather than deleting or relabeling it.
