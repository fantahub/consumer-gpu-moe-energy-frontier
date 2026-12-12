# Speculative decoding on one RTX 3090

Adam Latrous · Technical report 2.0.0 · 12 December 2026

Read [the report](study.pdf) or its [text version](manuscript.md). The text version gives
the plotted values as tables. This revision replaces the performance estimates in
[version 1](https://doi.org/10.5281/zenodo.25034929) with five new rounds at a fixed
249.6 W cap. The [series DOI](https://doi.org/10.5281/zenodo.25034928) resolves to the
latest version. Cite the version-specific DOI shown on the record for these files.

## What the comparison supports

On this fixed workload, DFlash 2 with n-gram lookup delivered 11.71% higher pooled
completion throughput than the baseline without speculation. The device energy
counter fell by 11.46% for the same tasks. Integrating reported power also gives
11.46% lower energy after rounding, despite absolute readings about 10% higher.
There was no external power meter. Treat system energy as a scenario calculation.
The repeated questions and exploratory grading cannot establish equivalent accuracy.

## Recalculate the results offline

Download `reproduce.py` and `ENVIRONMENT_LOCK.json` from this version to the same
directory. With Python 3.11 or later, run the following command there.

```sh
python -I -B reproduce.py
```

The program uses the Python standard library. It checks its input and recomputes
the results. A successful run ends with `ALL_CHECKS_PASSED`. This is a numerical
reconstruction from recorded measurements. It cannot authenticate the acquisition,
rerun inference or verify grading decisions. No models, source tasks, generated
programs or raw answers are bundled.

## Reading the evidence

- `inputs` gives SHA-256 hashes for the model files, server and benchmark files.
  `commands` records requested arguments with local paths and ports removed.
  The startup logs reported that the separate cache-reuse option was disabled.
  The scored requests contained zero cached prompt tokens.
- `schedule` lists the five accepted launch orders. One earlier attempt stopped
  because the meter detected another GPU client. The entire affected round restarted.
  `preflight` records the checks before each accepted scored launch.
- `windows` contains two suites for each configuration and round. Fields `a`, `b`
  and `s` identify the configuration, round and suite. Each `values` row contains
  a pass flag, completion token count, client elapsed nanoseconds, length-stop flag
  and strict math pass flag (null for code). Row order is fixed within each suite.
- `start` and `end` give relative nanoseconds, GPU millijoules and total and idle CPU
  counters in 100 ns ticks. `samples` stores relative nanoseconds, watts, relative GPU
  millijoules and device memory in MiB. `pre` is the final GPU utilization percentage
  before launch. `peak` is device-wide MiB.
- `stream` holds separate matched timing observations. Durations are milliseconds
  except for `delay_ns`, the time between starting preparation and starting reuse.
  `repeats` gives the round, configuration, zero-based task within suite (m or c),
  original pass flag and agreement on retest for both sides of the disputed pairs.

## Calculation details

Pool tokens and elapsed seconds separately before dividing. Divide total GPU
millijoules by one million and then by five for mean kJ per round. Integrate adjacent
power readings using their mean times the actual interval in seconds. The device
counter is primary. Both signals include desktop activity. The host estimate uses
the change in active CPU time across all processors during each window.

The math grader tries the whole answer, stripped formatting, a boxed value, the
final `####` marker and an explicit answer or final label, then falls back to the
last number. It compares decimals. The stricter check requires a trailing marked
number. For code, the grader takes the last compatible fenced block when present
and combines the definition or completion with the problem context before testing.
The recorded grades are inputs to this release.

For each round, form a vector of the 364 paired pass differences (D6 minus B0).
The Wald interval uses its mean plus or minus about 1.96 times the population standard
deviation divided by the square root of 364. The exact test doubles the smaller
binomial tail among discordant pairs and caps it at one. The report treats these
checks as descriptive. The latency p95 uses the nearest rank.

## Attribution and terms

AI tools assisted with code, analysis, writing and internal checks. These checks
did not include an independent hardware replication or external peer review.

The report credits the upstream methods and datasets in Appendix B. The exact draft
conversion history is unresolved. No claim of a new decoding algorithm is made.
The report and measurements use CC BY 4.0. The Python script uses the MIT License.
See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
