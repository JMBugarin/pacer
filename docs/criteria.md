# Success criteria

These criteria were set before the simulator was written, and none were changed afterwards.
Each is measured from the result files by `python -m pacer.report fill`.

<!-- results:criteria -->
| | Target | Measured | Status |
|---|---|---|---|
| C1 | Rust simulator equals the Python reference; Belady equals brute force on small traces and is at least every online policy | differential and brute-force tests pass (8 policies); Belady highest in all 16 test cells | met |
| C2 | LRU, best heuristic, oracle ladder and Belady on 4 traces x 4 sizes | all reported (results.md) | met |
| C3 | Better than LRU at 1, 2, 5% on every trace (CI excludes 0) | 11 of 12; not: To-C chat 5% | missed |
| C4 | At least the best tuned heuristic on 3 of 4 traces at 2% and 5%; +1 point on chat somewhere (CI excludes 0) | not worse on 4/4 at 2%, 4/4 at 5%; chat best +2.27 [+1.80, +2.75] | met |
| C5 | Close 20% of the LRU-to-Belady gap on chat at 2% and 5% | 25.0% at 1%, 18.9% at 2%, 2.5% at 5% | missed |
| C6 | Compute-weighted savings at least LRU's everywhere | below LRU in To-C chat 5% | missed |
| C7 | At most 2 us per evicted block; a full sweep under 10 min | 49-230 ns per eviction; slowest single test run 64 min (S3-FIFO), whole pipeline about 4 h | partial |
| C8 | The chat model is never more than 0.5 points below LRU on other traces | worst -0.54 points | missed |
| C9 | Cached-prefix prefill picks the same next token on 99%; TTFT vs LRU with a CI | 97.5% of 200; mean TTFT -1.2% [-2.4%, -0.1%] over requests (2 repeats, drift not covered) | partial |
| C10 | `make reproduce` regenerates every number; CI green | CI green; deterministic stages rebuild identically; 10 ATC'25 test cells were re-run outside the logged run (see the engineering log) | partial |
<!-- /results:criteria -->

## Why the misses are misses

- **C3, C5 (chat at 5%).** On chat at larger caches the remaining headroom is knowing which
  conversations have ended. With the metadata the traces carry, whether a request gets a
  follow-up at all is barely predictable (AUC 0.63 against 0.61 from the turn number alone,
  `results/trace_stats.json`), and on held-out rows with horizons of 5 minutes or more the
  model is no better than ATC'25's. This is a limit of the features available, not of tuning:
  no tuned heuristic gets closer either.
- **C6 (compute-weighted, chat at 5%).** The fixed configuration scores reuse, not saved
  compute, and tends to evict long conversations, whose deep blocks are the most expensive to
  recompute. A follow-up variant that scores reuse probability times block cost (alpha from the
  M5 Pro calibration, not tuned) leads on chat at 1-5% in compute saved, but falls slightly below
  LRU at 10% and gives up hit ratio, so C6 stays missed for any single configuration
  (results.md, "Scoring by saved compute").
- **C7 (sweep time).** Pacer and most baselines take seconds per run; the time goes to the
  S3-FIFO adaptation, which re-queues blocks it cannot evict and dominates the 24-setting grid.
- **C8 (transfer).** The chat model falls 0.54 points below LRU on coder at 10%, just past the
  0.5 limit; models from other workloads do far worse. Per-workload training is the remedy used.
- **C9 (live).** The 2.5% of next tokens that differ come from bf16 arithmetic on near-tied
  logits (cached and full prefill reduce in a different order); no noise-floor control was run
  to confirm this. The TTFT interval covers request sampling over two repeats, not run-to-run
  drift.
- **C10 (reproduce).** The second ATC'25 fit was added after the logged pipeline run, and its
  10 test cells were re-run outside it (engineering log, test-hour use 6).

C9 follow-up (Nov 2026, outside the generated table): root cause and frozen v3 results are in [serving v3](evidence/serving-v3/REPORT.md). Verified-output mode meets token agreement by construction and loses the latency gain. Cached mode measured 96.97% on the new workload, so C9 stays partial.

C9 follow-up 2 ([serving v4](evidence/serving-v4/REPORT.md)): exact output, which pads each quantized matmul up to the row count where MLX's kernel choice stops depending on it, makes cached prefill bitwise equal to full prefill. That held on 77/77 checks and 664/664 audited hits. On the frozen synthetic v4 workload, Pacer's mean TTFT was below LRU's in all four paired repeats (−0.37 to −0.44 ms). This was not re-run on the held-out trace-A replay this criterion was set on, so C9 stays partial in the table.

### C9 follow-up 3 · held-out trace A with exact output

[Replay data](../results/live/replay-exact.json) covers the original 400 requests starting
at 3,600 s, with an 8% cache and two repeats. Of 200 sampled LRU hits, **91 served cached
logits** and all 91 matched full prefill bit for bit. The other 109 used full recomputation.
The diagnostic also computed the unused cached predictions for those 109. One differed
in its top token, explaining the raw 199/200. No sampled request served a different token.
This is a sample, not an audit of every hit or every policy.

Mean time to first token was 160.53 ms for Pacer and 156.58 ms for LRU, **2.52% slower**
(95% paired bootstrap interval from 1.55% to 3.54% slower). Both medians rounded to
35.8 ms. Other CPU work ran concurrently and the request bootstrap does not capture
drift between repeats. The original table describes cached mode. Exact mode meets
the sampled agreement target here but shows no latency advantage.

Reproduce from the repository root with the live dependencies installed:

```sh
python scripts/live_replay.py --limit 400 --start 3600 --tpot 0.002 --cap 0.08 \
  --repeats 2 --check 200 --exact-output --out results/live/replay-exact.json
```

The script limits the MLX allocator cache to 2 GiB or its workspace plus 1 GiB, whichever is
larger, and sets no limit on total memory. The saved file does not record either value.
Calibration stops at one chunk (2,048 rows here) because longer prompts recompute.
