# Controlled coefficient substitution

This diagnostic uses the same vLLM 0.36.0 backport as the original divergence study. It is separate from the upstream comparison. For each of 18 divergent prompts and one synthetic control the instrumented graph replayed a common teacher-forced prefix. Both passive paths reproduced all clean predictions through the first different token. Each intervention replayed the same prefix. Its success criterion was agreement with every donor prediction through the first differing token.

| Mode | B into stock | Stock into B |
|---|---:|---:|
| IDs only (i) | 12/19 | 14/19 |
| Coefficients by rank (w) | 19/19 | 19/19 |
| Coefficients by ID (a) | 19/19 | 19/19 |
| Permute intact ID-weight pairs only for equal sets (p) | 2/19 | 1/19 |
| Both (iw) | 19/19 | 19/19 |

In results/swaps.csv A means recipient stock and C means recipient backport for compatibility with the archived controls. These letters are local to the causal experiment. Counts cover 311 decode steps times 30 layers, excluding prefill. The passive trajectories have 7,989 matching ordered lists, 962 reorderings and 379 set changes. Set changes occurred in 18 pairs. Shared-ID coefficients differed on the first decode step for all pairs.

The ID-matched intervention uses the donor coefficient for each shared ID and retains the current coefficient for a missing ID, without rescaling. The rank control would intentionally ignore identity. We captured recipient IDs during both weight-only experiments and verified category labels independently against donor snapshots. All 9,330 pre-swap lists matched the donor in order in each direction and each weight-only mode. There was no assignment to a different expert. Thus enforcing matched coefficients from the beginning kept later decisions aligned in this selected sample. It cannot exclude a causal role for expert replacements on other trajectories. The IDs-only control changes IDs while holding slot weights fixed and does not isolate a pure set change.

For the synthetic control, intervention on just one layer at a time matched the donor for 10/30 and 5/30 layers respectively. The experiment does not identify a single necessary layer or quantify how much each layer contributed. Debug synchronization and copies exclude these runs from timing. An outer shell error was logged after container execution when the launcher file was updated. All 288 expected records were independently checked, including the 60 layer controls.
