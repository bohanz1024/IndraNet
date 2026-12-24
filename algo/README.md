# Algorithms

## Discover a circuit

[circuits.py](circuits.py) searches for direct attention-head connections to
other heads and individual MLP units. It needs the [Python bindings](../docs/api.md#build).
For an in-place build, set `PYTHONPATH=python:.` at the repository root.

Use a JSONL panel with one aligned pair of token sequences per line. The
optional `pos` defaults to the final predictor. Omit `other` to measure the
log probability of `target` instead of a logit difference.

```json
{"clean":[5,17,3,5,17],"corrupt":[5,17,8,5,17],"target":3,"other":8}
```

For the two-layer [induction example](../examples/induction_heads.py), allow
all eight heads and no MLP units. Supply separate prompts for evaluation.

```bash
python -m algo.circuits induction.safetensors train.jsonl --holdout test.jsonl \
  --heads 8 --units 0 --top 8 --retain 0.95 --dot circuit.dot > circuit.json
```

The JSON includes the exact signed effect of every candidate on every row,
the initial and retained edge lists, and scores before and after pruning.
The DOT file shows the retained topology. Each edge is an array of writer
block, writer head, reader block, reader index and port (`q`, `k`, `v` or
`mlp`). A node like `L3M12` is unit 12 of block 3.

Head indices always refer to query heads, including for grouped-query
attention. When `model.kv_source(r)` points to an earlier block, block `r`
has only a `q` port for direct attention edges. Its shared keys and values
have no independent intervention sites there. The search tests `k` and `v`
on selected heads in the producer block, with writers strictly before that
block. Each such test measures the producer head's output. The same rules
apply to explicit candidates.

```python
from algo.circuits import Circuit, discover

initial, ranked = discover(model, train_rows, heads=6, units=8, top=10)
graph = initial.prune(model, train_rows, retain=0.95)
held_out = graph.evaluate(model, test_rows)
fixed = Circuit(saved_json["edges"])
shared = graph.compare(fixed)["shared"]
```

1. **Screen nodes.** For each head and unit, sum the activation difference
   times the corrupted metric gradient across positions and head dimensions.
   Rank by mean absolute effect across examples. The head and unit budgets
   apply globally. The screen can miss interacting nodes. Supply an explicit
   list such as `candidates=[(0, 2, 1, 0, "v")]` to bypass screening.
2. **Measure edges.** Enumerate valid connections between selected nodes and
   run [exact edge patching](../docs/methods.md#direct-edge-patching). Keep
   up to `top` nonzero edges by mean absolute effect. Inspect the signed
   effects to distinguish suppression from restoration.
3. **Prune.** Restore the selected receivers together. Reverse the prompts
   while scoring the same tokens to measure damage to clean behavior.
   Try removing edges from weakest to strongest, keeping at least one.
   With `retain=0.95`, a removal must keep the sum of absolute changes within
   5% of the original graph's total absolute effect in **each** direction.
   This is a greedy search. The budget applies to the initial graph, so it
   cannot guarantee 95% recovery of model behavior.
4. **Evaluate on new examples.** For clean minus corrupted gaps `g`, let `x`
   be the restored minus corrupted metric, or clean minus reverse-patched
   metric. Each fidelity is `1 - sum(abs(g - x)) / sum(abs(g))`. Perfect
   recovery scores 1, no change scores 0, and a larger error can score
   below 0. All-zero gaps give `null`. Inspect the raw gaps for weak contrasts.

Use separate discovery and evaluation panels. Compare graphs only on the
same checkpoint. Overlapping edges are candidates for a shared mechanism.
Evaluate a fixed graph on each task to test its contribution. Other paths
remain active during replay, so these tests alone cannot prove that the
graph is necessary or sufficient in isolation.

## Find commitment for a chosen factor

[commit.py](commit.py) asks when changing the predictor's residual makes a
model prefer a donor's next token. For **operation**, change the operation
while keeping the inputs fixed. For **content**, change the inputs while
keeping the operation fixed. The same search works for other named changes,
including the claim being tested, the requested language and the answer code.
Each contrast gets its own block number.

### Run a panel

From the repository root, [install the Python bindings](../docs/api.md#build).
With an in-place build, also set `PYTHONPATH=python`.

```bash
python -m algo.commit model.safetensors panel.jsonl --task arith --split test --fp16
```

Each JSONL row needs `task`, `split`, `square` (or `family`), `corner`,
`text` and `answer`. The optional `step` counts answer tokens supplied before
prediction. Include demonstrations in `text` if the model needs them.

| Corner | Operation | Inputs |
|---|---|---|
| 0 | A | X |
| 1 | B | X |
| 2 | A | Y |
| 3 | B | Y |

Within a square, align the predictor position and final input token. Each
factor must change a disjoint set of token positions. Choose four distinct
reference tokens after the same answer prefix. The tool checks the alignment
and tests both directions of each swap.

### Read the result

For each directed pair, both clean predictions must rank their reference
token first. After each tested block, the donor's full `hook_resid_post`
replaces the recipient's state at the predictor. The recipient keeps its own
prompt history. A switch requires the donor logit to exceed the recipient logit.

- `first` is the earliest **zero-based** block with at least `--threshold`
  (default 80%) of eligible pairs switched. `switched` gives the count there.
  A null result with `eligible=0` means there was no usable evidence.
- `--full` measures every block and reports `counts` and `sustained`, the
  first block from which every later block also passes.
- `patched_rows` counts actual predictor transfers. Both modes reuse prefilled
  histories and batch one-token suffixes. `--batch-rows` limits transfers per pass.

For 80 eligible pairs, the default threshold requires 64 wins. **17 failures
rule a block out** even if all remaining pairs win. The fast search checks
blocks in order and finishes every possible crossing until it finds the first.
It makes no assumption about later reversals or which factor crosses first.
Different batch sizes can change rounding near tied logits.

### Match any number of factors

Use [factor_pairs](contrasts.py) with a table of conditions in the same order
as the predictor prompts. For example, a color claim can vary the card color,
the color named in the claim and the mapping of true and false to letters.

```python
from algo.commit import CommitProbe
from algo.contrasts import factor_pairs

# Each row has a family ID, three conditions, prompt token IDs and a target ID.
pairs = factor_pairs(rows, ("color", "claim", "code"))
probe = CommitProbe(model, [r["tokens"] for r in rows], [r["target"] for r in rows])
result = probe.find(pairs, full=True)
```

Each pair changes only one of the named factors. The other factors and
`group_by` fields (default `"family"`) stay fixed. Use, for example,
`group_by=("split", "family", "input_language")` to keep input language fixed
when testing reply language. Include every relevant control in the grouping.
The helper checks the declared conditions, not the text or token alignment.
Keep using `squares` when the four-corner token checks are required.

Within each group, provide each combination of observed levels once, with
at least two levels per factor. A three-level factor produces six directed
pairs per fixed setting of the other factors. Pairs are sorted by recipient,
then donor. A boolean `eligible` mask on the original rows restricts both
endpoints after the completeness check. For equal coverage across factors,
mark an entire family eligible only when all its conditions pass. Without
that mask, `probe.find` still requires both clean predictions to be correct.
It requires distinct reference tokens for every pair. If two conditions have
the same answer, use a separate diagnostic readout as described below.
The threshold counts pairs, so larger groups can carry more weight.

### Score a different outcome

The default search compares the donor and recipient reference tokens. For
questions such as whether a result transfers under a reversed code, the
expected answer may differ from both tokens. Define that answer per trial
and use [from_wins](contrasts.py) on a full curve from `transfer_curve` or a
saved study. The following arrays contain one row per block from zero to the
last block and one column per trial. `expected` and `keep` each have one
entry per trial.

```python
from algo.contrasts import from_wins

# Require the predicted token to win over the entire vocabulary without a tie.
wins = (top_token == expected) & (top_logit > runner_up_logit)
result = from_wins(wins, eligible=keep, threshold=0.8)
```

Choose `keep` from the unedited prompts, before looking at the interventions.
Exclude trials where the explanations make identical predictions if the goal
is to distinguish them. Keep off-label responses as failures. A sparse set of
sampled blocks cannot establish a first or sustained crossing. An earlier
effect that later disappears can have a `first` and no `sustained` crossing.

### Other inputs

For directed examples, `paired` selects the first differing answer token
separately for each comparison. Supply the answer exactly as it would follow
the prompt, including leading whitespace.

```python
import tfi
from algo.commit import paired

model = tfi.TransformerModel.load("model.safetensors", fp16=True)
base = ("7654 + 1111 =", " 8765")
probe, pairs = paired(model, {
    "op": [(base, ("7654 - 1111 =", " 6543"))],
    "content": [(base, ("7372 + 1910 =", " 9282"))],
})
print(probe.find(pairs))
```

For pretokenized data, use `CommitProbe(model, prompts, targets).find(contrasts)`
with one predictor sequence and next-token ID per example and a list of
`(recipient, donor)` indices per contrast. For saved per-block switch counts,
`from_counts(counts, eligible)` returns both crossings without running a model.

If a study already has a prefix cache and clean predictions, reuse them with
`CommitProbe.from_cache(model, prefix, last, targets, winners, states)`.
Supply one final token per row in `last` and one matrix of predictor states
per post-block hook in `states`. Call `probe.find(contrasts)` for the first
crossings. Use `transfer_curve` to retain a custom logit readout at each block
for every pair, including controls. For subspace studies, `projected_transfer`
keeps the same projection arithmetic for the identity basis and narrower bases.

Use multiple independent examples for task-level estimates. The result
measures transfer of a next-token preference. It cannot locate the first
internal computation or establish that a complete answer will transfer.

Local experiment panels and results under `algo/exp/` stay outside the
published repository. See the [API guide](../docs/api.md) for hook and cache details.
