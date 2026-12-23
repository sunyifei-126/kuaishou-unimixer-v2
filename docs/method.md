# From five tokens to a score

[UniMixer-V2, version 1](https://arxiv.org/html/2612.34300v1) describes feature interaction and sequence retrieval in a shared token space. Here `B` counts requests, `N` counts real candidates, `D` is the width and `L` the cap for each event domain. Parameters act on row vectors. All references below use that version's equation numbers.

## 1. Token construction · equations 1–6

[UniMixer.tokenize](../src/unimixer/model.py) uses one two-layer SiLU MLP for each of three non-sequential groups. [Compressor](../src/unimixer/layers.py) runs a single query against each history, applies a linear layer and a GLU to its weighted output, then projects it to one token. A separate projection keeps the original event axis for later retrieval.

| Branch | Static groups | Query input | Event embeddings | Token shape |
| --- | --- | --- | --- | --- |
| User | User ID and tab | Sum of those two embeddings | Previously clicked video IDs | `[B,3,D]` |
| Item | Video ID | Video embedding | IDs of previous viewers who clicked | `[N,2,D]` |

Both histories have shape `[batch,L,D]` before concatenation. Empty histories yield exactly zero attention. The compressor's biases can still produce a cold-start token. These five tokens, query inputs and click-derived histories are concrete feature choices for the JSONL schema.

## 2. Feature interaction · equations 7–9

For each token, `Basis` combines learned local matrices with signed coefficients. A separate bank creates one global matrix per embedding channel. With `T=5`, the two banks produce `[T,D,D]` and `[D,T,T]` weights. The coefficient vectors do not depend on a particular request.

```text
local[t]      = sum_k c[t,k] * basis_local[k]
global[d]     = sum_k r[d,k] * basis_global[k]
H[b,t,:]      = unit(X[b,t,:]) @ ball_columns(local[t])
M[b,:,d]      = H[b,:,d] @ ball_columns(global[d])
feature[b,t]  = ball(M[b,t,:])
```

`unit` divides by the norm with a small epsilon floor. `ball` divides by the larger of one and the norm. The code clips matrix columns and treats each activation token as one vector along D. The initial tokens, residual outputs and pooled vector have unit norm for non-degenerate inputs.

## 3. Parallel sequence retrieval · equations 17–18 and Appendix A

`Block.look_up` takes its queries from the layer input. It projects queries per token, keys per event position and values per event position. Keys use the projected raw events. Values use unit-length events and column-clipped weights. The dot products are scaled by `sqrt(D)`, padding is masked, and an all-empty row has zero probability everywhere.

A token receives both the feature update and its own weighted event sum. For a target token `t` and channel `d`, the joint denominator is

```text
scale[b,t,d] = sqrt(max(1, sum_s W[d,s,t]^2 + sum_l A[b,t,l]^2))
```

Here `W` is the column-clipped global matrix in the normalized block. The code forms `ball((feature + A @ V) / scale)`. Section 5 inserts the nDAHM activation clip before this sum. The plain MixCross identity in Appendix A precedes that extra clip. [The factorization test](../tests/test_math.py) checks both values and derivatives of the plain identity against a materialized joint matrix. The normalized block has its own dense reference test.

## 4. Sharing within one request · equations 19–21

```mermaid
flowchart LR
  U["User tokens · B × 3"] --> US["Update user tokens"]
  UH["Clicked videos"] --> US
  U --> MEM["Per-layer user contribution, keys and values"]
  UH --> MEM
  MEM -->|owner index| IS["Update candidate tokens"]
  I["Item tokens · N × 2"] --> IS
  IH["Previous viewers"] --> IS
  US -->|owner index| P["Pool final tokens"]
  IS --> P
  P --> H["One tower per task"]
```

In `ui` the source-item to target-user entries are zeroed **before** column clipping. A user query sees only that user's video history. A candidate query sees both histories through one softmax. Both branches read inputs from the same layer. A candidate never reads another candidate's events or an already updated user token from the current layer.

Each layer computes three user local products per request, plus their contributions to two item tokens. It reuses these contributions and the projected user keys and values through `owner`. It still gathers user keys and values for candidate-specific attention. For C candidates in one request this changes the number of local token projections from `5C` to `3 + 2C`. That is an operation count for one substep. Wall time also depends on the gather, attention and other kernels.

## 5. Feed-forward path and optimization · equations 10–12

After each mix or feed-forward update, `residual` computes `unit((1-a) * x + a * update)` with independent learned `a = 0.05 + 0.95 * sigmoid(logit)`. The default `TokenFFN` uses token-specific column-clipped up, gate and down projections. Softplus parameterizes positive per-dimension scales shared across tokens. The gate includes the factor `sqrt(D)` before SiLU. The expansion is 2. With multiple experts, token/expert-specific scales and a shared MLP router combine all expert outputs before normalization.

After the final layer, mean pooling over five tokens and unit normalization feed separate MLP towers. [Training](../src/unimixer/engine.py) averages binary cross entropy over all candidates and tasks. Adam uses one learning rate for all parameters. The equal loss weights, gradient norm cap of 5, tower widths, initialization, CPU batch sizes and split strategy are project settings. The optimizer state is omitted from the prediction checkpoint. Retraining begins from the seed.

The implementation covers the three main paths. It omits the attention-modulated mixer from equations 13–16, the serial variant in Appendix B.4, distributed embedding storage and production serving infrastructure.
