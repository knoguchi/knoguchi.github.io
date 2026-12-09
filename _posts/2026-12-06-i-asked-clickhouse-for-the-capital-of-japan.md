---
layout: post
title: "I asked ClickHouse for the capital of Japan"
description: "A 1.3-billion-parameter LLM running inside one ClickHouse SELECT, with weights as tables, attention as a join and generation as a recursive CTE."
date: 2026-12-06
tags: [clickhouse, sql, llm]
math: true
mermaid: true
---

> **Update:** The repo is now [knoguchi/clickhouse-llm](https://github.com/knoguchi/clickhouse-llm),
> with multi-model support, Qwen3 30B-A3B, and the tokenizer in SQL instead of llama-server. See
> [the follow-up]({% post_url 2026-12-08-qwen3-30b-in-one-clickhouse-select %}).

![clickhouse-client running SELECT queryLLM('granite', 'What is the capital of Japan?'). Result: The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok. 1 row in set. Elapsed: 111.259 sec. Processed 32.65 million rows, 101.12 GB (293.47 thousand rows/s., 908.83 MB/s.) Peak memory usage: 172.12 MiB.]({{ "/assets/images/queryllm-terminal.png" | relative_url }})

There is no `countries` table. The answer was written by a large language model (LLM) running
entirely inside that one `SELECT`. The model's parameters, about 1.3 billion numbers, are stored in
ordinary tables, and the computation that turns the question into an answer is SQL. ClickHouse
does not send the question to a separate model server.

On my laptop it takes 1 minute 51 seconds. llama.cpp gives the same answer word for word in 0.15
seconds, about 750 times faster.

* TOC
{:toc}

## What an LLM is made of

A language model reads and writes *tokens*, which are pieces of text, usually a word or part of a
word. The model has a fixed vocabulary of tokens, each with an id. It generates text one token at a
time. Given the tokens so far, it computes a score (*logits*) for every token in the
vocabulary, picks the highest-scoring token, appends it, and repeats. Because it always picks the
highest score, the same prompt always gives the same answer, and that is what lets the SQL version
be compared with llama.cpp word for word.

Computing the scores for one position goes like this:

1. Look up the token's *embedding*, a vector of floats stored for each token id. This vector
   is the token's *hidden state*, the working value that the next steps update.
2. Pass the hidden state through a stack of *layers*. Each layer has two parts, and each part adds its
   result to the hidden state.
   - *Attention* mixes in information from the earlier tokens. It reads two vectors, a key and a
     value, saved for every earlier token. That saved data is the *KV cache*. Attention by itself
     ignores word order, so the model rotates the vectors it compares by an angle that depends on
     each token's position. This is called *RoPE*.
   - The *feed-forward network* (FFN) transforms each token's vector on its own.
3. Take a dot product of the final hidden state with one vector per vocabulary token. These
   vectors are the *output layer*. That gives one score per token, and the highest-scoring token comes next.

The numbers these steps use are the model's *weights*, or parameters. They are the embeddings, the
matrices inside attention and the FFN, and the output layer. They are learned in training and stay
fixed afterwards.

In a *mixture-of-experts* (MoE) model, each layer's FFN is split into smaller networks called
*experts*, and a small *router* picks a few of them for each token. Only the chosen experts run, so
most of the weights go unused for any one token.

## The model as SQL

Almost every step above is a lookup by id, a dot product of a vector with each row of a matrix, or
a weighted sum. Weights fit in tables of vectors keyed by id, and those operations can be written as
a query plan. The database is ClickHouse, a columnar database that has `dotProduct`, array
functions and recursive CTEs. Each part of the model becomes this:

| LLM | SQL |
|---|---|
| weights | ordinary tables, one vector per row |
| embedding lookup | a join with the table of embeddings |
| FFN | one row per neuron, summed with `GROUP BY` |
| choosing experts | a join with the router's weights and `LIMIT 8 BY` |
| skipping the unused experts | data skipping on the primary key |
| attention | a self-join on the KV cache, with the mask in the `ON` clause |
| output layer | `dotProduct` with each row of the output layer, then `argMax` |
| the generation loop | a recursive CTE |
| text to tokens and back | executable UDFs that call llama-server |
| a chat API | an HTTP handler that runs one `SELECT` |

Put together, the query looks like this. The sections below go through the parts one by one.

```mermaid
flowchart TD
    Q["SELECT queryLLM(...)<br/>or POST /v1/chat/completions"]
    LS["llama-server<br/>text ↔ tokens only"]

    subgraph CH["ClickHouse: one SELECT"]
        T["question → tokens<br/>llm_chat + llm_tokenize (executable UDFs)"]
        subgraph R["WITH RECURSIVE r: one step per iteration"]
            E["look up each token's vector"]
            L["one layer per step<br/>attention over earlier tokens<br/>then the chosen experts"]
            H["score every vocabulary token<br/>pick the best"]
        end
        W[("weight tables")]
        D["tokens → text<br/>llm_detokenize (executable UDF)"]
    end

    Q --> T --> E --> L --> H
    H -->|"next token"| E
    H -->|"token limit or end of text"| D
    D --> A["The capital of Japan is Tokyo. ..."]
    W -.-|"read by every step"| R
    T -.- LS
    D -.- LS

    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    classDef udf fill:#fff3e0,stroke:#fb8c00,color:#e65100
    classDef ext fill:#ffe0b2,stroke:#e65100,color:#bf360c,stroke-dasharray:4 3
    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef data fill:#fff59d,stroke:#f9a825,color:#5d4037
    class Q,A io
    class T,D udf
    class LS ext
    class E,L,H compute
    class W data
    style CH fill:#fffde7,stroke:#fbc02d,stroke-width:2px
    style R fill:#f3f8ff,stroke:#64b5f6,stroke-width:2px
```

## Weights are tables

The model is IBM's Granite 3.1 1B-A400M, which is small enough to iterate on. It has a vocabulary of
49,155 tokens, a hidden state of 1,024 floats and 24 layers. Each layer has 32 experts, and the
router picks 8 of them for each token. "1B-A400M" means about 1.3 billion parameters in total, of
which about 400 million are active for any one token.

The model file is in GGUF, llama.cpp's format, and is 1.3 GB because it stores each weight in
about 8 bits instead of 32, which is called *quantization*. Converted back to 32-bit floats, one vector per
row, it becomes:

| table | rows | what it is |
|---|---:|---|
| `vocab` | 49,155 | one embedding vector per token |
| `weights` | 73,728 | attention's matrices, one row per output dimension, per layer |
| `router` | 768 | per layer, one key vector per expert (24 layers × 32 experts) |
| `ffn_neurons` | 393,216 | every neuron of the feed-forward network (FFN) as one row of `(gate, up, value)` |
| `unembed` | 49,155 | the output layer |
| `vectors` | 49 | scale factors for normalizing the hidden state |

That's 3.7 GB on disk, nearly three times the GGUF file, because every weight is stored as a
32-bit float.

Most of the model's parameters are in the FFN, and they all go into `ffn_neurons`. The FFN's input is a token's hidden state `h`, 1,024 floats, rescaled to a steady size first. Its output is
another 1,024-float vector, which is added to the hidden state.

The FFN is made of neurons, 16,384 per layer in Granite (512 in each of 32 experts). Each neuron
is one row of `ffn_neurons` with three vectors of 1,024 floats, called `gate`, `up` and `value`.

```sql
CREATE TABLE ffn_neurons
(
    model     LowCardinality(String),
    layer     Int32,
    expert    UInt16,
    neuron_id UInt32,
    gate      Array(Float32),
    up        Array(Float32),
    value     Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, layer, expert, neuron_id)
SETTINGS index_granularity = 32, index_granularity_bytes = 0;
```

`model` lets several models share the table, and `expert` is 0 for a dense model. The `ORDER BY`
and `SETTINGS` lines matter for mixture of experts, below.

## The FFN is a GROUP BY

For one token, each neuron does three things:

1. It compares the hidden state with its two keys, `gate` and `up`, using dot products. Each dot
   product gives one number, $$g = \mathrm{gate} \cdot h$$ and $$u = \mathrm{up} \cdot h$$.
2. It turns them into one weight, $$c = \mathrm{silu}(g) \times u$$. silu (Sigmoid Linear Unit)
   works like a smooth switch. It gives about 0 when $$g$$ is negative and about $$g$$ when $$g$$
   is positive, so a neuron whose `gate` doesn't match the hidden state contributes almost nothing.
3. It contributes its `value` vector multiplied by $$c$$.

The FFN's output is the sum over all neurons $$i$$.

$$
\mathrm{out} = \sum_i \mathrm{silu}(\mathrm{gate}_i \cdot h)\,(\mathrm{up}_i \cdot h)\;\mathrm{value}_i
$$

With one row per neuron, that sum is a `GROUP BY`. Granite routes each token to some of its
neurons, which the next section covers, so the simplest case to show first is a *dense* model, where
every neuron runs for every token. Qwen2.5-0.5B, a small model from Alibaba, is one. With `hidden`
holding one row per token `t` and its normalized hidden state `h`, the FFN of layer 3 is:

```sql
CREATE FUNCTION silu AS (x) -> x / (1 + exp(-x));

SELECT t, sumForEach(arrayMap(x -> x * c, value)) AS out
FROM (
    SELECT q.t AS t, n.value AS value,
           silu(dotProduct(n.gate, q.h)) * dotProduct(n.up, q.h) AS c
    FROM hidden AS q
    CROSS JOIN (SELECT gate, up, value FROM ffn_neurons WHERE layer = 3) AS n
)
GROUP BY t
```

Each joined row is one neuron applied to one token, and `c` is its weight from step 2. `silu` is
a SQL function defined in the first line. The generated query writes the expression inline.
`GROUP BY t` does the sum. `sumForEach` adds up the
weighted `value` vectors element by element, giving one output vector per token.

## Mixture of experts is a JOIN

In SQL, choosing a token's experts is a join with the router table. The input is a CTE called `h2`,
with one row per token position `t` and the hidden state going into the FFN in a column `h`. The
router gives each expert a score for each token, the same kind of dot product as before. Each routed
row carries its token's `h` along, so the expert step can use it.

```sql
-- filters on model and layer are left out
-- pick the 8 best experts for each token
ff_routed AS (
    SELECT q.t AS t, q.h AS h, r.expert AS expert, dotProduct(r.key, q.h) AS logit
    FROM h2 AS q CROSS JOIN router AS r
    ORDER BY t, logit DESC
    LIMIT 8 BY t
),
-- ff_weighted (omitted): ff_routed plus a mixing weight w per expert,
-- the softmax of the 8 logits (a window function)

-- run only those experts' neurons, and sum their outputs per token
SELECT t, sumForEach(arrayMap(x -> x * c, value)) AS out
FROM (
    SELECT wt.t AS t, n.value AS value,
           wt.w * silu(dotProduct(n.gate, wt.h)) * dotProduct(n.up, wt.h) AS c
    FROM ffn_neurons AS n
    INNER JOIN ff_weighted AS wt ON wt.expert = n.expert
)
GROUP BY t
```

`LIMIT 8 BY t` is a ClickHouse extension that keeps the first 8 rows for each `t`. Here those are
the 8 highest-scoring experts for each token. The omitted `ff_weighted` turns the 8 scores into
mixing weights `w` with *softmax*. Softmax takes $$e^{\mathrm{score}}$$ for each score and divides
by their total, so the weights are positive, add up to 1, and a higher score gets a larger share. The join with
`ffn_neurons` sends each token to its experts, and the rest is the dense query from above, with each
term also multiplied by its expert's weight `w`.

The join only reads the experts the router picked. `ffn_neurons` is sorted by
`(model, layer, expert, neuron_id)`, so each expert is a contiguous run of 512 rows. ClickHouse builds a
join's hash table from the right side, here the 8 routed experts, and uses it to skip the parts of
the left side that can't match. For one token, a layer reads 4,321 of its 16,384 neuron rows. The
ideal is 4,096.

How close it gets depends on ClickHouse's *granules*, the blocks of rows it reads or skips as a
unit. The table uses 32-row granules (`index_granularity = 32`), which divide an expert evenly.
By default ClickHouse also limits a granule by size in bytes with `index_granularity_bytes`, which
is turned off here. Since each neuron row holds three 1,024-float arrays, a default granule would be around
800 rows and would cross expert boundaries, so reading one routed expert would also read part of
its neighbor.

So computing only the selected experts needs no special code. It is ordinary data skipping on the
primary key, and the granule size decides how precisely it skips.

## Attention Is `ALL` You `JOIN`

Attention is the step where a token takes in information from the tokens before it. From its
hidden state, each token computes three vectors, each by multiplying with a weight matrix (a join
with `weights`):

- a query $$q$$, what this token is looking for,
- a key $$k$$, what this token can be matched on,
- a value $$v$$, what this token passes on when it is matched.

For the token at position $$i$$, attention does three things:

1. It scores every position $$j \le i$$, itself included, with a dot product of its query and that
   position's key, $$s_{ij} = \alpha\, q_i \cdot k_j$$. A higher score means a better match. Later
   positions are left out, because during generation they don't exist yet. This restriction is
   the *causal mask*.
2. It turns the scores into weights with softmax, the same as for the experts above.
3. It returns the weighted average of the values $$v_j$$.

As one formula:

$$
\mathrm{out}_i = \sum_{j \le i} \frac{e^{s_{ij}}}{\sum_{l \le i} e^{s_{il}}}\, v_j,
\qquad s_{ij} = \alpha\, q_i \cdot k_j
$$

The model does this 16 times side by side, each time with its own 64-float slice of $$q$$. Each of
these is called a head. Granite has only 8 slices of $$k$$ and $$v$$, so each one is shared by two
heads (grouped-query attention).

Here the KV cache is a set of rows, one per (layer, position), with the key and value vectors.

$$\alpha$$ scales the scores. Many models use $$1/\sqrt{64} = 0.125$$ for 64-float heads, but
Granite sets its own value, $$1/64$$, which is the `0.015625` below. In SQL, the sum over
$$j \le i$$ is a self-join on the KV cache with an inequality in the `ON` clause. The two inputs are:

- `att_qh`, with one row per token `t` and attention head `h` (Granite has 16), holding the token's
  position `pos` and that head's query vector `qv`, 64 floats. It's computed from the
  normalized hidden state. A join with the `attn_q` rows of `weights` multiplies it by the query
  weights, then it is rotated with RoPE and split into the 16 heads.
- `kv`, the KV cache, with one row per position `pos`, holding the keys `k` and values `v` of all
  8 KV heads side by side (8 × 64 floats each). Keys come from the normalized input the same way, with the `attn_k`
  weights and RoPE. Values use the `attn_v` weights and are not rotated. `arraySlice` cuts out the
  64 floats for one head.

```sql
SELECT qh.t, qh.h,
       dotProduct(qh.qv, arraySlice(kv.k, intDiv(qh.h, 2) * 64 + 1, 64)) * 0.015625 AS score,
       arraySlice(kv.v, intDiv(qh.h, 2) * 64 + 1, 64) AS vv
FROM att_qh AS qh
ALL INNER JOIN kv ON kv.pos <= qh.pos
```

- `ON kv.pos <= qh.pos` is the causal mask. Inference engines usually compute every score and
  then overwrite the masked ones with `-inf`, so that they get zero weight. Here the masked pairs
  are never joined.
- `ALL` is the join strictness. It is the default, so the word is optional. ClickHouse also has
  `ANY JOIN`, which keeps a single matching row per query, but attention needs every matching key.
- Without the mask, every query is paired with every key, which is a cartesian product. The mask
  reduces it to a triangle, which still grows with the square of the sequence length. This is why
  attention gets expensive for long texts, and here that cost shows up as the size of a join.
- `intDiv(qh.h, 2)` is grouped-query attention. The 16 query heads share 8 KV heads, two per KV
  head.
- Softmax is a window function, `exp(score - max(score) OVER (PARTITION BY t, h))`, and then a
  `GROUP BY` divides by the sum. Subtracting the maximum doesn't change the result. It keeps
  `exp` from overflowing.

This join states the definition of attention directly. The query that runs computes the
same sum with a window instead of a join, because the window plans much faster inside the
recursion. The optimization section below shows it.

RoPE, the normalization, and adding each part's result to the hidden state are `arrayMap`
expressions.

## The loop is a recursive CTE

A model runs 24 layers, then the output head, then picks a token, and repeats. Generation is a
loop. SQL has no loop statement, but it has `WITH RECURSIVE`:

```sql
WITH RECURSIVE r AS (
    <the prompt's embeddings>
    UNION ALL
    <one step: carry the KV cache, run a layer, or run the output head>
)
SELECT ... FROM r WHERE kind = 'tok'
```

Generation becomes a state machine, and `r` holds the state as rows of three kinds. `x` rows are
the hidden state about to enter a layer, `kv` rows are the KV cache, and `tok` rows are a chosen
token with its logits. Each iteration of the recursive part runs one step. If the `x` rows are
below layer 24, it runs that layer and emits the next layer's `x` rows plus this layer's `kv` rows.
If they've reached the top, it runs the output head, emits a `tok` row, and turns the chosen token's
embedding into a new `x` row at layer 0. Each token takes 25 iterations.

```mermaid
flowchart TD
    P["prompt embeddings<br/>x rows at layer 0"] --> S{"x rows below<br/>layer 24?"}
    S -->|"yes"| LY["run that layer<br/>emit x rows for the next layer<br/>+ this layer's kv rows"]
    LY --> S
    S -->|"no"| HD["output head<br/>emit a tok row"]
    HD -->|"under 32 tokens and<br/>not end of text"| NE["embed the chosen token<br/>new x row at layer 0"]
    NE --> S
    HD -->|"otherwise<br/>no new x row"| END["recursion ends"]

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class LY,HD,NE compute
    class P,END io
```

The first pass is different from the rest. The prompt, 50 tokens for this question, is known in
advance, so its tokens go through the 24 layers together, one `x` row per token, and fill the KV
cache. This is the *prompt step*. After that, each pass has a single `x` row, the token chosen last,
and reuses the cache. These are *decode steps*. The whole question takes about 825 iterations.

Each iteration only sees the rows from the previous iteration, so the KV cache gets carried
forward as rows every time. When the output head stops emitting a new `x` row, at the token limit
or at the end-of-text token, the next iteration has nothing to do and the recursion ends. The
result is about 150 lines and 9 KB of SQL, with no `INSERT`, no temporary table and nothing
written anywhere. It's a pure function of the prompt and the weight tables.

Two ClickHouse behaviors mattered here.

A scalar subquery on the recursive CTE returns NULL inside the
recursion, and it doesn't raise an error. So the current layer can't be read with
`(SELECT layer FROM r)`. An `IN` subquery works, and it still uses the primary key, so
`layer IN (SELECT layer FROM r WHERE ...)` reads only that layer's weights.

A join with an empty right side doesn't read its left side. Every iteration
has three branches (carry, layer, head), and only one of them has input. ClickHouse builds a join's
hash table from the right side first, and if that comes out empty, it never reads the left side. So
the big weight table goes on the left, and an idle branch costs almost nothing.

## Optimizing the recursive query

Written the straightforward way, with some CTEs read more than once, the query took 5 minutes 3
seconds for the question above. Almost all of that time went into planning the query, not into
computing it.

A recursive CTE analyzes and plans its step again on every iteration, and this query runs about 825
of them. So the planner runs inside the generation loop. `EXPLAIN` on the whole query doesn't show
this, because the recursive part is a single `ReadFromRecursiveCTEStep` node. So I pulled one step
out and ran it on a real state. Of its 0.43 seconds, 0.40 went into planning, and only 0.03 into the
dot products and everything else.

The plan was large because ClickHouse inlines a CTE at every reference instead of computing it once,
so a CTE read twice puts its whole subtree into the plan twice. In that step, the hidden state after
attention was read twice, once to normalize it for the FFN and once to add the FFN's result to it.
`h2` was also read twice, once by the router and once by the experts. Each repeat copied everything
below it, and the step planned attention three times and the normalization before attention eleven
times.

The fix is to read every CTE in the step exactly once. The step becomes a single chain, where each
CTE feeds the next and nothing refers back.

- Columns that later CTEs need, such as the hidden state and the new keys and values, ride along the
  chain instead of being joined back in. The last CTE emits both the KV row and the next layer's
  row with `ARRAY JOIN ['kv', 'x']`. `ARRAY JOIN` is ClickHouse's way of turning one row into one
  row per array element, like `UNNEST` in Postgres.
- The query, key and value projections are one join over `weights`. `groupArrayIf` then collects
  the results into three arrays, one per projection, the way `array_agg(...) FILTER (WHERE ...)`
  would in Postgres.
- Attention is a running window over the cached and new keys,
  `groupArray(k) OVER (ORDER BY pos ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`. Each
  token's row then holds every key and value it may attend to, and the softmax and the weighted
  sum are array expressions on that row. The window frame is the causal mask.

One more rule is about memory rather than planning. The array expressions pass the big arrays to
their lambdas as arguments and never capture them. ClickHouse evaluates a lambda by copying each
column it captures once per element it maps over, so a captured array of every earlier value vector
would be copied for every output dimension.

Planning one step dropped from 0.40 to 0.03 seconds, and the whole question became 2.7× faster.

| | step with repeated CTEs | single chain |
|---|---:|---:|
| planning one step | 0.40 s | 0.03 s |
| one decode step | 0.43 s | 0.14 s |
| rows read per decode step | 114,000 | 18,000 |
| the question above | 5 min 3 s | 1 min 51 s |
| rows processed, whole question | 184.8 million | 32.65 million |
| bytes processed, whole question | 438.5 GB | 101.1 GB |
| peak memory | 1.83 GiB | 172 MiB |

Both versions give the same tokens.

## Making it a function

A recursive CTE can be wrapped in a SQL function, as long as the arguments are constants.

```sql
CREATE FUNCTION llm_generate AS (llm_model_, llm_prompt_, llm_max_tokens_) -> (
    WITH RECURSIVE r AS (...) SELECT ... FROM r ...
);

CREATE FUNCTION queryLLM AS (llm_model_, llm_question_) ->
    llm_detokenize(llm_model_, llm_generate(llm_model_, llm_chat(llm_model_, llm_question_), 32));
```

Turning text into tokens and back is the one part that isn't SQL. `llm_chat`, `llm_tokenize` and
`llm_detokenize` are executable UDFs, small scripts that ClickHouse starts itself. They ask
llama-server to put the question into the model's chat format and to run the tokenizer. Every model family has its own tokenizer, and reimplementing them all would be a project
of its own. Everything between the tokens is SQL.

The parameter names have a prefix because SQL function parameters are substituted syntactically.
A parameter named `model` would also replace the `model` column in `WHERE model = 'granite'`, deep
inside the recursive CTE.

## An OpenAI-compatible API

ClickHouse's HTTP server can map a URL to a predefined query in the server configuration.

```xml
<clickhouse>
  <http_handlers>
    <rule>
      <url>/v1/chat/completions</url>
      <methods>POST</methods>
      <handler>
        <type>predefined_query_handler</type>
        <query>WITH ... SELECT ... FORMAT RawBLOB</query>
        <content_type>application/json; charset=utf-8</content_type>
      </handler>
    </rule>
    <defaults/>
  </http_handlers>
</clickhouse>
```

`<defaults/>` keeps ClickHouse's ordinary HTTP interface working next to the new route. The
handler is a `SELECT` used as a template. The request body arrives as a query parameter,
`{_request_body:String}`, and whatever the query outputs is the response. So the whole endpoint is
one `SELECT` that reads the JSON, generates, and writes JSON back.

```sql
WITH
    JSONExtractString({_request_body:String}, 'model') AS req_model,
    JSONExtractUInt({_request_body:String}, 'max_tokens') AS req_max,
    JSONExtractRaw({_request_body:String}, 'messages') AS req_messages,
    llm_apply_template(req_model, req_messages) AS req_prompt
SELECT concat(
    '{"object":"chat.completion","model":', toJSONString(req_model),
    ',"choices":[{"index":0,"message":{"role":"assistant","content":',
    toJSONString(llm_detokenize(req_model, toks)), '}, ...}]}')
FROM (SELECT llm_generate(req_model, req_prompt, req_max) AS toks)
FORMAT RawBLOB
```

- `FORMAT RawBLOB` writes the string as it is, with no column header or row separator, so the
  result of `concat` is the response body.
- The request's fields are `WITH` aliases, not columns of a subquery. That keeps them constant
  expressions, and the recursive CTE inside `llm_generate` only accepts constants, the same rule as for the SQL function above.
- `llm_apply_template` is one more executable UDF. It has llama-server apply the chat template to
  the `messages` array.
- The real query also fills in `id`, `created`, `finish_reason` and `usage`. `finish_reason` is
  `stop` at the end of text and `length` at the token limit.

Here is a request and its response.

```bash
curl -s http://127.0.0.1:18123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "granite", "messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32}'
```

```json
{
  "id": "chatcmpl-98332532edf6447dae3c444b4abb921a",
  "object": "chat.completion",
  "model": "granite",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok"},
    "finish_reason": "length"
  }],
  "usage": {"prompt_tokens": 50, "completion_tokens": 32, "total_tokens": 82}
}
```

That took 1 minute 49 seconds. `"stream": true`, which normally sends the answer a few words at a
time, returns an error. The answer is the result of one `SELECT`, so there is nothing to send
halfway through.

## What didn't work

- I tried writing the 24 layers as 24 CTEs in one `WITH`, without recursion. A CTE is inlined at
  every reference, and each layer reads its input twice, once to normalize it and again to add the
  layer's results to it, so the work at least doubles with every layer. With 24 layers it never finished.
- ClickHouse 26.11 has materialized CTEs, `WITH name AS MATERIALIZED (...)`, behind the
  setting `enable_materialized_cte = 1`. A materialized CTE is computed once and its result is reused,
  which would avoid the inlining. On a standalone step it made decoding 1.75× faster, but ClickHouse
  refuses it inside a recursive CTE, because a materialized CTE can't read the recursive table.
- The first single-chain version captured the array of every earlier value vector in a lambda over
  the 64 output dimensions, and the prompt step peaked at 6 GiB. Passing the array as an argument
  and summing with `arrayReduce('sumForEach', ...)` brought that step down to 140 MiB and halved its
  time.
- I wrote the output head as a `CROSS JOIN` with the output table. Every layer step then read the
  whole 49,155-row table, even though the head had no rows to apply it to. Swapping the sides
  didn't help, and neither did a guard like `24 IN (SELECT layer FROM r ...)` on the output table.
  An `INNER JOIN` on a constant key, with the output table on the left, does skip it.
- Fixing that didn't make things much faster. The wasted read was about 190 MiB per step, half of
  what a step read, and removing it saved 15 milliseconds. The weights were already in memory, and
  the time went into planning, not reading.
- For a dense model, I tried computing only the neurons with the largest `gate · h`, like a sparse index
  lookup. On Qwen2.5-0.5B, the output fell apart even with 42% of the neurons kept. I haven't found
  out why yet.

## Why it is 750× slower

The SQL computes the same values as llama.cpp, with a different data layout. llama.cpp keeps each
weight as an 8-bit integer, in blocks of 32 that share one scale, and multiplies them with CPU
instructions made for that. It reads about one byte per weight.

ClickHouse has no column type for "32 integers sharing a scale", so I converted every weight to
Float32. That is four bytes instead of one, decompressed into arrays on each of the 825 iterations,
and the query plan is built again on each iteration as well. Storing the 8-bit blocks as an
`Array(Int8)` column plus a column of block scales, and doing the per-block integer dot products in
SQL, would close part of that gap.

## Conclusion

A language model with 1.3 billion parameters can run inside one ClickHouse `SELECT`. The weights are
ordinary tables. Each part of the model is a join, an aggregation or a window function, and the
generation loop is a recursive CTE. The answer matches llama.cpp token for token, with logits within
1e-4.

It is not practical. The same answer takes 1 minute 51 seconds instead of 0.15 seconds, for the
reasons in the previous section.

The SQL version is written differently from an inference engine. llama.cpp allocates buffers and
runs its operations in a fixed order. The SQL version only states what each value is, and ClickHouse
decides how to compute it.

ClickHouse is also a distributed database. Large models are often split across machines, by layer
or by expert, when they don't fit on one. Weight tables could be sharded the same way, and the same
query could run across a cluster, so that splitting a model would become ordinary sharding. Those
are the next experiments.

The schema, the loader and the steps to run the query yourself are in
[knoguchi/clickhouse-llm](https://github.com/knoguchi/clickhouse-llm).
