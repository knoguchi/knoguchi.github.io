---
layout: post
title: "Adding tensors to ClickHouse"
description: "How a SQL expression becomes a graph, how the graph fits in a table, and why EXPLAIN could end up running a language model."
date: 2026-12-23 10:00:00 -0800
tags: [clickhouse, sql, tensors]
mermaid: true
---

When I [added Qwen3 to ClickHouse]({% post_url 2026-12-08-qwen3-30b-in-one-clickhouse-select %}),
I put the number of layers, heads and experts in a row of the `models` table. The SQL still
had to say what to do with them. Qwen3 needed an extra normalization, so I added a `LEFT JOIN`.

This time I put the computation itself in a row. But what should a `Tensor` column do for
someone who just wants to multiply two matrices? If I was going to add tensors to ClickHouse,
I wanted an implementation I could submit upstream as a pull request. It had to make sense in an ordinary `SELECT`.

Here's a model small enough to do by hand.

> **This doesn't run on a released ClickHouse.** You have to build the
> [`tensor-type` branch](https://github.com/knoguchi/ClickHouse/tree/tensor-type) of my fork. See
> [Building it](#building-it).

## A matrix in one row

The model takes three numbers and gives a score to each of two classes. Its weights fit in a
3 × 2 matrix. With nested arrays I could accidentally leave a number out of the last row.
With `Tensor(Float32, [3, 2])` ClickHouse checks the shape on insert.

```sql
SET allow_experimental_tensor_type = 1;

CREATE TABLE inference_data (id UInt64, features Tensor(Float32, [3]))
ENGINE = MergeTree ORDER BY id;

CREATE TABLE model
(
    version UInt32,
    weights Tensor(Float32, [3, 2]),
    bias Tensor(Float32, [2])
)
ENGINE = MergeTree ORDER BY version;

INSERT INTO inference_data VALUES (1, [1, 2, 3]), (2, [1, 5, 0]);
INSERT INTO model VALUES (1, [[1, 0], [0, 1], [1, 1]], [2, 0]);
```

For the first row, the columns of the matrix pick out `1 + 3` and `2 + 3`.

```sql
SELECT id, matmul(features,
    (SELECT weights FROM model WHERE version = 1)) AS prediction
FROM inference_data
ORDER BY id;
```

```
┌─id─┬─prediction─┐
│  1 │ [4,5]      │
│  2 │ [1,5]      │
└────┴────────────┘
```

A wrong shape is a type error, found before any data is read:

```sql
SELECT matmul(features, [[1], [2]]::Tensor(Float32, [2, 1]))
FROM inference_data;
-- matmul of shapes [3] and [2, 1]  (ILLEGAL_TYPE_OF_ARGUMENT)
```

## Three operations, one graph

Add the bias `[2, 0]` to the first result, `[4, 5]`, and the scores become `[6, 5]`.
`softmax` turns those scores into probabilities.

```sql
WITH
    (SELECT weights FROM model WHERE version = 1) AS weights,
    (SELECT bias FROM model WHERE version = 1) AS bias
SELECT id, softmax(matmul(features, weights) + bias) AS probabilities
FROM inference_data
ORDER BY id;
```

```
┌─id─┬─probabilities──────────┐
│  1 │ [0.7310586,0.26894143] │
│  2 │ [0.11920292,0.880797]  │
└────┴────────────────────────┘
```

Where does ClickHouse put the column of `[4, 5]` and `[1, 5]` from the first query?
In this query it never makes that column. ClickHouse turns the expression into a graph.
[Tensor Engine]({% post_url 2026-12-23-a-tensor-engine-for-databases %}) runs the graph for a batch
of rows and writes just the probabilities back to ClickHouse.

## A graph of tensor operations

Now I want the winning class as well. Both outputs use the same scores. In the first SQL
implementation of Granite I went to some trouble to avoid referring to a CTE twice, because
ClickHouse would inline it twice. In a graph I can give the scores a name and use them twice.

With thousands of operations, writing one nested SQL expression would be awkward anyway.
I let `tensor_run` take the graph directly.

<figure class="tensor-figure classifier">
  <div>matmul([1, 2, 3], weights) + bias</div>
  <div class="scores">scores = <b>[6, 5]</b></div>
  <div class="branches">
    <div>softmax<span>[0.73, 0.27]</span><small>Probabilities</small></div>
    <div>top_k_indices<span>[0]</span><small>Winning class</small></div>
  </div>
  <figcaption>Tensor Engine computes the scores once and uses them twice.</figcaption>
</figure>

`tensor_run` takes the graph as text, the name of the weights table and the inputs for each row.
The weights and bias have different shapes, so I left the shape out of `Tensor(Float32)`.
Each value carries its own shape and a flat array of elements in row-major order.

```sql
CREATE TABLE classifier (position UInt32, tensor Tensor(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO classifier VALUES
    (0, ([3, 2], [1, 0, 0, 1, 1, 1])),  -- weights
    (1, ([2], [2, 0]));                 -- bias
```

I borrowed S-expressions from Lisp to describe the graph. Here is the entire computation in one `INSERT`.

```sql
CREATE TABLE graphs (name String, graph String)
ENGINE = MergeTree ORDER BY name;

INSERT INTO graphs VALUES ('classifier', '
(graph
  (shared weights Float32 (3 2))
  (shared bias Float32 (2))
  (per_row features Float32)
  (let* ((scores (add (matmul features weights) bias)))
    (output (softmax scores)
            (top_k_indices scores 1))))');
```

`shared` takes the weights and bias from positions 0 and 1 in declaration order. `per_row`
takes `features` from the query. `let*` computes `scores` once. The two expressions in `output`
become the two elements of a tuple. Classes are numbered from zero. ClickHouse arrays start at one, so `out.2.data[1]`
reads the first winning index, which can be zero.

```sql
WITH
    (SELECT graph FROM graphs WHERE name = 'classifier') AS graph,
    tensor_run(graph, 'classifier', features) AS out
SELECT id, out.1.data AS probabilities, out.2.data[1] AS class
FROM inference_data
ORDER BY id;
```

```
┌─id─┬─probabilities──────────┬─class─┐
│  1 │ [0.7310586,0.26894143] │     0 │
│  2 │ [0.11920292,0.880797]  │     1 │
└────┴────────────────────────┴───────┘
```

## From two classes to 49,155 tokens

Granite's last layer also picks a winner. It scores every token in the vocabulary.
The graph for the whole model takes **one row** of 2,497 lines, 106 KB. Its 242 weight tensors
take 242 rows.

Here's the `Float32` version from [the speed tests]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}#results).

The weights come from a [GGUF file](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF),
converted from 8-bit to `Float32`, one row per tensor. The graph isn't in that file: GGUF has the weights and
parameters such as the number of layers, but not the computation. A Python script of about 200 lines writes the
graph. It follows [llama.cpp](https://github.com/ggml-org/llama.cpp)'s implementation of Granite, rewritten by hand
with the 15 operators.

This is the normalization at the start of the first layer, and the first product of its attention:

```lisp
(t8 (mul t3 t3))                       ; t3 is the hidden state
(t9 (reduce_sum t8 1))
(t10 (mul t9 0.0009765625))            ; 1/1024, for the mean
(t11 (add t10 9.999999974752427e-07))
(t12 (sqrt t11))
(t13 (reciprocal t12))
(t14 (mul t3 t13))
(t15 (mul t14 blk.0.attn_norm.weight))
(t16 (matmul t15 blk.0.attn_q.weight))
```

Attention, rotary embeddings, SiLU and the mixture of experts are built from the same operators.

## One trip through the loop

| Granite | Pure SQL | With `tensor_run` |
|---|---|---|
| One step of the recursive CTE | One layer or the output head | All 24 layers and the output head |
| Steps per generated token | 25 | 1 |
| KV cache | Rows carried through each layer | One tensor carried to the next token |

In [the original loop]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}#the-loop-is-a-recursive-cte),
the recursive CTE had to ask which layer came next. Now it only has to ask whether to generate
another token.

```mermaid
flowchart TD
    P["prompt tokens<br/>empty KV cache"] --> S{"under 32 tokens<br/>and not end of text?"}
    S -->|"yes"| T["tensor_run<br/>all 24 layers + output head"]
    T --> N["emit one row<br/>next token + longer KV cache"]
    N --> S
    S -->|"no"| END["recursion ends"]

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class T,N compute
    class P,END io
```

The first call reads the whole prompt. Each later call gets one token and the cache returned
by the previous call. Here's the shortened query.

```sql
WITH RECURSIVE
(SELECT graph FROM graphs WHERE model = 'granite') AS g,
r AS
(
    SELECT 0 AS made, <tokens of the prompt> AS toks, 0 AS old,
           ([48, 8, 0, 64], [])::Tensor(Float32) AS cache
    UNION ALL
    SELECT made + 1, out.1.data, old + length(toks), out.2
    FROM
    (
        SELECT *, tensor_run(g, 'tensors_granite',
            <toks>, <cos>, <sin>, <mask>, <last>, cache) AS out
        FROM r
        WHERE made < 32 AND <the last token is not a stop token>
    )
)
SELECT groupArray(toks[1]) FROM r WHERE made > 0
```

There are two caches here. The KV cache grows as the answer gets longer and belongs to
this query. The weights can stay in memory across queries. `tensor_weight_cache_size` limits
that second cache. Its key includes the checksums of the table parts, so a change to the
weights takes effect on the next query.

[Qwen3 30B fit on a machine with 30 GB of RAM]({% post_url 2026-12-08-qwen3-30b-in-one-clickhouse-select %})
because the SQL query streamed the weights. The Granite speed tests here start with the weights
in memory. They tell us how fast that case is.

## Why EXPLAIN could run Granite

Try to explain a query that multiplies two constants and ClickHouse can do the multiplication
while planning. That's constant folding. Now put the graph, the name of the weights table
and a constant prompt in a call to `tensor_run`. As far as the planner is concerned, those
are constants too. Asking for the plan could run the model.

I disabled constant folding for `tensor_run`. The planner still needs to know how many
outputs the graph has and their types. That matters for views. `CREATE VIEW` doesn't run
subqueries, so in a view the graph has to be a literal.

## Building it

You need a Rust toolchain and what ClickHouse's
[build instructions](https://clickhouse.com/docs/development/build) ask for. Most optional libraries can
stay off:

```bash
git clone --branch tensor-type https://github.com/knoguchi/ClickHouse
cd ClickHouse
git submodule update --init --jobs 8
cmake -S . -B build -G Ninja \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DENABLE_LIBRARIES=OFF -DENABLE_RUST=ON -DENABLE_TENSOR_ENGINE=ON
ninja -C build clickhouse
build/programs/clickhouse local --path /tmp/tensors \
    --allow_experimental_tensor_type 1
```

This build is enough for the classifier. To run Granite with the
[`tensor-run` branch of clickhouse-llm](https://github.com/knoguchi/clickhouse-llm/tree/tensor-run),
also enable Parquet and RocksDB in ClickHouse. The initial `clickhouse-llm load` reads Parquet
files, and the `models` table uses `EmbeddedRocksDB`. The separate `load-tensors` command reads
the weights in `RowBinary` format and the graph as `RawBLOB`.

## Conclusion

I started with a fairly small change to the schema. A matrix that used to take a whole
table could now fit in one column of one row.

Then the computation fit in a row too. The little classifier and Granite both run with
`tensor_run`. For the classifier I wrote the graph by hand. For Granite I had Python
write 2,497 lines of it. Either way, ClickHouse sees one function call.

The loop is still SQL. It got simpler because the only question left for the recursive
CTE is whether to make another token.

Next I had to decide [what the database should do and what to leave to the library]({% post_url 2026-12-23-a-tensor-engine-for-databases %}).
