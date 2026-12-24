---
layout: post
title: "Adding tensors to ClickHouse"
description: "A Tensor type, matmul and tensor_run in a fork of ClickHouse, and how to run a chain of tensor operations in one call."
date: 2026-12-23 10:00:00 -0800
tags: [clickhouse, sql, tensors]
mermaid: true
---

> **This doesn't run on a released ClickHouse.** You have to build the
> [`tensor-type` branch](https://github.com/knoguchi/ClickHouse/tree/tensor-type) of my fork. See
> [Building it](#building-it).

ClickHouse has no tensors. It can store a matrix as nested arrays, but it doesn't check the shape and can't
multiply matrices without a join. I added one type and two functions, enough to
[run a language model]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}). [Tensor Engine]({% post_url 2026-12-23-a-tensor-engine-for-databases %}) does the computation.

## The type

```
Tensor(T, [d1, d2, ..., dn])
Tensor(T)
```

`Tensor(T, [d1, ..., dn])` is a dense array with `n` dimensions. All values of the column have the same shape.

- `T` is the element type: `Float32` or `Float64`.
- `d1, ..., dn` is the shape: the size of each dimension. They are positive `UInt64` constants, written in the
  DDL as a part of the type. A vector has one dimension, and a matrix has two: rows and columns.
- `n` is from 1 to 32 for storage. `matmul` takes 1 or 2 dimensions, and `tensor_run` up to 8.
- A value takes `d1 × ... × dn × sizeof(T)` bytes in memory, at most 256 MiB.

`Tensor(T)` leaves the shape out of the type, so every value has its own.

- `T` is `Float32`, `Float64` or `UInt32`.
- A value is stored as `Tuple(shape Array(UInt64), data Array(T))`, with the elements in row-major order.

A `Tensor` is a column type like any other. A matrix is one value in one row:

```sql
SET allow_experimental_tensor_type = 1;

CREATE TABLE inference_data (id UInt64, features Tensor(Float32, [3]))
ENGINE = MergeTree ORDER BY id;

CREATE TABLE model (version UInt32, weights Tensor(Float32, [3, 2]))
ENGINE = MergeTree ORDER BY version;

INSERT INTO inference_data VALUES (1, [1, 2, 3]), (2, [1, 5, 0]);
INSERT INTO model VALUES (1, [[1, 0], [0, 1], [1, 1]]);
```

Values are written as nested arrays, and an `INSERT` with the wrong shape fails. An existing array column can
be converted:

```sql
ALTER TABLE t MODIFY COLUMN embedding Tensor(Float32, [768]);
```

A tensor can't be part of a sorting key.

## The functions

| function | arguments | result |
|---|---|---|
| `matmul(a, b)` | a vector or matrix, and a matrix, with fixed shapes | their product, a `Tensor` |
| `tensor_run(graph, 'table', inputs...)` | a chain of operations as text, the table with its constant tensors, and the inputs of each row | a tuple with one `Tensor` per output |

`matmul` is enough for a linear model:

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

`tensor_run` is for everything larger.

## Chaining tensor operations

You might expect to chain tensor operations as nested SQL functions:

```sql
SELECT softmax(matmul(features, weights) + bias) FROM ...  -- not possible yet
```

That reads well for three operations. A language model has thousands, written by a script, not by
someone typing SQL. So the chain is stored in two tables:

- **The graph** says what to compute. It's a DAG of operators, stored as one text in one row.
- **The weights** are the constant tensors of the graph, one row per tensor.

`tensor_run` reads both and hands them to Tensor Engine together with the rows of the query:

```mermaid
flowchart LR
    G[("graphs<br/>one text per graph")] --> T["tensor_run"]
    W[("weights<br/>one row per tensor")] --> T
    F[("features<br/>one row per item")] --> T
    T --> E["Tensor Engine<br/>runs the operators"]
    E --> R["one result per item"]

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class T,E compute
    class G,W,F,R io
```

A new graph is an `INSERT`, not new code. ClickHouse sees one function call, however long the chain is, and
the results between the operators never become ClickHouse columns.

Nested functions could be added on top: ClickHouse would turn the expression into the same kind of graph.

## Example: a linear classifier

This graph computes a score per class, turns the scores into probabilities, and picks the best class:

```
scores        = features × weights + bias
probabilities = softmax(scores)
class         = position of the largest score
```

It runs on the table `inference_data` from above, with 3 features per row, and has 2 classes.

The weights and the bias are rows of a table, each written as its shape and its elements:

```sql
CREATE TABLE classifier (position UInt32, tensor Tensor(Float32))
ENGINE = MergeTree ORDER BY position;

INSERT INTO classifier VALUES
    (0, ([3, 2], [1, 0, 0, 1, 1, 1])),  -- weights
    (1, ([2], [2, 0]));                 -- bias
```

The formulas become a graph, one operator per line. Every line makes a value, numbered from 0, and the
operators refer to their operands by these numbers:

```sql
CREATE TABLE graphs (name String, graph String)
ENGINE = MergeTree ORDER BY name;

INSERT INTO graphs VALUES ('classifier', 'tensor-graph 1
input Float32 shared fixed 3 2   # 0: weights
input Float32 shared fixed 2     # 1: bias
input Float32 per_row unknown    # 2: features
matmul 2 0                       # 3: features × weights
add 3 1                          # 4: scores = 3 + bias
softmax 4                        # 5: probabilities
top_k_indices 4 1                # 6: class, the top 1 of the scores
output 5 6');
```

`shared` inputs are the same for all rows and come from the `classifier` table. `per_row` inputs come from the
query. `tensor_run` puts it all together:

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

ClickHouse only reads the tables and passes the graph, the weights and the features on. `matmul`, `add`,
`softmax` and `top_k_indices` run in Tensor Engine.

## Example: a language model

[Granite]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}) works the same way, with 242 tensors of weights and a graph of 2,717 lines, or 52 KB.

The weights come from a [GGUF file](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF),
converted from 8-bit to `Float32`, one row per tensor. The graph isn't in that file: GGUF has the weights and
parameters such as the number of layers, but not the computation. A Python script of about 150 lines writes the
graph. It follows [llama.cpp](https://github.com/ggml-org/llama.cpp)'s implementation of Granite, rewritten by hand
with the 15 operators.

This is the normalization at the start of the first layer:

```
mul 253 253                       # the hidden state, squared
reduce_sum 258 1
scalar Float32 0.0009765625       # 1/1024, for the mean
mul 259 260
scalar Float32 9.999999974752427e-7
add 261 262
sqrt 263
reciprocal 264
mul 253 265
mul 266 3                         # times a weight
```

Attention, rotary embeddings, SiLU and the mixture of experts are built from the same operators.

One `tensor_run` makes one token. The KV cache is an argument and a result, so a recursive CTE can carry it. Shortened:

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

```mermaid
flowchart LR
    R["row of r<br/>tokens, cache"] --> T["tensor_run<br/>all 24 layers + output head"]
    W[("weights table")] -. "loaded once" .-> C["weight cache"]
    G[("graph")] --> T
    C --> T
    T --> N["next row of r<br/>1 token, longer cache"]
    N -->|"until 32 tokens<br/>or a stop token"| R

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class T,C compute
    class R,N,W,G io
```

The code is in the
[`tensor-run` branch of clickhouse-llm](https://github.com/knoguchi/clickhouse-llm/tree/tensor-run). Its
loader needs Parquet and RocksDB, which the small build below leaves out.

## The settings

`allow_experimental_tensor_type` turns all this on. The server setting `tensor_weight_cache_size` limits the
memory for the weights of `tensor_run`, which stay cached between queries. The cache key comes from the
checksums of the table's parts, so after a change the next query reads the new weights.

## Problems on the way

- **Constant folding.** ClickHouse runs functions of constants while planning, so `EXPLAIN` would have
  run the model. `tensor_run` opts out.
- **Mutations.** `ALTER TABLE ... UPDATE` runs in the background without your settings, and failed on
  the experimental type. Mutations now always allow it.
- **Views.** `CREATE VIEW` doesn't run subqueries, but `tensor_run` needs the graph to know its result
  type. In a view, the graph has to be a literal.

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

Next: [the library that does the math]({% post_url 2026-12-23-a-tensor-engine-for-databases %}).
