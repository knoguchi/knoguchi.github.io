---
layout: post
title: "Adding tensors to ClickHouse"
description: "A Tensor type, matmul and tensor_run in a fork of ClickHouse, and how to run a graph of tensor operations in one call."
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
| `tensor_run(graph, 'table', inputs...)` | a graph of operations as text, the table with its constant tensors, and the inputs of each row | a tuple with one `Tensor` per output |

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

## A graph of tensor operations

You might expect to combine tensor operations as nested SQL functions:

```sql
SELECT softmax(matmul(features, weights) + bias) FROM ...  -- not possible yet
```

That reads well for three operations. A language model has thousands, written by a script, not by
someone typing SQL, and many results are used more than once. So the operations are a graph, stored in
two tables:

- **The graph** says what to compute. It's a DAG of operators, stored as one text in one row.
- **The weights** are the constant tensors of the graph, one row per tensor.

For each row of the query, `tensor_run` sends the input tensors through the graph:

```mermaid
flowchart TB
    G[("table: graph")] -->|"which operations"| run
    W[("table: weights")] -->|"constant tensors"| run
    Q["row of the query"] -->|"input tensors"| run

    subgraph run["tensor_run, computed by Tensor Engine"]
        direction LR
        A["matmul"] -->|tensor| B["add"]
        B -->|tensor| C["softmax"]
        B -->|"the same tensor"| D["top_k_indices"]
    end

    run -->|"output tensors"| R["row of the result"]

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class A,B,C,D compute
    class G,W,Q,R io
```

A new graph is an `INSERT`, not new code. ClickHouse sees one function call, however large the graph is, and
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

The formulas become a graph:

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

### The graph format

A graph is written like LISP: `(operator operands... parameters...)`. It has three parts.

**Inputs** have a name, a type and a shape:

- **`shared`** is a constant tensor, the same for all rows. The first one is `position` 0 in the weights table, the
  second one is `position` 1, and so on.
- **`per_row`** is an argument of `tensor_run`, in the order of the arguments.
- `(3 2)` is the shape, here a 3 × 2 matrix. Without it, the shape comes from the data.

**`let*`** gives names to results, so that they can be used more than once. `softmax` and `top_k_indices` both use
`scores`, which is computed once. Each name can use the names before it.

**`output`** lists the results. Each one becomes an element of the result tuple.

For a row with the features `[1, 2, 3]`:

| expression | result |
|---|---|
| `(matmul features weights)` | `[4,5]` |
| `scores` = `(add ... bias)` | `[6,5]` |
| `(softmax scores)` | `[0.73,0.27]` |
| `(top_k_indices scores 1)` | `[0]` |

### Operators

`a`, `b` and `indices` are tensors: a name or another expression. The rest are plain numbers. Axes count from 0.

| expression | result |
|---|---|
| `(matmul a b)` | matrix product |
| `(add a b)` | `a + b`, element by element |
| `(mul a b)` | `a × b`, element by element |
| `(exp a)` | `e` to the power of each element |
| `(sqrt a)` | square root of each element |
| `(reciprocal a)` | `1 / a` for each element |
| `(softmax a)` | probabilities along the last axis |
| `(reduce_sum a axis)` | sum along an axis, whose size becomes 1 |
| `(concat a b axis)` | `a` and `b` joined along an axis |
| `(slice a axis start length)` | a part of an axis |
| `(reshape a sizes...)` | the same elements in another shape |
| `(transpose a axes...)` | the axes in another order |
| `(gather a indices axis)` | the positions of an axis that `indices` lists |
| `(top_k_values a k)` | the `k` largest elements along the last axis |
| `(top_k_indices a k)` | their positions |

`add` and `mul` also take a number: `(add scores 2.5)` adds 2.5 to every element. They repeat a dimension of size 1
to fit the other operand, like NumPy.

In `reshape`, `(size 0)` keeps the size of axis 0, and `_` is whatever is left.

### The query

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

[Granite]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}) works the same way, with 242 tensors of weights and a graph of 2,497 lines, or 106 KB.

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
