---
layout: post
title: "A tensor engine for databases"
description: "A tensor library in Rust that runs inside a database: its graph language, its API, its crates, and why it exists."
date: 2026-12-23 11:00:00 -0800
tags: [rust, databases, tensors]
mermaid: true
---

[Tensor Engine](https://github.com/knoguchi/tensor-engine) is a Rust library that multiplies matrices and runs
models inside a database. I wrote it to
[run a language model in ClickHouse]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}), but it knows nothing about ClickHouse, SQL or tables. Any database
that can call C can use it.

## The graph language

A computation is a graph of operators, written like LISP. This is a linear classifier:

```lisp
(graph
  (shared weights Float32 (3 2))
  (shared bias Float32 (2))
  (per_row features Float32)
  (let* ((scores (add (matmul features weights) bias)))
    (output (softmax scores)
            (top_k_indices scores 1))))
```

- **`shared`** and **`per_row`** declare the inputs, with a name, a type and a shape. A `shared` tensor is the same for
  all rows, like the weights of a model. A `per_row` tensor is different in each row. `(3 2)` is a 3 × 2 matrix.
  Without a shape, it comes from the data.
- **`let*`** gives names to results, so that they can be used more than once. `softmax` and `top_k_indices` both use
  `scores`, which is computed once. Each name can use the names before it.
- **`output`** lists the results.

For the features `[1, 2, 3]`, the weights `[[1, 0], [0, 1], [1, 1]]` and the bias `[2, 0]`:

| expression | result |
|---|---|
| `(matmul features weights)` | `[4, 5]` |
| `scores` = `(add ... bias)` | `[6, 5]` |
| `(softmax scores)` | `[0.73, 0.27]` |
| `(top_k_indices scores 1)` | `[0]` |

### Operators

There are 15 operators. `a`, `b` and `indices` are tensors: a name or another expression. The rest are plain numbers. Axes count from 0.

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

## The API

A database calls the engine through a C API. It can multiply directly, or run a model, which is a graph in this
language:

| function | what it does |
|---|---|
| `te_matmul_resolve` | returns the type and size of a product |
| `te_matmul` | multiplies |
| `te_model_load` | prepares a graph, with weights that stay in the database's memory |
| `te_model_resolve` | returns the types and sizes of the outputs |
| `te_model_execute` | runs the model |
| `te_model_release` | frees the model |

The database passes many rows in one call, so 100,000 vectors times one matrix is a single large
multiplication. A call has three steps:

1. The database asks for the type and size of the result (`resolve`).
2. The database allocates the memory.
3. The engine computes the result into it (`execute`).

The query planner uses step 1 alone, so a wrong shape fails before the query starts.

A call keeps no state, because a database may run a function on any thread, in any order, or twice. The KV
cache of a language model is an input and an output:

```
(result, new state) = run(model, input, old state)
```

## How ClickHouse calls it

ClickHouse got a [`Tensor` type and two functions]({% post_url 2026-12-23-adding-tensors-to-clickhouse %}). The type stores the data, and the functions call
the C API, first while planning the query and then
while running it:

| in SQL | when | in Tensor Engine |
|---|---|---|
| a `Tensor` column | | `te_batch`: element type, shape, and a pointer to the rows |
| `matmul` | planning the query | `te_matmul_resolve` returns the type of the result |
| | running it | `te_matmul` |
| `tensor_run` | planning the query | `te_model_load` reads the graph |
| | running it | `te_model_resolve` returns the shapes, `te_model_execute` computes |

Only `matmul` has a SQL function of its own. The other 14 operators are used inside a graph.

## Crates

The code is five Rust crates:

```mermaid
flowchart TD
    API["tensor-engine"] --> RT["tensor-engine-runtime"]
    RT --> IR["tensor-engine-ir"]
    RT --> CPU["tensor-engine-cpu"]
    IR --> CORE["tensor-engine-core"]
    CPU --> CORE

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    class API,RT,IR,CPU,CORE compute
```

### tensor-engine-core

The types that the other crates share: element types, shapes, errors, and batches of rows. A batch points to
the database's memory and doesn't copy it.

### tensor-engine-ir

The graph. It reads the [graph language](#the-graph-language), checks the types, and works out the shape of every value from the shapes
of the inputs.

### tensor-engine-cpu

The 15 operators for the CPU, including the AVX2 `matmul`. A GPU backend would be another crate next to it.

### tensor-engine-runtime

Runs a graph: it calls the backend for one operator after another and frees each intermediate result after its
last use.

### tensor-engine

The [C API](#the-api). It's a thin layer over the other crates that turns pointers into batches,
and errors and panics into error codes.

## The math

Linear algebra needs types and basic operators:

| | Tensor Engine | PyTorch | TensorFlow |
|---|---|---|---|
| **Types** | | | |
| scalars, vectors, matrices, tensors | up to 8 dimensions | yes | yes |
| real numbers | yes | yes | yes |
| integers | planned | yes | yes |
| complex numbers | no | yes | yes |
| **Basic operators** | | | |
| sum, scalar multiple | yes | yes | yes |
| matrix product | yes | yes | yes |
| transpose | yes | yes | yes |
| elementwise product, exp, square root | yes | yes | yes |
| elementwise comparison: `>`, `<`, `=` | no | yes | yes |

The rest is a library on top of them:

| | Tensor Engine | PyTorch | TensorFlow |
|---|---|---|---|
| dot product, norm | a few operators | yes | yes |
| determinant, inverse | no | yes | yes |
| linear systems, least squares | no | yes | yes |
| LU, QR, Cholesky | no | yes | yes |
| eigenvalues, eigenvectors, SVD | no | yes | yes |

Most of these algorithms also need loops and conditions, such as "repeat until the error is small enough",
which a Tensor Engine graph doesn't have. Running a trained model needs none of them, so Tensor Engine
started with the basics.

## Implementation

| | Tensor Engine | PyTorch | TensorFlow |
|---|---|---|---|
| `Float32`, `Float64` | yes | yes | yes |
| 16-bit floats | no | yes | yes |
| 8-bit weights | next | yes | yes |
| AVX2 | yes | yes | yes |
| several threads per call | next | yes | yes |
| GPU | planned | yes | yes |
| sparse matrices | planned | yes | yes |
| several machines | planned | yes | yes |

## Why another matrix library

There are plenty of matrix libraries. This one is made to be integrated into a database, and aims for zero
copy: it reads the rows where the database keeps them, and writes the result into the database's own
memory.

These are 100,000 vectors times a 768 × 256 matrix on one thread, with and without reading them from ClickHouse
and writing the results back:

| | multiply | table to table |
|---|---:|---:|
| Tensor Engine in ClickHouse | 0.24 s | 0.45 s |
| PyTorch 2.16 | 0.29 s | 1.4 s |
| TensorFlow 2.22 | 0.26 s | 1.8 s |
| ONNX Runtime 1.32 | 0.31 s | 0.8 s |

They all multiply at about the same speed. The difference is the copies. Inside the database, the frameworks
would also bring their own threads and memory management, which the database already has.

The code and the specifications are in the [repository](https://github.com/knoguchi/tensor-engine).

Next: {% include later.html slug="faster-matmul-with-avx2" text="how `matmul` got 4.7 times faster" %}.
