---
layout: post
title: "From 0.3 to 34 tok/s: 113x faster"
description: "A Tensor type for ClickHouse and a tensor library in Rust made a language model in SQL 113 times faster."
date: 2026-12-23 09:00:00 -0800
tags: [clickhouse, sql, llm, tensors]
mermaid: true
---

![clickhouse-client running SELECT llm_generate_q8('granite', 'What is the capital of Japan?'). Result: The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok. 1 row in set. Elapsed: 1.853 sec. Processed 472.16 thousand rows, 412.45 MB (254.85 thousand rows/s., 222.62 MB/s.) Peak memory usage: 22.73 MiB.]({{ "/assets/images/tensor-terminal.png" | relative_url }})

[clickhouse-llm]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}) started as a joke: a language model written entirely in SQL. It was never meant to be fast, and it
wasn't. Every matrix multiplication was a `JOIN` and a `GROUP BY`. So I gave ClickHouse a native `Tensor` type
to see how much faster it could get.

The math runs in [Tensor Engine](https://github.com/knoguchi/tensor-engine), a database-agnostic Rust
library I built for the job.

The same model went from 0.3 to 34 tokens per second, on a single CPU thread. llama.cpp makes 36 to 37.

## The query

The model is IBM's Granite 3.1 1B-A400M:

```sql
SELECT llm_detokenize('granite',
    llm_generate_tensor('granite',
        llm_chat('granite', 'What is the capital of Japan?'), 32))
```

```
The capital of Japan is Tokyo. It's the largest city in Japan and has
been the country's capital since 1868. Tok
```

The tensor version and the pure SQL version match, token for token.

## Results

The last three columns are Tensor Engine:

| | pure SQL | without AVX2, `Float32` weights | AVX2, `Float32` weights | AVX2, 8-bit weights |
|---|---:|---:|---:|---:|
| 100,000 vectors × one 768 × 256 matrix | 15 s | 1.1 s | **0.24 s** | 0.44 s |
| language model, after the first token | 0.3 tok/s | 11 tok/s | 15 tok/s | **34 tok/s** |
| language model, 32 tokens | 139 s | 5.6 s | 4.1 s | 1.9 s |

The 8-bit weights are {% include later.html slug="from-15-to-34-tokens-per-second" text="an experiment" %} with the format of llama.cpp.

They make the language model faster, but the 100,000 vectors slower. For every token, the language model reads far
more weights than fit in the CPU cache, and 8-bit weights are a quarter of the size. The 768 × 256 matrix fits in
the cache, so a smaller one doesn't help, and converting the 8-bit numbers to `Float32` takes extra time.

### How I measured

Tensor Engine runs on one thread. The pure SQL language model uses ClickHouse's default settings, about two threads
on average.

- **100,000 vectors, pure SQL:** the vectors and the matrix are in tables. The query joins them and computes
  `dotProduct` for each vector and each of the 256 columns, on one thread. The time is for the whole query.
- **100,000 vectors, Tensor Engine:** a Rust program calls `matmul` with the data already in memory, 8,192 vectors
  per call. The time is for the multiplication alone, the median of several runs, without ClickHouse.
- **Language model, 32 tokens:** the time of the query above, with the weights already in memory for Tensor Engine.
- **Language model, after the first token:** I ran the same query with 1 token and with more tokens. The speed is
  the number of additional tokens divided by the additional time.

## How it works

```mermaid
flowchart LR
    Q["SQL query"] --> D["ClickHouse<br/>tables, threads, memory"]
    D -->|"rows, weights, graph"| E["Tensor Engine<br/>15 operators"]
    E -->|"one result per row"| D

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class E compute
    class Q,D io
```

- **ClickHouse** stores the tensors and runs the query. It got a `Tensor` type and two functions: `matmul`
  multiplies matrices, and `tensor_run` runs a whole model.
- **Tensor Engine** does the math. It knows nothing about SQL, and reads the rows where ClickHouse keeps
  them, without a copy.

None of this is in a released ClickHouse. It's in [my fork]({% post_url 2026-12-23-adding-tensors-to-clickhouse %}#building-it).

## The details

1. [Adding tensors to ClickHouse]({% post_url 2026-12-23-adding-tensors-to-clickhouse %}): the type, the functions, and how to run a graph of tensor operations
2. [A tensor engine for databases]({% post_url 2026-12-23-a-tensor-engine-for-databases %}): the graph language, the API and the design of the library
3. {% include later.html slug="faster-matmul-with-avx2" text="A 4.7 times faster matmul with AVX2" %}: from 11 to 15 tokens per second
4. {% include later.html slug="from-15-to-34-tokens-per-second" text="From 15 to 34 tokens per second" %}: an experiment with 8-bit weights, and fewer copies
5. {% include later.html slug="int8-or-q8-0" text="Int8 or Q8_0?" %}: two ways to store 8-bit weights
