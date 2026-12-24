---
layout: post
title: "A tensor engine for databases"
description: "A matrix multiply took 0.24 seconds in Tensor Engine and 0.29 in PyTorch. Starting and ending in a ClickHouse table changed the comparison."
date: 2026-12-23 11:00:00 -0800
tags: [rust, databases, tensors, clickhouse, llm]
---

Why write a matrix library when I could use PyTorch? I timed both ways of multiplying
100,000 vectors by a 768 × 256 matrix on one CPU thread. Then I changed where I started
and stopped the clock.

| | multiply only | table to table |
|---|---:|---:|
| Tensor Engine | 0.24 s | 0.45 s |
| PyTorch 2.16 | 0.29 s | 1.4 s |
| TensorFlow 2.22 | 0.26 s | 1.8 s |
| ONNX Runtime 1.32 | 0.31 s | 0.8 s |

For the first column, the inputs were already in memory. I got **0.24 seconds** by
calling Tensor Engine's `matmul` directly from Rust, outside ClickHouse.

For the second column, I read the inputs from a ClickHouse table and wrote the results
back to a table. Running `matmul` inside ClickHouse took **0.45 seconds** from table to table.
The gap between PyTorch and Tensor Engine went from 0.05 seconds to almost a second.

That second column is the one I care about when I write a `SELECT`. How much work does
it take to get the data into the library and the answer back out?

## The database owns the memory

I wrote [Tensor Engine](https://github.com/knoguchi/tensor-engine) in Rust. It knows nothing
about ClickHouse, SQL or tables. Through a C API the database hands it a batch of rows,
a shape and an element type. The batch points at the database's own memory.

Reading the input in place is easy enough. To write straight into a result column,
ClickHouse has to allocate it first. How big should it be?

In [the classifier]({% post_url 2026-12-23-adding-tensors-to-clickhouse %}), each input has
three numbers and the matrix has three rows and two columns. The result has two numbers
per row. You can work that out without seeing a single number in the table. So can the
query planner.

| in SQL | when | in Tensor Engine |
|---|---|---|
| a `Tensor` column | | `te_batch`: element type, shape, and a pointer to the rows |
| `matmul` | planning the query | `te_matmul_resolve` returns the type of the result |
| | running it | `te_matmul` |
| `tensor_run` | planning the query | `te_model_load` reads the graph |
| | running it | `te_model_resolve` returns the shapes, `te_model_execute` computes |

For a fixed shape, `matmul` can reject a bad product at planning time. With `tensor_run`
the input shapes can vary from row to row. ClickHouse loads the graph at planning time
and asks for the output shapes once it has the inputs. Then it allocates the output
and tells the engine where to write.

## Who remembers the last token?

A database can run a function on any thread, in any order, or twice. Suppose a call to
`tensor_run` appended a token to a cache inside the engine. What would happen if ClickHouse
ran the same call twice?

I made the cache an argument and a result.

```
(next token, longer KV cache) = run(model, tokens, KV cache)
```

The model can stay loaded. The recursive CTE decides which cache to pass to the next call.
That also explains why the graph language gets by without a loop. SQL already has one.

## The graph language

It took 15 operators to write Granite. There's no operator for a feed-forward network,
or even for the little function `silu` in [the original SQL]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}#the-ffn-is-a-group-by).

```sql
CREATE FUNCTION silu AS (x) -> x / (1 + exp(-x));
```

Here it is in the graph language. Read from the inside out, starting with `x` times −1.

```lisp
(mul x (reciprocal (add (exp (mul x -1)) 1)))
```

The same expression works on a whole batch. A name introduced by `let*` lets several
operators share a result. The runtime frees it after the last one has used it.

<details markdown="1">
<summary>All 15 operators</summary>

Axes count from zero.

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

</details>

## Does a database need a new 8-bit type?

I ran into the same question again with [8-bit weights]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}#results).
How much of the computation belongs in the engine, and how much can I write in the graph?

At 34 tokens per second I was already storing the weights in Q8_0. I still converted
them to `Float32` to multiply them. What got me [from 34 to 37 tokens per second]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}#from-34-to-37-with-integer-multiplication)
was rounding the input to 8 bits too, so the CPU could multiply `Int8 × Int8`.

Could I keep that multiplication and drop the special block format? ClickHouse already
has an 8-bit integer type, `Int8`. I tried both formats with the same model.

| | Q8_0 | `Int8` |
|---|---:|---:|
| time per token | 1.00 | 1.02 |
| table | 1.27 GiB | **1.13 GiB** |
| rounding error | **0.6%** | 0.9% |

The time per token is relative to Q8_0. Plain `Int8` took 2% longer and made a smaller table.

### How many weights share a scale?

Both store a weight as an integer from -127 to 127 times a scale. The difference is how many weights share
a scale.

| | Q8_0 | `Int8` |
|---|---|---|
| a scale for | 32 weights | all weights of one output, 1024 in most matrices |
| weight scale | `Float16` inside the block | a separate `Float32` tensor |
| bits per weight | 8.5 | 8.03 |
| order | by column | by row, like every other tensor |
| shape | rows in multiples of 32 | any |

The largest weight of a group becomes 127 or -127, and sets the step size for the whole group. In Q8_0, a
large weight affects 31 others. In `Int8`, it affects a thousand. The 0.6% and 0.9% above measure the
rounding error relative to the typical size of a weight, for the median matrix.

### The scale moves into the graph

A Q8_0 block is a special format, and `matmul` has to know it. With `Int8`, the scales become
one more input of the graph.

```lisp
(graph
  (shared weights Int8 (1024 1024))
  (shared scales Float32 (1024))
  (per_row x Float32)
  (output (mul (matmul x weights) scales)))
```

Where's the second `Int8`? I said I was multiplying two 8-bit integers, but `x` is still
`Float32` in the graph.

The [CPU implementation](https://github.com/knoguchi/tensor-engine/commit/037c6ff097783fa9abac573518321541dc922134)
rounds `x` to 8 bits inside `matmul`. That gives me two sets of scales.

- **Inputs.** Every 32 numbers in `x` share a scale. For each block, `matmul` multiplies
  8-bit integers, adds the products as integers, then converts the sum to `Float32` and
  applies the input scale.
- **Weights.** Every column of `weights` has one scale. It's the same for all the blocks
  in that column, so I can wait until `matmul` has added them all up. That's the `mul`
  in the graph.

With Q8_0 the weight scale changes every 32 numbers too. Each block needs both scales
before its contribution can be added to the next one.

The Q8_0 loop reads columns and computes a dot product for each. The `Int8` loop reads
rows and updates many outputs at once. Which wins depends on the shape.

The time of `matmul`, relative to `Float32`:

| | Q8_0 | `Int8` |
|---|---:|---:|
| 1 row × 1024×1024 | **0.37** | 0.39 |
| 1 row × 1024×49152 | 0.36 | **0.30** |
| 23 rows × 1024×1024 | **0.48** | 0.52 |
| 50 rows × 1024×1024 | 0.70 | **0.54** |

The wide matrix in the second row approximates the output layer, which scores the whole vocabulary.

## I asked about Tokyo again

The model file has its weights in Q8_0. The Q8_0 version uses them as they are, and the `Int8` version rounds
them again. I asked both the same 10 questions, with up to 60 tokens per answer.

- 5 answers are identical.
- 5 answers use different words after 21 to 52 tokens.

Here is one of the answers that changed. Both versions agree on the capital of Japan and even the year. Watch what happens after “has been”.

> **Q8_0:** The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital
> since 1868. Tokyo is known for its rich history, culture, and technological advancements.
>
> **Int8:** The capital of Japan is Tokyo. It's the largest city in Japan and has been the capital since 1868,
> when the Meiji Restoration transformed the country from a feudal state to a modern nation.

These ten questions tell me how often the wording changed on this small test.
They don't tell me which version gives better answers.

## Conclusion

I started by timing a matrix multiplication. PyTorch and Tensor Engine finished within
0.05 seconds of each other. When I timed the trip from one ClickHouse table to another,
the gap grew to 0.95 seconds. The C API lets Tensor Engine read the input right
where ClickHouse keeps it and write the result straight into a ClickHouse column.

Even the graph language helped keep the database simple. With one scale per column,
applying the scales takes one `mul` in the graph. I picked `Tensor(Int8)`. It works with any shape,
takes less space and ran within 2% of Q8_0 on Granite. Q8_0 stays an experiment.

The [code and specifications](https://github.com/knoguchi/tensor-engine) are on GitHub.

In [the first post]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}#conclusion)
I wondered about splitting the weights across machines by layer or by expert. The weights
stay the same for every question. The keys and values in the KV cache grow with every token.

I plan to add GPU support and try splitting the key and value matrices across machines.
For each new token, how much of the attention calculation can each machine do locally,
and how much data will have to travel over the network?
