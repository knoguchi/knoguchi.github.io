---
layout: post
title: "From 0.3 to 37 tok/s: 123x faster"
description: "Granite took 139 seconds to answer a question in SQL. I changed what ClickHouse does in one step of a recursive CTE and got it down to 1.4 seconds with 8-bit weights."
date: 2026-12-23 09:00:00 -0800
tags: [clickhouse, sql, llm, tensors, rust, simd, performance]
---

I asked ClickHouse [the same question again]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}).
What is the capital of Japan?

![clickhouse-client running SELECT llm_generate_q8('granite', 'What is the capital of Japan?'). Result: The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok. 1 row in set. Elapsed: 1.437 sec. Processed 472.16 thousand rows, 412.50 MB (328.59 thousand rows/s., 287.07 MB/s.) Peak memory usage: 22.90 MiB.]({{ "/assets/images/tensor-terminal.png" | relative_url }})

The answer ends in the middle of “Tokyo”. I gave IBM's Granite 3.1 1B-A400M the same limit of
32 tokens and got the same 32 tokens back. In this round of tests the SQL version took 139 seconds. The query above took **1.4 seconds**.

Unless otherwise noted, all llama.cpp timings in this post are for a single CPU thread.

[clickhouse-llm](https://github.com/knoguchi/clickhouse-llm) started as a joke. Could I write a language
model entirely in SQL? By the time I had [Qwen3 30B running]({% post_url 2026-12-08-qwen3-30b-in-one-clickhouse-select %}),
even the tokenizer was SQL. There was one fairly obvious way to make it faster. I could change ClickHouse.

## What does one step of the recursion do?

In the SQL version, one step runs one layer. Granite has 24 layers, and scoring the vocabulary takes
another step. That's 25 trips through the query planner for every token. I spent a good part of the
[first post]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}#optimizing-the-recursive-query)
trying to make each trip cheaper.

What if one step could produce a whole token?

I added a `Tensor` type to [my fork of ClickHouse]({% post_url 2026-12-23-adding-tensors-to-clickhouse %}#building-it).
A matrix fits in one value. Where I used to join a table of vectors and add up the results with
`GROUP BY`, I can now write `matmul`. Then I put all 24 layers and the output head in a graph and
gave ClickHouse one function to run it, `tensor_run`.

The loop is still a recursive CTE. It hands the last token and the KV cache to
[Tensor Engine](https://github.com/knoguchi/tensor-engine), a Rust library I wrote, and gets back
the next token and a longer cache. The weights stay in memory between calls.

That got me from **0.3 to 11 tokens per second**, with the weights still in `Float32`.

## A 4.7× faster matrix multiply. A 1.4× faster model.

Here is where Tensor Engine spent its time running Granite.

| operator | share of the time |
|---|---:|
| `matmul` | 96.9% |
| `concat` | 0.9% |
| `transpose` | 0.6% |
| `mul` | 0.5% |
| everything else | 1.1% |

My matrix multiplication took 1.12 seconds to multiply 100,000 vectors by the same 768 × 256 matrix.
PyTorch took 0.29 seconds on one thread. Here was my inner loop.

```rust
for (p, &x) in a_row.iter().enumerate() {
    for (y, &z) in out_row.iter_mut().zip(&b[p * m..(p + 1) * m]) {
        *y += x * z;
    }
}
```

For each element `x` of the input row, the loop updates the entire output row in memory.
I rewrote it in 236 lines of Rust using AVX2 and fused multiply-add (FMA). The trick was to keep
96 partial sums in registers.

Why 96? Each of the 16 vector registers holds eight `Float32` numbers. I used 12 registers for
six rows of 16 sums, two for 16 weights and one for `x` repeated eight times. That leaves one spare.
Here's the simplified loop.

```rust
for (p, b) in panel.iter().enumerate() {
    let b = [load(&b[..8]), load(&b[8..])];
    for (i, sum) in sums.iter_mut().enumerate() {
        let x = splat(a[i * n + p]);
        sum[0] = fmadd(x, b[0], sum[0]);
        sum[1] = fmadd(x, b[1], sum[1]);
    }
}
```

I copied the weights into panels 16 columns wide so the loop could read them in order. The copy
pays for itself when enough rows share it. For a 1024 × 512 matrix, here is the fraction of the
test core's peak rate of 16 `Float32` multiply-adds per cycle.

| rows | with the copy | without |
|---:|---:|---:|
| 6 | 18% | 27% |
| 12 | 41% | 34% |
| 24 | 59% | 38% |
| 72 | 75% | 38% |

Below 12 rows I skip the copy. The 100,000 vectors now took **0.24 seconds**, 4.7 times faster.
I ran the question again. **11 tokens per second became 15.**

The benchmark gets to use the same matrix 100,000 times. How many rows does Granite have when
it's generating the next token? One. It reads about 1.7 GB of weights for that token and uses
each weight once. Then it does it all over again for the next token.

## From 15 to 26 by leaving the weights alone

In the first post I took the 8-bit weights out of a GGUF file and expanded them to `Float32`.
This time I copied the bytes straight into ClickHouse. The file uses llama.cpp's Q8_0 format.

```rust
struct Q8Block {
    scale: [u8; 2],    // raw bytes of an FP16 scale
    values: [i8; 32],
}
```

A weight is `scale × value`. That's 8.5 bits per weight instead of 32, and 0.45 GB per token.

The weights table shrank from 3.5 to 1.3 GiB. The graph still said `matmul`. The type of the
weights picked the loop. It read a column at a time, fetched data 4 KB ahead and converted eight
weights at a time to `Float32` for the multiplication. That got me **26 tokens per second**.

## From 26 to 34 by moving less data

With smaller weights, `matmul` was down to 62% of the time. `concat`, `transpose` and `slice` spent
another 21% just moving numbers around. Most of that traffic was the KV cache.

- **`slice`** copied each layer's part out of the cache. That part is contiguous, so now the next operator
  reads it in place.
- **`transpose`** called `memcpy` for every single number. Now it's a plain loop.
- **Intermediate results** each got new memory. For large ones it came from the operating system, which
  clears it first. Now the memory of a result that's no longer needed goes to the next one.

`slice` disappeared from the profile, and `transpose` went from 7% to 2%.

I also read two columns at once. Multiplying a row by all the weights now took 1.3 times as
long as just reading them, down from 1.9 for the simple loop. Together these changes got me
**34 tokens per second**.

## From 34 to 37 with integer multiplication

So far, the weights were converted to `Float32` before the multiplication. llama.cpp multiplies the 8-bit
numbers directly. I tried that too.

1. The input is rounded to 8 bits, with a scale for every 32 numbers, like the weights.
2. The 8-bit numbers of a block are multiplied and added up as integers.
3. The sum is converted to `Float32` and multiplied by both scales.

Rounding the input costs a little precision. All 32 tokens of this answer still matched.
The gain was bigger in the benchmark where the matrix fits in the CPU cache.

| | time |
|---|---:|
| `Float32` weights | 0.24 s |
| 8-bit weights, converted to `Float32` | 0.44 s |
| 8-bit weights, 8-bit multiplication | **0.17 s** |

## Results

| Granite | After the first token | Whole query, 32 tokens |
|---|---:|---:|
| Pure SQL | 0.3 tok/s | 139 s |
| Tensor Engine, `Float32` | 11 tok/s | 5.6 s |
| With AVX2 | 15 tok/s | 4.1 s |
| With Q8_0 weights | 26 tok/s | |
| With fewer copies and faster reads | 34 tok/s | |
| With 8-bit multiplication | **37 tok/s** | **1.4 s** |

The **123×** is the change in the rate after the first token, from 0.3 to 37 tok/s.
I measured it by generating one token, then more, and dividing the extra tokens by the extra time.

Tensor Engine ran on one CPU thread with the weights already in memory. Pure SQL used ClickHouse's
defaults, about two threads on average. The matrix timings are separate. I called `matmul` from
Rust with 8,192 vectors per batch and took the median of several runs.

## How close did I get to llama.cpp?

I ran llama.cpp with the same 32-token limit.

| llama.cpp, 32 tokens | Whole answer | After the first token |
|---|---:|---:|
| CPU, 1 thread | **1.32 s** | 36 tok/s |
| CPU, 8 threads | 0.31 s | 130 tok/s |
| GPU | 0.07 s | 500 tok/s |

On one CPU thread, llama.cpp took **1.32 seconds** for the whole answer.
Tensor Engine took **1.4 seconds**. Inside ClickHouse.

## Conclusion

The biggest speedup came before I wrote a line of AVX2. Running all 24 layers in one step
of the recursive CTE and keeping the weights in memory got Granite from 0.3 to 11 tokens
per second.

AVX2 paid off when 100,000 vectors shared one matrix. Generating one token, I used each
weight once. Keeping the weights in 8 bits got me from 15 to 26 tokens per second. Moving
less data and reading it faster got me to 34. Doing the multiplication in 8 bits gave me
the last three tokens per second.

The question that got me started took one `SELECT`. It still does. Where did the SQL for all
24 layers go? [Into a row of a table.]({% post_url 2026-12-23-adding-tensors-to-clickhouse %})
