---
layout: post
title: "From 15 to 37 tokens per second"
description: "8-bit weights, fewer copies and 8-bit multiplication brought a language model in ClickHouse to the speed of llama.cpp."
date: 2026-12-25 09:00:00 -0800
tags: [clickhouse, rust, llm, simd, performance]
---

[With AVX2]({% post_url 2026-12-24-faster-matmul-with-avx2 %}), the language model in ClickHouse made 15 tokens per second on one thread. Now it makes 37,
the same as llama.cpp.

| | tok/s |
|---|---:|
| pure SQL | 0.3 |
| `Float32` weights, AVX2 | 15 |
| 8-bit weights | 26 |
| fewer copies, faster reads | 34 |
| 8-bit multiplication | **37** |
| llama.cpp | 37 |

The 32 tokens of my test prompt are the same in all Tensor Engine versions.

## The limit is memory

Every new token reads almost all the weights it needs from memory, and uses each of them once. In
`Float32` that's 1.7 GB per token. A faster multiplication doesn't help if the CPU is waiting for the next
number. The weights have to get smaller.

## Q8_0

Q8_0 is the 8-bit format of llama.cpp and its GGUF files. A block has 32 weights in 34 bytes:

```rust
struct Q8Block {
    scale: [u8; 2],    // a 16-bit float
    values: [i8; 32],
}
```

A weight is `scale × value`. That's 8.5 bits per weight instead of 32, and 0.45 GB per token.

The format belongs to GGUF, so this is an experiment to see how fast 8-bit weights can be, not a part of the
`Tensor` type. In the experiment, `Tensor(Q8_0)` holds the blocks. The norms of the model stay in `Float32`, so
the table has both:

```sql
CREATE TABLE tensors_granite
(
    position UInt32,
    tensor Variant(Tensor(Float32), Tensor(Q8_0))
)
ENGINE = MergeTree ORDER BY position
SETTINGS allow_suspicious_variant_types = 1;
```

The model file already has its weights in Q8_0, and the bytes go into the table unchanged. The table shrank
from 3.5 to 1.3 GiB.

## The type picks the algorithm

The graph of the model still says `matmul`. There is no flag for 8-bit weights. Tensor Engine looks at the
types of the operands:

| left | right | algorithm |
|---|---|---|
| `Float32` | `Float32` | the AVX2 `matmul` of the last post |
| `Float32` | `Q8_0` | a new one for blocks |

A `Float32` matrix is stored row by row. A Q8_0 matrix is stored column by column, because that's how the
file has it. This suits a single row times a matrix: each result is the dot product of the row and
one column, and the column is read in order.

For each block, the code converts 8 values at a time to `Float32`, multiplies them by the row, adds them
up, and multiplies the sum by the scale. The input stays in `Float32`.

A CPU notices when a program reads memory in order, and fetches ahead. It doesn't fetch far enough for this
loop, so the code asks for the data 4 KB ahead.

This gave 26 tokens per second.

## Where the time went

| | share of the time |
|---|---:|
| `matmul` | 62% |
| `concat` | 10% |
| `transpose` | 7% |
| `slice` | 4% |
| everything else | 17% |

`concat`, `transpose` and `slice` only move numbers around. Most of it is the KV cache: the keys and
values of all previous tokens, which every layer reads.

## Fewer copies

- **`slice`** copied each layer's part out of the cache. That part is contiguous, so now the next operator
  reads it in place.
- **`transpose`** called `memcpy` for every single number. Now it's a plain loop.
- **Intermediate results** each got new memory. For large ones it came from the operating system, which
  clears it first. Now the memory of a result that's no longer needed goes to the next one.

`slice` disappeared from the profile, and `transpose` went from 7% to 2%.

## Faster reads

Memory delivers two streams faster than one, so `matmul` now reads two columns at the same time.

The time to multiply one row by all the weights, relative to only reading them:

| | time |
|---|---:|
| reading only | 1.0 |
| simple loop | 1.9 |
| fetching 4 KB ahead | 1.4 |
| and two columns at a time | 1.3 |

This gave 34 tokens per second.

## 8-bit multiplication

So far, the weights were converted to `Float32` before the multiplication. llama.cpp multiplies the 8-bit
numbers directly, and now Tensor Engine does too:

1. The input is rounded to 8 bits, with a scale for every 32 numbers, like the weights.
2. The 8-bit numbers of a block are multiplied and added up as integers.
3. The sum is converted to `Float32` and multiplied by both scales.

One instruction multiplies 32 pairs of 8-bit numbers, instead of 8 pairs of `Float32`. Rounding the input makes
the result a little less exact.

A new token gains only a little, because it still waits for memory. A matrix that stays in the CPU cache gains
more. These are 100,000 vectors times a 768 × 256 matrix:

| | time |
|---|---:|
| `Float32` weights | 0.24 s |
| 8-bit weights, converted to `Float32` | 0.44 s |
| 8-bit weights, 8-bit multiplication | **0.17 s** |

## Results

| Granite, one thread | `Float32` | Q8_0 |
|---|---:|---:|
| after the first token | 15 tok/s | 37 tok/s |
| 32 tokens | 4.1 s | 1.4 s |
| table | 3.5 GiB | 1.3 GiB |

2.5 times faster than `Float32`, and 123 times faster than pure SQL.
