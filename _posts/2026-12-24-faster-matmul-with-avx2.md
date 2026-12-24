---
layout: post
title: "A 4.7 times faster matmul with AVX2"
description: "An AVX2 matmul in 236 lines of Rust, 4.7 times faster on one thread."
date: 2026-12-24 09:00:00 -0800
tags: [rust, simd, performance, tensors]
---

[The language model in ClickHouse]({% post_url 2026-12-23-from-0-3-to-34-tokens-per-second %}) spent 97% of its time in the `matmul` of [Tensor Engine]({% post_url 2026-12-23-a-tensor-engine-for-databases %}), and
PyTorch's was more than three times faster than mine. So I rewrote it with AVX2 and FMA, in 236 lines of Rust.

100,000 vectors times a 768 × 256 matrix now take 0.24 seconds instead of 1.12, on one thread. PyTorch
takes 0.29.

## Where the time went

| operator | share of the time |
|---|---:|
| `matmul` | 96.9% |
| `concat` | 0.9% |
| `transpose` | 0.6% |
| `mul` | 0.5% |
| everything else | 1.1% |

## The limit

With AVX2 and FMA, a core can do 16 multiply-adds per cycle in `Float32`. PyTorch reaches 76% of that limit. My
code reached 20%.

## Before

```rust
for (p, &x) in a_row.iter().enumerate() {
    for (y, &z) in out_row.iter_mut().zip(&b[p * m..(p + 1) * m]) {
        *y += x * z;
    }
}
```

This compiles for a generic x86-64 CPU, without AVX2 or FMA, and loads and stores the output in every step.

## After

The output stays in registers. AVX2 has 16, and a tile of 6 rows × 16 columns uses 15: 12 for the sums, 2
for a row of `b`, and 1 for an element of `a`. Simplified:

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

`b` is first copied into panels 16 columns wide, so that a tile reads memory in order. The copy needs
enough rows to pay off. As a share of the limit, for a 1024 × 512 matrix:

| rows | with the copy | without |
|---:|---:|---:|
| 6 | 18% | 27% |
| 12 | 41% | 34% |
| 24 | 59% | 38% |
| 72 | 75% | 38% |

Below 12 rows, it skips the copy and adds up 8 rows of `b` at a time. Both ways give the same result to the
last bit, so the number of rows per call doesn't matter. CPUs without AVX2 use the old loop.

## Results

| | multiply | table to table |
|---|---:|---:|
| Tensor Engine, before | 1.12 s | 1.1 s |
| **Tensor Engine, AVX2** | **0.24 s** | **0.45 s** |
| PyTorch 2.16 | 0.29 s | 1.4 s |
| TensorFlow 2.22 | 0.26 s | 1.8 s |
| ONNX Runtime 1.32 | 0.31 s | 0.8 s |

4.7 times faster, at 94% of the limit. This is one thread. PyTorch can also use all
cores, and Tensor Engine can't yet.

## The LLM

| Granite | pure SQL | before | AVX2 |
|---|---:|---:|---:|
| after the first token | 0.3 tok/s | 11 tok/s | 15 tok/s |
| 32 tokens | 139 s | 5.6 s | 4.1 s |

1.3 times faster than before, and 50 times faster than pure SQL. A new token is a single row, so
each of its 1.7 GB of weights is read from memory and used once, and memory is the limit. Next: {% include later.html slug="from-15-to-37-tokens-per-second" text="8-bit weights" %}.
