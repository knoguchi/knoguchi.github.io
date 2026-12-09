---
layout: post
title: "Qwen3 30B-A3B in one ClickHouse SELECT, tokenizer included"
description: "The ClickHouse LLM gets multi-model support: Qwen3 30B-A3B and Qwen3 0.6B run next to Granite in one database, with the tokenizer in SQL too."
date: 2026-12-08
tags: [clickhouse, sql, llm]
mermaid: true
---

Two days ago I [asked ClickHouse for the capital of Japan]({% post_url 2026-12-06-i-asked-clickhouse-for-the-capital-of-japan %}).
IBM's Granite 3.1 1B-A400M ran inside one `SELECT`, with its weights stored as tables and the
generation loop written as a recursive CTE. Granite was a convenient size to iterate on. I added
multi-model support and implemented two models of Alibaba's Qwen3 family, Qwen3 30B-A3B and Qwen3
0.6B. All three models now live in one database, and the first argument of `queryLLM` picks one.

![clickhouse local running SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?'). Result: The capital of Japan is Tokyo. 1 row in set. Elapsed: 360.184 sec. Processed 22.97 million rows, 202.92 GB (63.78 thousand rows/s., 563.39 MB/s.) Peak memory usage: 506.40 MiB.]({{ "/assets/images/queryllm-30b-terminal.png" | relative_url }})

Qwen3 30B-A3B runs on a Linux machine with 30 GB of RAM and took 6 minutes. Its weight tables are
77 GB, more than twice the RAM, and the query read 203 GB, yet its peak memory was 506 MiB.
ClickHouse streams the weights through the query instead of loading the model. The answer matches
llama.cpp's greedy output token for token.

Three things changed since the first post:

- **Multi-model support.** The functions don't depend on any one model. Each model is a row in a
  `models` table, and its weights are its own partition of each table.
- **Qwen3.** The SQL handles Qwen3's architecture, and Qwen3 30B-A3B and Qwen3 0.6B run next to
  Granite.
- **Tokenization in SQL.** The tokenizer and the chat template are SQL functions too. The first
  version called llama-server for those, and now nothing runs outside ClickHouse.

* TOC
{:toc}

## The models table

Granite and Qwen3 are both decoder-only transformers, so most of the query carried over. What differs
between them is a row of the `models` table, and the first argument of `queryLLM` picks the row:

| column | Granite 3.1 1B-A400M | Qwen3 30B-A3B |
|---|---|---|
| `n_layer` | 24 | 48 |
| `n_head`, `n_head_kv` | 16, 8 | 32, 4 |
| `head_dim` | 64 | 128 |
| `rope_base` | 1,500,000 | 1,000,000 |
| `rope_neox` | 0 | 1 |
| `rms_eps` | 1e-6 | 1e-6 |
| `attn_scale` | 1/64 | 1/√128 |
| `embedding_scale` | 12 | 1 |
| `residual_scale` | 0.22 | 1 |
| `logit_scale` | 6 | 1 |
| `n_expert_used` | 8 | 8 |
| `stop` | 0 | 151643, 151645 |
| `pre_words`, `pre_digits`, `lookahead_newline` | GPT-2's regex, digits split first | Qwen2's regex |
| `turn_start`, `role_end`, `turn_end`, `generation` | `<|start_of_role|>`, `<|end_of_role|>`, ... | `<|im_start|>`, a newline, ... |
| `system_default` | "Knowledge Cutoff Date: April 2024. You are Granite, ..." | none |
| `strip_think` | 0 | 1 |

**The shape.** `n_layer` is how many layers the hidden state passes through, and so the number of
recursion steps per token, plus one for the output head. Attention splits a token's query into
`n_head` heads of `head_dim` floats. Keys and values have fewer heads, `n_head_kv`, each shared by
several query heads. This is grouped-query attention, and it keeps the KV cache small: two query
heads share a key-value head in Granite, eight in Qwen3 30B-A3B. Granite's `head_dim` is the hidden
size divided by the heads, 1,024 / 16. Qwen3 sets it on its own, so its 32 heads of 128 make a
query of 4,096 floats from a hidden state of 2,048.

**Position.** RoPE rotates pairs of elements in each head by an angle proportional to the token's
position. Each pair turns at its own speed, from one radian per position down to about
1/`rope_base`, and a larger base tells apart positions further apart. `rope_neox` says which
elements form the pairs: adjacent ones, (0, 1), (2, 3), ..., in Granite, the two halves of the head,
(0, 64), (1, 65), ..., in Qwen3. The math is the same, the layout isn't, and the wrong one produces
nonsense.

**Scales.** `rms_eps` keeps RMS normalization from dividing by zero. `attn_scale` multiplies the
attention scores before the softmax. The usual value is 1/√`head_dim`, as in Qwen3, while Granite
uses 1/`head_dim`. Granite also has three multipliers that most models don't: the token embedding is
multiplied by 12, each layer's output by 0.22 before it's added to the hidden state, and the logits
are divided by 6. They come from how Granite was trained.

**Experts.** Both models route each token to `n_expert_used` = 8 experts. How many there are to
choose from is the number of rows in `router`: 32 per layer for Granite, 128 for Qwen3 30B-A3B.

**Stopping.** Generation ends at a token in `stop`. Granite has one end-of-text token. Qwen3 has
`<|endoftext|>` and `<|im_end|>`, which ends a turn of the chat.

**Text.** The remaining columns are the tokenizer's regexes and the chat template's strings,
described below. The vocabulary and the BPE merges are in their own tables, `vocab` and `merges`,
also keyed by model.

### QK-norm is a LEFT JOIN

One difference isn't a number. Qwen3 normalizes each attention head's query and key before rotating
them, with two 128-float weight vectors per layer, `attn_q_norm` and `attn_k_norm`. They live in the
same `vectors` table as the other normalization weights, and Granite has no such rows. The query
reads them with a `LEFT JOIN`, so for Granite they come back empty, and an empty weight means no
normalization.

## The tokenizer in SQL

In the first post, I wrote that every model family has its own tokenizer, and that reimplementing them
all would be a project of its own. Granite and Qwen3 both use byte-level BPE, the GPT-2 kind, and
for that family the whole tokenizer fits in SQL. It works in four steps:

1. Split off special tokens such as `<|im_start|>`, which are always one token.
2. Split the rest into words with a regular expression, the *pre-tokenizer*.
3. Write each word's bytes as symbols, one per byte. The space is written `Ġ`.
4. Repeatedly merge the adjacent pair with the lowest *merge rank*, from a list that ships with the
   model (49 thousand pairs for Granite, 151 thousand for Qwen3), until no pair in the list is left.
   Then look up each symbol's token id.

```mermaid
flowchart LR
    T["text"] --> S["split off<br/>special tokens"]
    S --> P["pre-tokenizer<br/>regex → words"]
    P --> B["bytes → symbols<br/>' ' → 'Ġ'"]
    B --> M["merge the best pair<br/>recursive CTE"]
    M -->|"a pair is left"| M
    M -->|"none left"| V["join vocab<br/>→ token ids"]

    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef io fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    class S,P,B,M compute
    class T,V io
```

```sql
SELECT llm_tokenize('qwen3-30b-a3b', 'Hello  world 123')
-- [9707, 220, 1879, 220, 16, 17, 18]
--  Hello  Ġ    Ġworld Ġ    1   2   3
```

### The pre-tokenizer

Qwen3's pre-tokenizer is this regular expression:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

ClickHouse's `extractAll` returns all the matches of a regex, which is exactly a pre-tokenizer,
except for `\s+(?!\S)`. ClickHouse uses RE2, which has no lookahead. The lookahead does one thing: in
a run of two or more spaces followed by a word, the last space goes with the word. That is why
`'Hello  world'` above becomes `Hello`, `Ġ`, `Ġworld`, not `Hello`, `ĠĠ`, `world`. The SQL matches
whitespace runs with plain `\s+`, then moves the last character of each such run onto the next match
and splits that again. llama.cpp does the same by hand in C++.

Granite's pre-tokenizer is a different regex, which also splits off every digit first. Both fit the
same steps.

### BPE merges as a recursive CTE

The merge list is a table, `merges(model, left, right, rank)`. Each word starts as an array of byte
symbols, and a recursive CTE merges one pair per word per iteration, for all words at once. Each
iteration looks up every adjacent pair with a `LEFT JOIN` on `merges` and merges the one with the
lowest rank, the leftmost on a tie, the same order as llama.cpp. A word with no pair left leaves the
recursion as a finished row, and when every word is finished, the recursion ends. It's the same
pattern as the generation loop: the state is a set of rows, and the answer is collected from the rows
the recursion emits.

Detokenizing looks up each token's text, turns each symbol back into its byte, and concatenates the
bytes, so a Japanese character split across tokens comes back intact.

To check it, I had llama-server tokenize 60 texts with both vocabularies, including Japanese, emoji,
`\r\n`, tabs, runs of spaces, digits, special tokens and random strings. The SQL tokenizer matches all
of them, in both directions. A call takes about 0.1 seconds.

### The chat template

A chat model expects the conversation in a fixed format. Granite wants
`<|start_of_role|>user<|end_of_role|>...<|end_of_text|>`, and adds a default system message when
there is none. Qwen3 wants `<|im_start|>user\n...<|im_end|>\n`. Both come down to a few strings per
model: every turn is `turn_start || role || role_end || content || turn_end`, and the answer starts
with `generation`.

Qwen3 is a reasoning model, and by default it thinks out loud inside `<think>...</think>` before it
answers. With a 32-token limit, the thinking would likely use up the answer, so the template turns it
off the way Qwen3's own template does, by starting the answer with an empty `<think>` block.

## From 1B to 30B

The models are in one database on the same machine, and each answered the question in its own
`queryLLM` call. Qwen3 0.6B is there for comparison. It's the same family as Qwen3 30B-A3B, with the
same tokenizer and chat template, so loading it needed no change. It's a dense model, which the
query runs as a mixture of experts with one expert.

| | Granite 3.1 1B-A400M | Qwen3 0.6B | Qwen3 30B-A3B |
|---|---:|---:|---:|
| parameters, total | 1.3 B | 0.6 B | 30.5 B |
| parameters per token | 0.4 B | 0.6 B | 3.3 B |
| tables | 3.7 GB | 2.0 GB | 77 GB |
| answer | 32 tokens | 11 tokens | 10 tokens |
| time | 147 s | 67 s | 387 s |
| time per token | 4.6 s | 6.1 s | 39 s |

Qwen3 30B-A3B is 23 times larger than Granite, but each token is only about 8 times slower, close to
the ratio of the parameters a token uses. The expert skipping from the first post is what makes that
work: a token routes to 8 of the 128 experts in each of the 48 layers, so it reads only those
experts' granules, one sixteenth of the FFN.

Time per token is the whole time divided by the answer's tokens, so it includes reading the prompt.
The run in the screenshot took 360 seconds, the run in the table 387.

## Conclusion

The design held. Going from a 1B model to Qwen3 30B-A3B took no new kind of SQL. Qwen3's differences
became a row of parameters and a `LEFT JOIN`, and 30 billion parameters are just more rows. The
answers still match llama.cpp token for token.

The whole pipeline is SQL now. ClickHouse applies the chat template, tokenizes, runs the model and
detokenizes in one `SELECT`, from text in to text out. A model is a row in `models` and a partition
of each table, and adding one is a load command, with no new code.

It's still slow, for the reasons in the first post. Storing the 8-bit weights as they are, instead
of as 32-bit floats, should help. Sharding the weight tables across machines would turn splitting a
model, by layer or by expert, into ordinary distributed queries.

The code is in [knoguchi/clickhouse-llm](https://github.com/knoguchi/clickhouse-llm).
