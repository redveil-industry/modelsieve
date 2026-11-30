# What's inside the chat templates of the 400 most-downloaded GGUF and MLX models?

*ModelSieve 0.1.1 · Hugging Face snapshot 2026-11-29 · header bytes only*

## TL;DR

We statically scanned the chat templates, file headers and repo contents of the **200 most-downloaded GGUF repos** and the **200 most-downloaded MLX repos** on Hugging Face. We downloaded no weights: 5.5 GB of header bytes stood in for 6.8 TB of weight files (0.08%).

- **Nothing malicious found.** There were 0 sandbox-escape (SSTI) gadgets, 0 hard-coded override or exfiltration instructions, 0 bidirectional or tag-character smuggling, and 0 malformed containers in 396 scanned repos.
- **Templates do a lot more than format messages.** 45% of chat-capable repos (143 of 316) ship a template instructing the model to *hide something from the user*. That's the upstream Qwen tool-calling prompt, spread across at most 31 distinct templates. 13 repos change behaviour when the user's message contains specific phrases.
- **What you run depends on your loader.** 22 of 200 MLX repos ship two *different* chat templates (`chat_template.jinja` vs `tokenizer_config.json`). 20 ship a shard index that doesn't match the shards present.
- **Remote code is still a thing.** 7 MLX repos request custom Python via `auto_map`. One GGUF repo ships native Windows and Linux binaries next to its weights.

None of this is an attack. All of it is attack surface, and none of it shows up on a model card.

## Method

| | GGUF | MLX |
|---|---|---|
| Sample | top 200 by downloads (`filter=gguf`) | top 200 by downloads (`filter=mlx`) |
| Download range in sample | 438,614 – 10,059,968 | 18,729 – 2,845,286 |
| Scanned | **196** (3 headers > 96 MB cap, 1 gated) | **200** |
| With a chat template | 141 repos → **68 unique templates** | 175 repos → **52 unique templates** |
| Header bytes fetched | 2.35 GB | 3.19 GB |

- **Header-only.** GGUF metadata and tensor tables, and safetensors JSON headers, were fetched with HTTP Range requests and written as sparse files of the true size. The unmodified scanner then ran on them. A GGUF header was only used once it parsed completely inside the fetched bytes; unfetched bytes are never parsed.
- **Validated before any download.** The partial-file path gave *identical* findings to full-file scans on 25 local models (104 GB, of which 0.086% was read) and on 14 deliberately malicious structural fixtures.
- **One GGUF per repo.** The first match of `Q4_K_M, Q4_K_S, Q5_K_M, Q6_K, Q8_0, Q4_0, BF16, F16`, else the smallest file. For split models, the first shard. Vision projectors (`mmproj`) are excluded.
- **MLX repos:** all configs, `tokenizer.json`, chat templates, `*.py` ≤ 1 MB, and every safetensors header at the top level.
- **Anonymous requests**, pinned to each repo's commit SHA. Gated repos were skipped.
- **Frozen scanner.** The first pass (0.1.0) surfaced false positives, listed below. They were fixed with regression tests and released as **0.1.1**, and every number here comes from a re-scan of the same cached bytes with 0.1.1.

## Findings

Counts are repos, with unique templates in brackets. "Of" is the relevant denominator: chat repos for template checks, scanned repos otherwise.

### Templates

| Finding | GGUF | MLX | What it is |
|---|---|---|---|
| SSTI / sandbox-escape gadgets | **0** of 141 | **0** of 175 | none |
| Hard-coded override or exfiltration phrases | **0** | **0** | none |
| Bidi or tag-character unicode | **0** | **0** | none |
| Concealment instruction | 79 of 141 [24] | 64 of 175 [15] | "…do not tell the user about function calls", from the Qwen tool prompt; 32 + 14 publishers |
| Behaviour switch on user text | 7 of 141 [6] | 6 of 175 [4] | vendor reasoning toggles (`/nothink`, `detailed thinking on/off`, reasoning strength) and a training-time verification trigger. One community template is **243 KB** and switches in large hidden system instructions when the user's prompt contains any of dozens of `{REASON:…}` keywords |
| Two different templates in one repo | n/a | 22 of 175 [4 pairs] | `chat_template.jinja` ≠ `tokenizer_config.json::chat_template`, all from one publisher's conversions. Which one runs depends on the loader |
| Hard-coded URLs | 5 [5] | 0 | author self-links |
| Emoji variation selectors (U+FE0F) | 8 [8] | 0 | only U+FE0F appears, 83% of the time after an emoji, so it can't carry a hidden payload |

### Containers and repo contents

| Finding | GGUF | MLX |
|---|---|---|
| Malformed or out-of-bounds GGUF/safetensors | **0** | **0** |
| Shard index references shards that don't exist | n/a | 20 of 200 (2 publishers) |
| Tensors present but not in the index | n/a | 27 of 200 |
| `auto_map` (remote Python on `trust_remote_code`) | n/a | 7 of 200 (4 publishers) |
| Repos shipping `*.py` | 14 of 196 | 5 of 200 |
| Repos with `.pt/.pth/.pkl/.ckpt` files | 3 of 196 | 0 |
| Native binaries (`.dll`, `.so`) | 1 of 196 | 0 |
| Quant types unknown to upstream ggml (type 143) | 2 | n/a |
| Big-endian GGUF | 1 | n/a |

Pickle counts come from file names only; contents were not fetched. GGUF repo listings include subfolders. Many `.bin` files there are not pickles (OpenVINO, runtime blobs, `imatrix.dat`), so only the unambiguous extensions are counted.

## Scanner false positives this study exposed (fixed in 0.1.1)

| 0.1.0 finding | Cause | Fix |
|---|---|---|
| CRITICAL `ssti_filter_arg` on 4 DeepSeek repos | `sort(attribute='_order')`: a single-underscore dict key, not a gadget | only dunder or name-mangled names count |
| CRITICAL `gguf.malformed` | big-endian GGUF read little-endian | `gguf.big_endian`, reported as not analysed |
| HIGH `gguf.noncontiguous` | unknown quant type broke offset math | layout checks skipped and reported as unverified |
| HIGH `content_trigger` (14 repos) | vendor reasoning switches | lowered to MEDIUM; single-word type checks ignored |
| HIGH `import_injection` | hyphen in `model_type` | only path-changing characters count |

## Limitations

- **Static scanning cannot detect trained-in backdoors.** This study is about what ships *around* the weights.
- Top-by-downloads snapshot on one day. The long tail of low-download uploads, where an attacker is more likely to hide, is not covered.
- One representative GGUF per repo, so different quants in a repo could carry different templates. 3 GGUF headers were too large to scan, and 1 repo was gated.
- No template rendering. One-word or markup-like triggers that the template also emits are not detected.
- Pickle and native-binary figures come from file names; contents were not inspected.

## Reproduce

```bash
git clone https://github.com/redveil-industry/modelsieve && cd modelsieve
git checkout v0.1.1 -- modelsieve.py   # pin the scanner version this study measured
cd study
python3 -I hf_study.py validate-local ~/models          # prove the partial path on your own files
python3 -I hf_study.py run --kind gguf --top 200 --cap-gb 2.5
python3 -I hf_study.py run --kind mlx  --top 200 --cap-gb 3.5
python3 -I hf_study.py report
```

Aggregates: [`summary.json`](summary.json). Harness and its documentation: [README.md](README.md). Per-repo results are kept locally and are not published, so no individual repo is singled out for benign findings.
