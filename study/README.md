# ModelSieve HF study harness

`hf_study.py` scans the most-downloaded GGUF and MLX repos on Hugging Face with [ModelSieve](https://github.com/redveil-industry/modelsieve) **from header bytes only**, so no weights are downloaded. It produced [REPORT.md](REPORT.md): 396 repos, 5.5 GB fetched in place of 6.8 TB of weight files.

What it doesn't do: render templates, read weight values (`--deep`), fetch pickle contents, use your Hugging Face token, or touch gated repos.

## Quick start

```bash
git clone https://github.com/redveil-industry/modelsieve && cd modelsieve/study
python3 -I hf_study.py validate-local ~/models                 # prove the partial-file path on your own files (no network)
python3 -I hf_study.py run --kind gguf --top 10 --cap-gb 0.25  # small pilot
python3 -I hf_study.py report                                  # summary.json + triage-local.md
```

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.9+ | tested on 3.11.15 |
| `modelsieve.py` at the repo root (`..`) | imported directly, so the study always measures the checked-out scanner; results record `scanner_version` |
| A filesystem with sparse files | APFS and ext4 work. Verified on APFS: a 20 GB truncated file used 1 MB on disk |
| Network access to huggingface.co | anonymous HTTPS only; no token is sent |

## Commands

| Command | Network | Does |
|---|---|---|
| `validate-local PATH...` | no | For every `.gguf`/`.safetensors` under PATH: builds the prefix plus sparse file exactly as for remote files, scans it, and requires identical findings, coverage and templates to a full-file scan. Exit 1 on any mismatch. |
| `run --kind gguf\|mlx --top N --cap-gb X [--jobs 4]` | yes | Lists the top N repos by downloads, fetches header bytes, scans, and appends to `results-<kind>.jsonl`. Resumable: repos already in results are skipped. Refuses past the byte cap. |
| `rescan` | no | Re-scans every cached repo with the current scanner and rewrites the results. Use this after a scanner fix. |
| `report` | no | Writes `summary.json` (aggregates only, no repo names) and `triage-local.md` (HIGH+ findings **with repo names, local only, never publish**). |

| Env var | Default | Meaning |
|---|---|---|
| `MS_STUDY_CACHE` | `~/.cache/modelsieve-study` | sparse-file cache, outside any git repo |
| `MS_STUDY_OUT` | `~/.cache/modelsieve-study-out` | results, summary, triage, logs (they name repos, so keep them out of git) |

## Output

- `results-<kind>.jsonl`, one record per repo: `repo`, `sha`, `downloads`, `rank`, `status` (`scanned`/`skipped`/`error`) with `reason`, `scanned_file`, `listing` (pickle-ext, `.py` and native-binary file names; counts), `findings` (repo-relative; the local cache path is scrubbed from every field), `coverage`, `templates` (name → sha256), `bytes_fetched`.
- `summary.json`: denominators, skip reasons, worst-severity distribution, repos per check, unique templates per template check, listing stats. The copy in this folder is the 2026-11-29 run behind [REPORT.md](REPORT.md).
- `triage-local.md`: names repos. Keep it local.

## Architecture

```mermaid
flowchart LR
    API["HF API<br/>top-N listing · repo info (sha, gated) · tree@sha"] --> PICK["pick files<br/>GGUF: quant preference · MLX: configs + all safetensors headers"]
    PICK --> SRC["HttpSource<br/>Range GET resolve/&lt;sha&gt;/file<br/>require 206 + exact Content-Range<br/>Budget cap"]
    SRC --> PRE["gguf_prefix: grow until a bounded parse succeeds<br/>st_prefix: 8 + N header bytes"]
    PRE --> SPARSE["materialise: prefix + truncate(true size)<br/>sparse file in cache"]
    SPARSE --> MS["ModelSieve scan_gguf / scan_hf_dir<br/>(no --deep)"]
    MS --> RES["results jsonl → report"]
```

Trust boundaries:
- **Untrusted:** listing paths. Only plain basenames matching `^[A-Za-z0-9][A-Za-z0-9._+-]*$` are written; GGUFs in subfolders are written by basename.
- **Untrusted:** all fetched bytes. They're only parsed by ModelSieve's bounded readers.
- **Correctness invariant:** a GGUF is materialised only after its header parses completely inside the fetched prefix, so unfetched (zero) bytes can't influence any finding.
- **Network:** any response other than `206` with the exact requested range aborts that repo, so a server that ignores Range can't stream a 30 GB file. Each run has a hard byte cap.

## Testing

`validate-local` is the test. Last results:
- 25 local model files (104 GB, 0.086% read): identical.
- 14 malicious structural fixtures from ModelSieve's suite (OOB, trailing payload, overlap, non-contiguous layout, duplicate keys, count and string bombs, a 300k-token header, safetensors OOB, gap, duplicate key and header bomb): identical.

## Known limitations

- One GGUF per repo. Split files use the first shard.
- GGUF headers over 96 MB are skipped (3 of 200 in the 2026-11-29 run).
- MLX scans the top-level files only, which is what loaders read.
- Pickle and native-binary stats come from file names only.
- `downloads` is Hugging Face's rolling counter at listing time.

## Troubleshooting

- **`HTTP 429`:** retried with backoff. Lower `--jobs`.
- **`run byte cap … reached`:** the remaining repos are recorded as skipped. Re-run with a higher `--cap-gb`; finished repos are not re-fetched.
- **`validate-local` mismatch:** do not run a study. The partial path differs from a full scan, so investigate first.

## Layout

```
study/
├── README.md      ← this file
├── REPORT.md      ← study write-up (aggregates only)
├── summary.json   ← aggregates behind REPORT.md (scanner 0.1.1, 2026-11-29)
└── hf_study.py    ← harness
~/.cache/modelsieve-study/<org>__<repo>@<sha>/   ← sparse header cache (5.5 GB for the 400-repo run)
~/.cache/modelsieve-study-out/                   ← results-*.jsonl, summary.json, triage-local.md, logs
```

## Design decisions

| Decision | Why |
|---|---|
| Sparse files plus the unmodified scanner | no second parser to keep in sync; the published scanner is exactly what was measured |
| Prove-then-materialise for GGUF | turns "partial file" from an approximation into an invariant |
| Anonymous requests, SHA-pinned | reproducible; your account isn't attached to scraping; gated content stays out |
| Rescan from cache after scanner fixes | numbers come from one frozen, released scanner version without re-downloading |
| Names only in `triage-local.md` | benign-but-flagged repos aren't singled out publicly; real malicious hits go through private disclosure first |
