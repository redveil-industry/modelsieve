#!/usr/bin/env python3
"""ModelSieve HF study: scan the most-downloaded GGUF / MLX repos on Hugging Face from header bytes only.

Never downloads weights. GGUF headers and safetensors headers are fetched with HTTP Range requests and
materialised as APFS/ext4 sparse files of the true size, so the unchanged ModelSieve scanner runs on them.
Unfetched bytes are never parsed: a GGUF header is only materialised after it parses completely inside the
fetched prefix. No --deep, no pickle content (counted from the file listing only). Anonymous requests only.

  python3 -I hf_study.py validate-local PATH...          # prove prefix path == full-file scan (no network)
  python3 -I hf_study.py run --kind gguf --top 10 --cap-gb 1
  python3 -I hf_study.py run --kind mlx  --top 10 --cap-gb 1
  python3 -I hf_study.py rescan                          # re-scan the cache with the current scanner (no network)
  python3 -I hf_study.py report                          # summary.json (aggregates) + triage-local.md (names, never publish)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: the scanner this study measured
import modelsieve as ms  # noqa: E402

API = "https://huggingface.co/api"
UA = "modelsieve-study/0.1"
CACHE = os.path.expanduser(os.environ.get("MS_STUDY_CACHE", "~/.cache/modelsieve-study"))  # outside any git repo
OUT = os.path.expanduser(os.environ.get("MS_STUDY_OUT", "~/.cache/modelsieve-study-out"))  # results name repos: keep out of git
GGUF_HEADER_CAP = 96 << 20          # give up (not scanned) if a GGUF header needs more than this
SMALL_CAP = 64 << 20                # fully fetched small files (configs, tokenizer.json, *.py)
FULL_FILES = {"config.json", "tokenizer_config.json", "chat_template.jinja", "chat_template.json", "processor_config.json",
              "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json", "tokenizer.json",
              "model.safetensors.index.json"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
SPLIT_LATER = re.compile(r"-0000[2-9]-of-|-000[1-9]\d-of-")


class NotScanned(Exception):
    pass


class Budget:
    def __init__(self, cap):
        self.cap, self.used, self.lock = cap, 0, threading.Lock()

    def charge(self, n):
        with self.lock:
            if self.used + n > self.cap:
                raise NotScanned(f"run byte cap {self.cap} reached")
            self.used += n


# ---------------------------------------------------------------- byte sources

class LocalSource:
    def __init__(self, path):
        self.path, self.size = path, os.path.getsize(path)

    def read(self, a, b):
        with open(self.path, "rb") as f:
            f.seek(a)
            return f.read(b - a)


class HttpSource:
    """Range reads against resolve/<sha>/<file>. Anything but a 206 with the exact requested span aborts."""

    def __init__(self, url, budget, size=None):
        self.url, self.budget, self.size = url, budget, size

    def read(self, a, b):
        if b <= a:
            return b""
        if b - a > GGUF_HEADER_CAP:
            raise NotScanned(f"single read of {b - a} bytes exceeds cap")
        self.budget.charge(b - a)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": UA})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise NotScanned(f"expected 206, got {r.status} (server ignored Range)")
                    m = re.match(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if not m or int(m.group(1)) != a or int(m.group(2)) != b - 1:
                        raise NotScanned(f"bad Content-Range {r.headers.get('Content-Range')!r}")
                    self.size = int(m.group(3))
                    data = r.read(b - a + 1)
                    if len(data) != b - a:
                        raise NotScanned(f"short read {len(data)} != {b - a}")
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise NotScanned(f"HTTP {e.code} (gated/private)")
                if e.code == 416:  # range beyond EOF: file shorter than asked
                    raise NotScanned("HTTP 416")
                if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise NotScanned(f"HTTP {e.code}")
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 3:
                    raise NotScanned(f"network: {e}")
            time.sleep(2 ** attempt * 2)


def api_get(path):
    req = urllib.request.Request(f"{API}/{path}", headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or attempt == 3:
                raise NotScanned(f"API HTTP {e.code} for {path}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 3:
                raise NotScanned(f"API network: {e}")
        time.sleep(2 ** attempt * 2)


# ---------------------------------------------------------------- partial-file materialisation

def gguf_prefix(src, first=4 << 20):
    """Smallest prefix that contains the whole GGUF header (KVs + tensor infos), proven by a bounded parse."""
    if src.size is None:
        src.read(0, 8)
    buf = b""
    n = min(src.size, first)
    while True:
        buf += src.read(len(buf), n)
        try:
            ms._parse_gguf(buf, len(buf), "probe", ms.Report(), {})
            return buf  # every byte the header parse touched lies inside buf
        except ms.BigEndian:
            return buf  # recognised from the first 8 bytes; scanner reports it as not analysed
        except ms.Malformed:
            if len(buf) >= src.size:
                return buf  # whole file fetched and still malformed: genuinely malformed, scan reports it
            if n >= GGUF_HEADER_CAP:
                raise NotScanned(f"GGUF header larger than {GGUF_HEADER_CAP} bytes")
            n = min(src.size, n * 2, GGUF_HEADER_CAP)


def st_prefix(src):
    if src.size is None:
        src.read(0, 8)
    head = src.read(0, 8)
    n = int.from_bytes(head, "little")
    if n > ms.ST_MAX_HEADER or 8 + n > src.size:
        return head  # scanner stops after these 8 bytes and reports it
    return head + src.read(8, 8 + n)


def materialise(path, prefix, size):
    with open(path, "wb") as f:
        f.write(prefix)
        f.truncate(size)  # sparse: unfetched bytes cost no disk and are never parsed (no --deep)


# ---------------------------------------------------------------- per-repo scan

def _norm(rep, root):
    """Repo-relative findings: the local cache path must never reach results (it would leak into the report)."""
    def clean(x):
        return x.replace(root + os.sep, "").replace(root, "").replace(CACHE, "<cache>").replace(os.path.expanduser("~"), "~")
    return [{"severity": f.severity, "check": f.check, "source": clean(f.source), "message": clean(f.message),
             "evidence": clean(f.evidence)} for f in rep.findings]


def template_hashes(target, is_gguf):
    tpls = ms.baseline_templates(target) if is_gguf else {t.name: t.text for t in ms.hf_templates(target, ms.Report())}
    return {name: hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest() for name, text in tpls.items()}


def scan_dir(rdir, kind, gguf_name=None):
    rep = ms.Report()
    if kind == "gguf":
        target = os.path.join(rdir, gguf_name)
        ms.scan_gguf(target, rep, False)
        hashes = template_hashes(target, True)
    else:
        ms.scan_hf_dir(rdir, rep, False)
        hashes = template_hashes(rdir, False)
    return _norm(rep, rdir), rep.coverage, hashes


QUANT_PREF = ["q4_k_m", "q4_k_s", "q5_k_m", "q6_k", "q8_0", "q4_0", "bf16", "f16"]


def pick_gguf(files):
    """Representative GGUF: first match in QUANT_PREF (the common user download), else the smallest.
    Split models: first shard only (it holds the KV metadata). mmproj (vision projector) files excluded."""
    cands = [f for f in files if f["path"].lower().endswith(".gguf") and "mmproj" not in os.path.basename(f["path"]).lower()
             and not SPLIT_LATER.search(f["path"])]
    for q in QUANT_PREF:
        hits = [f for f in cands if q in os.path.basename(f["path"]).lower()]
        if hits:
            return min(hits, key=lambda f: (f["path"].count("/"), f.get("size") or 0))
    return min(cands, key=lambda f: f.get("size") or 0) if cands else None


def fetch_repo(repo, kind, budget):
    info = api_get(f"models/{repo}")
    rec = {"repo": repo, "kind": kind, "sha": info.get("sha"), "downloads": info.get("downloads"),
           "pipeline_tag": info.get("pipeline_tag"), "library": info.get("library_name"), "gated": info.get("gated")}
    if info.get("gated") or info.get("private"):
        raise NotScanned("gated/private")
    sha = rec["sha"]
    tree = api_get(f"models/{repo}/tree/{sha}" + ("?recursive=true" if kind == "gguf" else ""))
    files = [f for f in tree if f.get("type") == "file"]
    dirs = [f["path"] for f in tree if f.get("type") == "directory"]
    names = [f["path"] for f in files]
    rec["listing"] = {
        "n_files": len(files),
        "pickle": sorted(n for n in names if os.path.splitext(n)[1].lower() in ms._PICKLE_EXT),
        "py": sorted(n for n in names if n.endswith(".py")),
        "native": sorted(n for n in names if os.path.splitext(n)[1].lower() in ms._BINARY_EXT),
        "gguf": sum(n.lower().endswith(".gguf") for n in names),
        "safetensors": sum(n.endswith(".safetensors") for n in names),
        "dirs": dirs,
    }
    rdir = os.path.join(CACHE, repo.replace("/", "__") + "@" + sha)
    os.makedirs(rdir, exist_ok=True)
    base = f"https://huggingface.co/{urllib.parse.quote(repo)}/resolve/{sha}/"
    fetched = 0

    def full(name, size):
        nonlocal fetched
        if size and size > SMALL_CAP:
            return
        p = os.path.join(rdir, name)
        if not os.path.exists(p):
            data = HttpSource(base + urllib.parse.quote(name), budget, size).read(0, size) if size else b""
            with open(p, "wb") as fh:
                fh.write(data)
            fetched += len(data)

    if kind == "gguf":
        g = pick_gguf(files)
        if not g:
            raise NotScanned("no main-model .gguf at top level")
        rpath = g["path"]  # may sit in a subfolder; remote path is quoted per segment, local name is the basename only
        name = os.path.basename(rpath)
        if not SAFE_NAME.match(name) or any(not SAFE_NAME.match(seg) for seg in rpath.split("/")):
            raise NotScanned(f"unsafe file path {rpath!r}")
        p = os.path.join(rdir, name)
        if not os.path.exists(p):
            src = HttpSource(base + "/".join(urllib.parse.quote(seg) for seg in rpath.split("/")), budget, g.get("size"))
            pre = gguf_prefix(src)
            materialise(p, pre, src.size)
            fetched += len(pre)
        rec["scanned_file"] = name
        rec["scanned_path"] = rpath
        rec["gguf_size"] = g.get("size")
    else:
        for f in files:
            name = f["path"]
            if not SAFE_NAME.match(name):
                continue  # untrusted listing: never write anything that is not a plain basename
            if name in FULL_FILES or (name.endswith(".py") and (f.get("size") or 0) <= 1 << 20):
                full(name, f.get("size") or 0)
            elif name.endswith(".safetensors"):
                p = os.path.join(rdir, name)
                if not os.path.exists(p):
                    src = HttpSource(base + urllib.parse.quote(name), budget, f.get("size"))
                    pre = st_prefix(src)
                    materialise(p, pre, src.size)
                    fetched += len(pre)
        if "additional_chat_templates" in dirs:
            sub = api_get(f"models/{repo}/tree/{sha}/additional_chat_templates")
            os.makedirs(os.path.join(rdir, "additional_chat_templates"), exist_ok=True)
            for f in sub:
                bn = os.path.basename(f["path"])
                if f.get("type") == "file" and SAFE_NAME.match(bn) and bn.endswith(".jinja"):
                    full(f"additional_chat_templates/{bn}", f.get("size") or 0)
    rec["bytes_fetched"] = fetched
    with open(os.path.join(rdir, "_meta.json"), "w") as fh:
        json.dump(rec, fh)
    return rec, rdir


def study_one(repo, kind, budget):
    t0 = time.time()
    try:
        rec, rdir = fetch_repo(repo, kind, budget)
        rec["findings"], rec["coverage"], rec["templates"] = scan_dir(rdir, kind, rec.get("scanned_file"))
        rec["status"] = "scanned"
    except NotScanned as e:
        rec = {"repo": repo, "kind": kind, "status": "skipped", "reason": str(e)}
    except Exception as e:  # noqa: BLE001 - one hostile/odd repo must not stop the run
        rec = {"repo": repo, "kind": kind, "status": "error", "reason": f"{type(e).__name__}: {e}"}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    budget = Budget(int(a.cap_gb * (1 << 30)))
    listing = api_get(f"models?filter={a.kind}&sort=downloads&direction=-1&limit={a.top}")
    repos = [m["id"] for m in listing]
    out = os.path.join(OUT, f"results-{a.kind}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(line)["repo"] for line in open(out)}
    todo = [r for r in repos if r not in done]
    print(f"{a.kind}: {len(repos)} listed, {len(done)} already in results, {len(todo)} to scan; cap {a.cap_gb} GB", flush=True)
    with open(out, "a") as fh, ThreadPoolExecutor(a.jobs) as ex:
        for i, rec in enumerate(ex.map(lambda r: study_one(r, a.kind, budget), todo), 1):
            rec["rank"] = repos.index(rec["repo"]) + 1
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            worst = max((ms.RANK[f["severity"]] for f in rec.get("findings", []) if f["severity"] != "INFO"), default=None)
            print(f"[{i}/{len(todo)}] {rec['status']:<8} {rec['repo']:<60} "
                  f"{(ms.SEVERITIES[worst] if worst is not None else '-'):<8} {rec.get('reason', '')[:60]}  "
                  f"budget {budget.used / (1 << 20):.0f} MB", flush=True)


def cmd_rescan(a):
    """Re-scan every cached repo with the current scanner. No network."""
    for kind in ("gguf", "mlx"):
        path = os.path.join(OUT, f"results-{kind}.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(line) for line in open(path)]
        for rec in recs:
            if rec.get("status") != "scanned":
                continue
            rdir = os.path.join(CACHE, rec["repo"].replace("/", "__") + "@" + rec["sha"])
            rec["findings"], rec["coverage"], rec["templates"] = scan_dir(rdir, kind, rec.get("scanned_file"))
        with open(path, "w") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")
        print(f"rescanned {kind}: {sum(r.get('status') == 'scanned' for r in recs)} repos")


# ---------------------------------------------------------------- aggregation (no network)

def cmd_report(a):
    """summary.json + summary.md (aggregates only, no repo names) and triage-local.md (HIGH+ with names; never publish)."""
    import collections
    summary, triage = {"scanner_version": ms.VERSION}, []
    for kind in ("gguf", "mlx"):
        path = os.path.join(OUT, f"results-{kind}.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(line) for line in open(path)]
        sc = [r for r in recs if r.get("status") == "scanned"]
        skip = collections.Counter(re.sub(r"\d+", "N", r.get("reason", "?")) for r in recs if r.get("status") != "scanned")
        chat = [r for r in sc if r.get("templates")]
        uniq = {h for r in chat for h in r["templates"].values()}
        per_check, per_check_tpl = collections.Counter(), collections.defaultdict(set)
        worst = collections.Counter()
        for r in sc:
            seen = set()
            w = max((ms.RANK[f["severity"]] for f in r["findings"] if f["severity"] != "INFO"), default=None)
            worst[ms.SEVERITIES[w] if w is not None else "none"] += 1
            for f in r["findings"]:
                if f["severity"] == "INFO":
                    continue
                key = f"{f['severity']} {f['check']}"
                if key not in seen:
                    per_check[key] += 1
                    seen.add(key)
                if f["check"].startswith("template.") and r.get("templates"):
                    per_check_tpl[key] |= set(r["templates"].values())
                if ms.RANK[f["severity"]] >= ms.RANK["HIGH"]:
                    triage.append((kind, r["repo"], r.get("sha"), f))
        lst = [r.get("listing", {}) for r in sc]
        summary[kind] = {
            "listed": len(recs), "scanned": len(sc), "skipped": dict(skip),
            "with_chat_template": len(chat), "unique_templates": len(uniq),
            "worst_severity": dict(worst),
            "repos_per_check": dict(per_check.most_common()),
            "unique_templates_per_template_check": {k: len(v) for k, v in per_check_tpl.items()},
            "repos_with_pickle_files": sum(bool(x.get("pickle")) for x in lst),
            "repos_with_py_files": sum(bool(x.get("py")) for x in lst),
            "repos_with_native_binaries": sum(bool(x.get("native")) for x in lst),
            "bytes_fetched": sum(r.get("bytes_fetched", 0) for r in sc),
            "rank_range_scanned": [min((r.get("rank", 0) for r in sc), default=0), max((r.get("rank", 0) for r in sc), default=0)],
        }
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(OUT, "triage-local.md"), "w") as fh:  # names repos: local triage only, never publish
        fh.write("# HIGH+ findings for triage (LOCAL ONLY: names repos; never publish)\n\n")
        for kind, repo, sha, f in triage:
            fh.write(f"- [{kind}] {repo}@{(sha or '')[:12]} {f['severity']} {f['check']} :: {f['source']}\n  {f['evidence'][:300]}\n")
    print(json.dumps(summary, indent=2))
    print(f"triage items (HIGH+): {len(triage)} -> {os.path.join(OUT, 'triage-local.md')}")


# ---------------------------------------------------------------- validation (no network)

def _sig(findings):
    return sorted((f["severity"], f["check"], os.path.basename(f["source"].split("::")[0]), f["source"].split("::", 1)[-1] if "::" in f["source"] else "",
                   f["message"], f["evidence"]) for f in findings)


def cmd_validate_local(a):
    """Prefix+sparse path must give exactly the findings of a full-file scan."""
    files = []
    for p in a.paths:
        for dp, _, fns in os.walk(os.path.expanduser(p)):
            files += [os.path.join(dp, f) for f in fns if f.lower().endswith((".gguf", ".safetensors"))]
    ok = bad = skipped = 0
    fetched = total = 0
    with tempfile.TemporaryDirectory() as td:
        for path in sorted(set(files)):
            if not os.path.isfile(path):
                skipped += 1
                continue
            full = ms.Report()
            is_gguf = path.lower().endswith(".gguf")
            (ms.scan_gguf if is_gguf else lambda p, r, d: ms.scan_safetensors(p, r, d))(path, full, False)
            src = LocalSource(path)
            try:
                pre = gguf_prefix(src) if is_gguf else st_prefix(src)
            except NotScanned as e:
                print(f"NOT SCANNED {path}: {e}")
                skipped += 1
                continue
            tgt = os.path.join(td, os.path.basename(path))
            materialise(tgt, pre, src.size)
            part = ms.Report()
            (ms.scan_gguf if is_gguf else lambda p, r, d: ms.scan_safetensors(p, r, d))(tgt, part, False)
            same = _sig(_norm(full, os.path.dirname(path))) == _sig(_norm(part, td)) and full.coverage == part.coverage
            if is_gguf:
                same = same and ms.baseline_templates(path) == ms.baseline_templates(tgt)
            ok += same
            bad += not same
            fetched += len(pre)
            total += src.size
            if not same:
                print(f"MISMATCH {path}")
            os.remove(tgt)
    print(f"validate-local: {ok} identical, {bad} mismatched, {skipped} skipped; prefix bytes {fetched / (1 << 20):.1f} MB "
          f"of {total / (1 << 30):.1f} GB ({100 * fetched / max(total, 1):.3f}%)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate-local")
    v.add_argument("paths", nargs="+")
    r = sp.add_parser("run")
    r.add_argument("--kind", choices=["gguf", "mlx"], required=True)
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--cap-gb", type=float, default=1.0, help="hard cap on bytes fetched in this run")
    r.add_argument("--jobs", type=int, default=4)
    sp.add_parser("rescan")
    sp.add_parser("report")
    a = ap.parse_args()
    return {"validate-local": cmd_validate_local, "run": cmd_run, "rescan": cmd_rescan, "report": cmd_report}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
