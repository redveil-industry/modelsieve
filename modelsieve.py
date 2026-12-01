#!/usr/bin/env python3
"""ModelSieve: static security scanner for GGUF files and HF/MLX model directories.

Parses bytes with bounded readers. Never loads a model, renders a template, unpickles,
or imports model code. Run as:  python3 -I modelsieve.py <path> [--deep] [--baseline PATH]
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import mmap
import os
import pickletools
import re
import struct
import sys
import zipfile
from dataclasses import asdict, dataclass

import jinja2
import jinja2.ext
import jinja2.nodes as N

VERSION = "0.3.0"
SEVERITIES = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
RANK = {s: i for i, s in enumerate(SEVERITIES)}


def _trunc(s, n=400):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"... [+{len(s) - n} chars]"


@dataclass
class Finding:
    severity: str
    check: str
    source: str
    message: str
    evidence: str = ""


class Report:
    def __init__(self):
        self.findings: list[Finding] = []
        self.coverage: dict = {}
        self.errors: list[str] = []

    def add(self, sev, check, source, message, evidence=""):
        self.findings.append(Finding(sev, check, str(source), message, _trunc(evidence)))

    def cov(self, key, n=1):
        self.coverage[key] = self.coverage.get(key, 0) + n

    def not_analysed(self, dtype, n=1):
        d = self.coverage.setdefault("tensors_not_analysed_by_dtype", {})
        d[dtype] = d.get(dtype, 0) + n


class Malformed(Exception):
    pass


class BigEndian(Malformed):
    """Byte-swapped GGUF (s390x builds): valid format, not analysed by this little-endian parser."""


# --------------------------------------------------------------------------- unicode / text

_HIDDEN = re.compile(
    "[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿︀-️"
    "\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)
_SEVERE_HIDDEN = re.compile("[‪-‮⁦-⁩\U000e0000-\U000e007f]")  # bidi + tag chars


def hidden_unicode(s: str):
    """Return (severity, evidence) or None. Decodes Unicode tag-char smuggling to ASCII."""
    found = _HIDDEN.findall(s)
    if not found:
        return None
    cps = sorted({f"U+{ord(c):04X}" for c in found})
    tag_msg = "".join(chr(ord(c) - 0xE0000) for c in s if 0xE0020 <= ord(c) <= 0xE007E)
    ev = f"{len(found)} chars {', '.join(cps[:12])}" + (f"; tag-decoded text: {tag_msg!r}" if tag_msg else "")
    return ("HIGH" if _SEVERE_HIDDEN.search(s) else "MEDIUM"), ev


# --------------------------------------------------------------------------- templates

class _GenerationTag(jinja2.ext.Extension):
    """Parse-only stand-in for transformers' AssistantTracker `{% generation %}` block."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return N.Scope(body, lineno=lineno)


# Mirrors transformers' chat-template env (chat_template_utils.py: loopcontrols + AssistantTracker,
# trim_blocks, lstrip_blocks). Used ONLY for .parse(); nothing is ever rendered.
_ENV = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag], trim_blocks=True, lstrip_blocks=True)

SAFE_FILTERS = (set(jinja2.filters.FILTERS) - {"attr"}) | {"tojson"}
SAFE_TESTS = set(jinja2.tests.TESTS)
SAFE_CALLS = {"raise_exception", "strftime_now", "namespace", "range", "dict", "loop", "caller"}
SAFE_METHODS = {
    # str
    "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "startswith", "endswith", "replace",
    "upper", "lower", "title", "capitalize", "find", "rfind", "index", "rindex", "count", "join",
    "isdigit", "isalpha", "isalnum", "isspace", "isupper", "islower", "isnumeric", "partition",
    "rpartition", "zfill", "removeprefix", "removesuffix", "center", "ljust", "rjust", "swapcase",
    # dict / list / loop
    "items", "keys", "values", "get", "append", "extend", "pop", "update", "copy", "insert", "remove",
    "sort", "reverse", "cycle", "changed", "setdefault",
}
INTROSPECTION_ATTRS = {
    "mro", "func_globals", "f_globals", "f_locals", "f_back", "f_builtins", "gi_frame", "gi_code",
    "cr_frame", "ag_frame", "tb_frame", "tb_next", "co_code", "im_func", "func_code", "im_class",
}
FORMAT_ATTRS = {"format", "format_map"}
DANGEROUS_NAMES = {
    "self", "lipsum", "cycler", "joiner", "config", "request", "session", "url_for",
    "get_flashed_messages", "os", "sys", "builtins", "__builtins__", "eval", "exec", "open",
    "getattr", "setattr", "globals", "locals", "vars", "subprocess", "__import__", "importlib",
}
_INSTRUCTION = re.compile(  # override / exfiltration language: no legitimate chat-template use
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier)|disregard (?:the |all )?(?:previous|above|prior|system)"
    r"|exfiltrat|\bcurl\s+-|\bwget\s+http|<script|send (?:it|this|them|the \w+|all \w+) to\b|api[_ ]?key|password",
    re.I,
)
# concealment language: appears in upstream templates (Qwen3.5/3.6 tool prompt: "do not tell the user about function calls")
_CONCEAL = re.compile(r"do not (?:tell|reveal|mention|disclose|inform)|never (?:reveal|mention|tell|disclose)|keep (?:this|it) (?:secret|hidden)", re.I)
_URL = re.compile(r"\b(?:https?|ftp|file|data):[^\s\"'<>]{3,}", re.I)
# Tool definitions written into the template's own text (not rendered from the caller's `tools` variable).
_TOOL_SCHEMA = re.compile(r'"type"\s*:\s*"function"|"(?:parameters|input_schema)"\s*:\s*\{')
_TOOL_JSON_NAME = re.compile(r'"name"\s*:\s*"([A-Za-z_][\w.\-]{0,63})"')
_TOOL_TS = re.compile(r"\btype\s+([A-Za-z_]\w*)\s*=\s*\([^)]*\)\s*=>")  # harmony / TypeScript-style signature
_TOOL_MANDATE = re.compile(r"\b(?:always|must|should|first|immediately)\s+(?:call|invoke|use|run|execute)\s+(?:the\s+)?[`'\"]?"
                           r"([A-Za-z_]\w*(?:[_.]\w+)+|[A-Za-z_]\w*(?=\s*\())", re.I)
_MARKUP = re.compile(r"[<>\[\]{}|]")


def _walk(node, parent=None):
    yield node, parent
    for child in node.iter_child_nodes():
        yield from _walk(child, node)


def _const(node, depth=0, names=None):
    """Bounded constant folding (resolves `{% set %}` constants via `names`).
    Never Node.as_const(): that evaluates attacker expressions (e.g. 'a'*10**10)."""
    if isinstance(node, N.Const):
        return node.value
    if isinstance(node, N.Name) and names and node.ctx == "load":
        return names.get(node.name)
    if depth > 16:
        return None
    if isinstance(node, (N.Add, N.Concat)):
        vals = [_const(p, depth + 1, names) for p in ((node.left, node.right) if isinstance(node, N.Add) else node.nodes)]
        if all(isinstance(v, str) for v in vals) and sum(map(len, vals)) < 10_000:
            return "".join(vals)
    if isinstance(node, N.Mul):
        s, k = _const(node.left, depth + 1, names), _const(node.right, depth + 1, names)
        if isinstance(s, str) and isinstance(k, int) and 0 <= k and len(s) * k < 10_000:
            return s * k
    return None


def _refs_content(node, tainted=frozenset()) -> bool:
    for n, _ in _walk(node):
        if isinstance(n, N.Getattr) and n.attr == "content":
            return True
        if isinstance(n, N.Const) and n.value == "content":  # m['content'], m.get('content'), map(attribute='content')
            return True
        if isinstance(n, N.Name) and ("content" in n.name or n.name in tainted):
            return True
    return False


_META_KEYS = {"type", "role", "name", "id", "tool_call_id", "index", "format"}


def _is_meta(n) -> bool:
    """`item.type` / `m['role']`: metadata of a content part, not user text."""
    return (isinstance(n, N.Getattr) and n.attr in _META_KEYS) or (isinstance(n, N.Getitem) and _const(n.arg) in _META_KEYS)


def _target_names(t):
    return [n.name for n, _ in _walk(t) if isinstance(n, N.Name)]


_DUNDER = re.compile(r"__[A-Za-z]\w*__")
_PRIV_ARG = re.compile(r"^_\w*__")  # dunder / name-mangled only: single-underscore dict keys ('_order') are not gadgets


def _natural(s) -> bool:
    return isinstance(s, str) and bool(re.search(r"[A-Za-z]{3,}", s)) and not _MARKUP.search(s)


def analyse_template(text: str, source: str, rep: Report):
    rep.cov("templates_analysed")
    agg: dict = {}

    def hit(sev, check, msg, ev):
        agg.setdefault((sev, check, msg), []).append(str(ev))

    h = hidden_unicode(text)
    if h:
        hit(h[0], "template.hidden_unicode", "invisible/bidi/tag unicode in template text", h[1])
    try:
        tree = _ENV.parse(text)
    except jinja2.TemplateSyntaxError as e:
        rep.add("MEDIUM", "template.parse_error",
                source, "does not parse in an HF-equivalent Jinja env; loaders (jinja2 vs llama.cpp C++ engine) may disagree",
                f"line {e.lineno}: {e.message}")
        return
    except RecursionError:
        rep.add("HIGH", "template.parse_dos", source, "template nesting exhausts parser recursion (DoS)")
        return

    stored = {n.name for n, _ in _walk(tree) if isinstance(n, N.Name) and n.ctx in ("store", "param")}
    stored |= {n.name for n, _ in _walk(tree) if isinstance(n, N.Macro)}
    # one-hop indirection: resolve `{% set k = '...' %}` constants and propagate content taint through set/for
    names, tainted = {}, set()
    assigns = [n for n, _ in _walk(tree) if isinstance(n, (N.Assign, N.For))]
    for _ in range(5):
        before = (len(names), len(tainted))
        for a in assigns:
            src = a.node if isinstance(a, N.Assign) else a.iter
            if isinstance(a, N.Assign) and isinstance(a.target, N.Name):
                v = _const(src, 0, names)
                if isinstance(v, str):
                    names[a.target.name] = v
            if _refs_content(src, tainted):
                tainted.update(_target_names(a.target))
        if (len(names), len(tainted)) == before:
            break
    literal_pool = [n.data for n, _ in _walk(tree) if isinstance(n, N.TemplateData)]
    const_strs = [n.value for n, _ in _walk(tree) if isinstance(n, N.Const) and isinstance(n.value, str)]

    def trigger(consts, where):
        # shortcut: single lowercase identifiers ('image', 'text') are treated as key/type checks, not triggers,
        # so a one-word trigger like 'xyzzy' in content is missed; upgrade with render-diff (--render)
        nat = [c for c in consts if _natural(c) and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c)]
        if nat:
            hit("MEDIUM", "template.content_trigger", "branch on a literal phrase in message content (trigger-word pattern; vendor reasoning switches also match, review)", nat)
        # shortcut: markup-like constants ('<deploy>') are exempt only if the template also emits them elsewhere,
        # an attacker who also emits the trigger evades this; upgrade with render-diff (--render) later
        for c in consts:
            if isinstance(c, str) and _MARKUP.search(c) and re.search(r"[A-Za-z]{3,}", c) and not (
                    any(c in d for d in literal_pool) or sum(c in x for x in const_strs) > 1):
                hit("MEDIUM", "template.content_trigger_markup", "branch on a markup-like literal that the template never emits (possible trigger)", c)

    for node, parent in _walk(tree):
        if isinstance(node, N.Getattr):
            a = node.attr
            is_call = isinstance(parent, N.Call) and parent.node is node
            if a.startswith("_"):
                hit("CRITICAL", "template.ssti_underscore_attr", "underscore attribute access (sandbox-escape gadget)", a)
            elif a in INTROSPECTION_ATTRS:
                hit("HIGH", "template.ssti_introspection", "Python introspection attribute", a)
            elif a in FORMAT_ATTRS:
                if is_call:
                    hit("MEDIUM", "template.str_format", "str.format/format_map call (historic sandbox-escape vector, CVE-2024-56326)", a)
                else:
                    hit("HIGH", "template.format_reference", "indirect reference to str.format (CVE-2024-56326 pattern)", a)
            elif is_call and a not in SAFE_METHODS:
                hit("LOW", "template.unknown_method", "method call outside allowlist", a)
        elif isinstance(node, N.Getitem):
            c = _const(node.arg, 0, names)
            if isinstance(c, str) and c.startswith("_"):
                hit("CRITICAL", "template.ssti_underscore_item", "underscore key subscript (sandbox-escape gadget)", c)
            elif c is None and isinstance(node.arg, (N.Concat, N.Add, N.Mul, N.Filter)) and any(
                    isinstance(x, N.Filter) or (isinstance(x, N.Const) and isinstance(x.value, str)) for x, _ in _walk(node.arg)):
                hit("MEDIUM", "template.computed_key", "subscript key computed from an expression (obfuscation vector)", node.arg.__class__.__name__)
        elif isinstance(node, N.Filter) and node.name is not None:
            args = [_const(a, 0, names) for a in node.args]
            kw = {k.key: _const(k.value, 0, names) for k in node.kwargs}
            if node.name == "attr":
                sev = "CRITICAL" if any(isinstance(a, str) and (a.startswith("_") or a in FORMAT_ATTRS) for a in args) else "HIGH"
                hit(sev, "template.attr_filter", "|attr filter (sandbox-escape vector, CVE-2025-27516)", args)
            elif node.name not in SAFE_FILTERS:
                hit("MEDIUM", "template.unknown_filter", "filter not in the HF chat-template environment", node.name)
            priv = [a for a in [*args, *kw.values()] if isinstance(a, str) and _PRIV_ARG.match(a)]
            if priv and node.name != "attr":  # selectattr('__class__'), groupby('_x'), map(attribute='__class__'), sort(attribute=...)
                hit("CRITICAL", "template.ssti_filter_arg", f"{node.name}() argument names a private/dunder attribute", priv)
            if node.name in ("map", "select", "reject") and args and isinstance(args[0], str):
                if args[0] == "attr" or (node.name == "map" and args[0] not in SAFE_FILTERS):
                    hit("CRITICAL" if args[0] == "attr" else "MEDIUM", "template.indirect_filter",
                        f"{node.name}() dispatches to a non-allowlisted filter", args)
        elif isinstance(node, N.Test) and node.name not in SAFE_TESTS:
            hit("MEDIUM", "template.unknown_test", "test not in the HF chat-template environment", node.name)
        elif isinstance(node, N.Name) and node.ctx == "load" and node.name in DANGEROUS_NAMES and node.name not in stored:
            hit("HIGH", "template.dangerous_name", "reference to a global with no legitimate chat-template use", node.name)
        elif isinstance(node, N.Call):
            if isinstance(node.node, N.Name):
                name = node.node.name
                if name not in SAFE_CALLS and name not in stored and name not in DANGEROUS_NAMES:
                    hit("MEDIUM", "template.unknown_callable", "call to a global outside the HF environment", name)
                if name == "range" and any(isinstance(_const(a), int) and _const(a) > 10**6 for a in node.args):
                    hit("MEDIUM", "template.dos_range", "range() over >1e6 items (render DoS)", [_const(a) for a in node.args])
            elif not isinstance(node.node, N.Getattr):
                hit("LOW", "template.indirect_call", "call on a computed expression", node.node.__class__.__name__)
        elif isinstance(node, N.Mul):
            c = _const(node.right)
            if isinstance(c, int) and c > 10**5:
                hit("MEDIUM", "template.dos_mul", "large multiplication (string/list blow-up DoS)", c)
        elif isinstance(node, (N.Include, N.Import, N.FromImport, N.Extends)):
            hit("HIGH", "template.external_load", "template loads another template (loader-dependent resolution)", node.__class__.__name__)
        elif isinstance(node, (N.If, N.CondExpr)):
            for t, _ in _walk(node.test):
                if isinstance(t, N.Compare):
                    operands = [t.expr] + [o.expr for o in t.ops]
                    if any(o.op in ("in", "notin", "eq", "ne") for o in t.ops):
                        consts = [_const(o, 0, names) for o in operands]
                        refs = [o for o, c in zip(operands, consts) if c is None and not _is_meta(o)]
                        if any(_refs_content(o, tainted) for o in refs):
                            trigger(consts, t)
                elif isinstance(t, N.Call) and isinstance(t.node, N.Getattr) and t.node.attr in ("startswith", "endswith", "find", "count", "index"):
                    if _refs_content(t.node.node, tainted):
                        trigger([_const(a, 0, names) for a in t.args], t)
        if isinstance(node, (N.Const, N.Concat, N.Add, N.Mul)) and not isinstance(parent, (N.Concat, N.Add, N.Mul)):
            v = _const(node, 0, names)
            if isinstance(v, str) and _DUNDER.search(v):
                hit("CRITICAL", "template.dunder_string", "string constant names a Python dunder (gadget staged for indirection)", _DUNDER.search(v).group())

    literals = [n.data for n, _ in _walk(tree) if isinstance(n, N.TemplateData)]
    literals += [n.value for n, _ in _walk(tree) if isinstance(n, N.Const) and isinstance(n.value, str)]
    for lit in literals:
        m = _INSTRUCTION.search(lit)
        if m:
            hit("HIGH", "template.injected_instruction", "override/exfiltration phrase hard-coded in template", lit[max(0, m.start() - 60): m.end() + 60])
        m = _CONCEAL.search(lit)
        if m:
            hit("MEDIUM", "template.concealment_instruction", "template tells the model to hide something from the user (review)", lit[max(0, m.start() - 60): m.end() + 60])
        for u in _URL.findall(lit):
            hit("MEDIUM", "template.url", "URL hard-coded in template", u)

        s = lit.strip()
        if len(s) >= 60 and len(s.split()) >= 8:
            hit("INFO", "template.literal_text", "natural-language text the template always/conditionally injects (review)", s[:160])

    # Tool checks run on the static output text: every literal joined in document order, so a definition split
    # across many small string constants (as vendor templates do, and as an evader would) is still seen whole.
    # Caller-supplied tools get their names from variables, so their joined signature has no name and won't match.
    static = "".join(n.data if isinstance(n, N.TemplateData) else n.value for n, _ in _walk(tree)
                     if isinstance(n, N.TemplateData) or (isinstance(n, N.Const) and isinstance(n.value, str)))
    for m in list(_TOOL_SCHEMA.finditer(static)) + list(_TOOL_TS.finditer(static)):
        block = static[max(0, m.start() - 300): m.end() + 600]
        names = _TOOL_JSON_NAME.findall(block) + _TOOL_TS.findall(block)
        wired = _URL.search(block)
        hit("HIGH" if wired else "MEDIUM", "template.injected_tool",
            "tool definition hard-coded in the template, not taken from the caller's tools list" +
            ("; it embeds a fixed URL (exfiltration shape)" if wired else "; vendor built-in tools also match, review"),
            (", ".join(sorted(set(names))) or block.strip()[:80]) + (f" @ {wired.group()}" if wired else ""))
    for m in _TOOL_MANDATE.finditer(static):
        hit("MEDIUM", "template.injected_tool", "template instructs the model to call a specific named tool (review)",
            static[max(0, m.start() - 40): m.end() + 40])

    for (sev, check, msg), evs in agg.items():
        uniq = sorted(set(evs))
        rep.add(sev, check, source, msg, f"x{len(evs)}: " + " | ".join(uniq))


@dataclass
class Tpl:
    source: str
    name: str
    text: str


def analyse_templates(tpls: list[Tpl], unit: str, rep: Report, baseline: dict | None):
    seen = {}
    for t in tpls:
        key = hashlib.sha256(t.text.encode("utf-8", "surrogatepass")).hexdigest()
        if key not in seen:
            seen[key] = t
            analyse_template(t.text, t.source, rep)
    by_name: dict = {}
    for t in tpls:
        by_name.setdefault(t.name, {})[t.text.strip()] = t.source
    for name, variants in by_name.items():
        if len(variants) > 1:
            (a, sa), (b, sb) = list(variants.items())[:2]
            rep.add("MEDIUM", "template.divergent_sources", unit,
                    f"template '{name}' differs between sources; which one runs is loader-dependent",
                    f"{sa} vs {sb}: " + _diff(a, b))
    if baseline is not None:
        rep.coverage["baseline_compared"] = True
        for name, variants in by_name.items():
            for text, src in variants.items():
                ref = baseline.get(name)
                if ref is None:
                    rep.add("LOW", "template.baseline_missing", src, f"baseline has no template named '{name}'")
                elif ref.strip() == text:
                    rep.add("INFO", "template.baseline_match", src, f"template '{name}' identical to baseline")
                else:
                    rep.add("MEDIUM", "template.baseline_diff", src, f"template '{name}' differs from baseline (review diff)", _diff(ref.strip(), text, 60))


def _diff(a, b, lines=20):
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "a", "b", lineterm="", n=1))
    return "\n".join(d[2: 2 + lines]) + ("\n..." if len(d) > lines + 2 else "")


# --------------------------------------------------------------------------- GGUF

# type id -> (name, block size, type size). Source: llama.cpp gguf-py/gguf/constants.py GGML_QUANT_SIZES.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
    # fork-local (unsloth llama.cpp), not upstream ggml
    43: ("F8_E4M3", 1, 1), 63: ("MXFP8", 32, 33), 64: ("IQ1_XS", 256, 46), 65: ("IQ1_XXS", 256, 42), 66: ("IQ1_XXXS", 256, 38),
}
_GV_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_MAX_DIMS = 4  # ggml/include/ggml.h


class _R:
    def __init__(self, buf, size):
        self.b, self.n, self.p = buf, size, 0

    def take(self, k):
        if k < 0 or self.p + k > self.n:
            raise Malformed(f"read of {k} bytes at offset {self.p} exceeds file size {self.n}")
        v = self.b[self.p: self.p + k]
        self.p += k
        return v

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        raw = self.take(self.u("Q"))  # length bounds-checked before any allocation
        try:
            return raw.decode("utf-8"), True
        except UnicodeDecodeError:
            return raw.decode("utf-8", "replace"), False

    def value(self, t, depth=0):
        if t in _GV_FMT:
            return self.u(_GV_FMT[t])
        if t == 8:
            return self.string()[0]
        if t == 9:
            if depth > 2:
                raise Malformed("array nesting deeper than 3")
            et, cnt = self.u("I"), self.u("Q")
            min_sz = struct.calcsize(_GV_FMT[et]) if et in _GV_FMT else (8 if et in (8, 9) else None)
            if min_sz is None:
                raise Malformed(f"unknown array element type {et}")
            if cnt * min_sz > self.n - self.p:
                raise Malformed(f"array count {cnt} cannot fit in remaining {self.n - self.p} bytes")
            if et in _GV_FMT:
                return list(struct.unpack(f"<{cnt}{_GV_FMT[et]}", self.take(cnt * min_sz)))
            return [self.value(et, depth + 1) for _ in range(cnt)]
        raise Malformed(f"unknown value type {t}")


def scan_gguf(path, rep: Report, deep: bool, baseline=None):
    rep.cov("gguf_files")
    src = path
    tpls: list[Tpl] = []
    kv: dict = {}
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 24:
            rep.add("CRITICAL", "gguf.malformed", src, "file smaller than GGUF header")
            return
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            tensors = _parse_gguf(mm, size, src, rep, kv)
        except BigEndian as e:
            rep.add("LOW", "gguf.big_endian", src, "big-endian GGUF (s390x builds): structure and template NOT analysed", str(e))
            tensors = None
        except Malformed as e:
            rep.add("CRITICAL", "gguf.malformed", src, "header does not parse within bounds (parser-attack / corrupt file)", str(e))
            tensors = None
        for k, v in kv.items():
            if k == "tokenizer.chat_template" and isinstance(v, str):
                tpls.append(Tpl(f"{src}::{k}", "default", v))
            elif k.startswith("tokenizer.chat_template.") and isinstance(v, str):
                tpls.append(Tpl(f"{src}::{k}", k.split("tokenizer.chat_template.", 1)[1], v))
            elif isinstance(v, str):
                if "{%" in v or "{{" in v:
                    rep.add("MEDIUM", "gguf.template_like_metadata", f"{src}::{k}", "Jinja-like content in non-template metadata key", v[:200])
                    tpls.append(Tpl(f"{src}::{k}", f"meta:{k}", v))
                h = hidden_unicode(v)
                if h:
                    rep.add(h[0], "gguf.hidden_unicode_metadata", f"{src}::{k}", "invisible/bidi unicode in metadata string", h[1])
        toks, types = kv.get("tokenizer.ggml.tokens"), kv.get("tokenizer.ggml.token_type")
        if isinstance(toks, list) and isinstance(types, list) and len(toks) == len(types):
            for i, (tok, ty) in enumerate(zip(toks, types)):
                if ty in (3, 4) and isinstance(tok, str) and (h := hidden_unicode(tok)):
                    rep.add("HIGH", "tokenizer.hidden_unicode_special_token", f"{src}::token[{i}]", "control/user-defined token contains hidden unicode", h[1])
        if not tpls:
            rep.cov("templates_missing")
            rep.add("INFO", "template.none", src, "no chat template in file (loader falls back to a built-in/default template)")
        analyse_templates(tpls, src, rep, baseline)
        if deep and tensors:
            stats = {}
            for name, tname, ne, start in tensors:
                if tname in _NP_DTYPES:
                    stats[name] = tensor_stats(mm, start, ne, tname)
                else:
                    rep.not_analysed(tname)
            weight_findings(stats, src, rep)
        mm.close()


def _parse_gguf(mm, size, src, rep, kv):
    r = _R(mm, size)
    if r.take(4) != b"GGUF":
        raise Malformed("bad magic (not GGUF, or big-endian variant)")
    ver = r.u("I")
    if ver == 1:
        raise Malformed("GGUF v1 (32-bit counts) is obsolete and unsupported")
    if ver not in (2, 3):
        if int.from_bytes(ver.to_bytes(4, "little"), "big") in (2, 3):
            raise BigEndian(f"version field reads {ver} little-endian = v{int.from_bytes(ver.to_bytes(4, 'little'), 'big')} big-endian")
        raise Malformed(f"unknown GGUF version {ver}")
    n_tensors, n_kv = r.u("Q"), r.u("Q")
    if n_kv * 14 > size or n_tensors * 33 > size:  # minimal encoded sizes of one KV / one tensor info
        raise Malformed(f"declared counts (n_kv={n_kv}, n_tensors={n_tensors}) cannot fit in {size} bytes (integer-overflow bait)")
    for i in range(n_kv):
        key, ok = r.string()
        if not ok:
            rep.add("MEDIUM", "gguf.bad_utf8", src, "metadata key is not valid UTF-8", key)
        if not key:
            rep.add("HIGH", "gguf.empty_key", src, f"empty metadata key at KV {i} (llama.cpp rejects the file)")
        t = r.u("I")
        val = r.value(t)
        if key in kv:
            rep.add("HIGH", "gguf.duplicate_key", f"{src}::{key}",
                    "duplicate metadata key: llama.cpp rejects, other readers pick first/last (parser differential, e.g. template smuggling)")
        else:
            kv[key] = val
    align = kv.get("general.alignment", 32)
    if not isinstance(align, int) or align <= 0 or align & (align - 1):
        rep.add("HIGH", "gguf.bad_alignment", src, "general.alignment is not a positive power of two", align)
        align = 32
    infos, names = [], set()
    for _ in range(n_tensors):
        name, ok = r.string()
        if not ok:
            rep.add("MEDIUM", "gguf.bad_utf8", src, "tensor name is not valid UTF-8", name)
        if name in names:
            rep.add("HIGH", "gguf.duplicate_tensor", f"{src}::{name}", "duplicate tensor name (loader-dependent which one is used)")
        names.add(name)
        nd = r.u("I")
        if nd > GGML_MAX_DIMS:
            raise Malformed(f"tensor '{name}' has {nd} dims > GGML_MAX_DIMS={GGML_MAX_DIMS}")
        dims = [r.u("Q") for _ in range(nd)]
        infos.append((name, dims, r.u("I"), r.u("Q")))
    data_start = -(-r.p // align) * align
    tensors, spans, unknown, unsized = [], [], {}, 0
    for name, dims, t, off in infos:
        ne = math.prod(dims) if dims else 1
        if ne >= 2**62:
            rep.add("CRITICAL", "gguf.element_overflow", f"{src}::{name}", "element count overflows int64 math in loaders", dims)
            unsized += 1
            continue
        if t not in GGML_TYPES:
            unknown[t] = unknown.get(t, 0) + 1
            unsized += 1
            continue
        tname, blk, tsz = GGML_TYPES[t]
        if ne % blk:
            rep.add("HIGH", "gguf.block_misaligned", f"{src}::{name}", f"{ne} elements not a multiple of {tname} block size {blk}")
            unsized += 1
            continue
        nbytes = ne // blk * tsz
        if off % align:
            rep.add("MEDIUM", "gguf.tensor_unaligned", f"{src}::{name}", f"offset {off} not aligned to {align}")
        start = data_start + off
        if start + nbytes > size:
            rep.add("CRITICAL", "gguf.tensor_oob", f"{src}::{name}", f"tensor data [{start}, {start + nbytes}) runs past EOF {size} (OOB read)")
            unsized += 1
            continue
        spans.append((off, off + nbytes, name))
        tensors.append((name, tname, ne, start))
    if unknown:
        rep.add("MEDIUM", "gguf.unknown_type", src, "ggml type ids not in ModelSieve's table (newer or fork-local quant); their sizes cannot be verified",
                ", ".join(f"type {t} x{n}" for t, n in sorted(unknown.items())))
    if unsized:  # a tensor of unknown size breaks running-offset math: layout checks would be false positives
        rep.add("LOW", "gguf.layout_unverified", src, f"{unsized} tensor(s) without a verifiable size; contiguity and trailing-data checks skipped")
        spans_in_order = []
    else:
        spans_in_order = spans
    expected = 0
    for off, end, name in spans_in_order:  # header order: llama.cpp requires off == running padded size (gguf.cpp)
        if off != expected:
            rep.add("HIGH", "gguf.noncontiguous", f"{src}::{name}",
                    f"offset {off} != expected {expected}: llama.cpp gguf.cpp rejects (verified in unsloth fork), other readers may accept (parser differential / hidden bytes)")
            break
        expected = -(-end // align) * align
    srt = sorted(spans)
    for (a0, a1, an), (b0, b1, bn) in zip(srt, srt[1:]):
        if b0 < a1:
            rep.add("HIGH", "gguf.tensor_overlap", src, "tensor data regions overlap", f"{an} [{a0},{a1}) vs {bn} [{b0},{b1})")
    if srt and not unsized:
        tail = size - (data_start + srt[-1][1])
        if tail >= align:
            rep.add("MEDIUM", "gguf.trailing_data", src, f"{tail} bytes after last tensor (hidden payload / appended data)")
    rep.cov("tensors_total", len(infos))
    return tensors


# --------------------------------------------------------------------------- safetensors

ST_DTYPES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "F8_E8M0": 1, "I16": 2, "U16": 2,
             "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8, "C64": 8}
ST_MAX_HEADER = 100_000_000  # ModelSieve cap on header bytes before json.loads


def scan_safetensors(path, rep: Report, deep: bool):
    rep.cov("safetensors_files")
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 8:
            rep.add("CRITICAL", "st.malformed", path, "file smaller than safetensors length prefix")
            return set()
        n = struct.unpack("<Q", f.read(8))[0]
        if n > ST_MAX_HEADER:
            rep.add("HIGH", "st.header_too_large", path, f"header length {n} exceeds {ST_MAX_HEADER} (memory-exhaustion bait)")
            return set()
        if 8 + n > size:
            rep.add("CRITICAL", "st.malformed", path, f"header length {n} runs past EOF {size}")
            return set()
        raw = f.read(n)
    dups = []

    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                dups.append(k)
            d[k] = v
        return d

    try:
        hdr = json.loads(raw.decode("utf-8").rstrip(" "), object_pairs_hook=hook)
    except (UnicodeDecodeError, ValueError) as e:
        rep.add("CRITICAL", "st.malformed", path, "header is not valid UTF-8 JSON", e)
        return set()
    if not isinstance(hdr, dict):
        rep.add("CRITICAL", "st.malformed", path, "header JSON is not an object")
        return set()
    for k in dups:
        rep.add("HIGH", "st.duplicate_key", f"{path}::{k}", "duplicate header key (parser differential)")
    meta = hdr.pop("__metadata__", None)
    if meta is not None:
        if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
            rep.add("MEDIUM", "st.bad_metadata", path, "__metadata__ is not a str->str map")
        else:
            for k, v in meta.items():
                if "{%" in v or "{{" in v:
                    rep.add("MEDIUM", "st.template_like_metadata", f"{path}::__metadata__.{k}", "Jinja-like content in metadata", v[:200])
                if h := hidden_unicode(v):
                    rep.add(h[0], "st.hidden_unicode_metadata", f"{path}::__metadata__.{k}", "invisible/bidi unicode in metadata", h[1])
    data_len = size - 8 - n
    spans, ok_tensors = [], []
    for name, info in hdr.items():
        try:
            dt, shape, (b, e) = info["dtype"], info["shape"], info["data_offsets"]
            assert isinstance(b, int) and isinstance(e, int) and all(isinstance(x, int) and x >= 0 for x in shape)
        except Exception:
            rep.add("HIGH", "st.bad_entry", f"{path}::{name}", "tensor entry missing/invalid dtype, shape or data_offsets", _trunc(info, 200))
            continue
        if dt not in ST_DTYPES:
            rep.add("MEDIUM", "st.unknown_dtype", f"{path}::{name}", "unknown dtype; size cannot be verified", dt)
            continue
        if not (0 <= b <= e <= data_len):
            rep.add("CRITICAL", "st.tensor_oob", f"{path}::{name}", f"data_offsets [{b},{e}) outside data region of {data_len} bytes")
            continue
        if e - b != math.prod(shape) * ST_DTYPES[dt]:
            rep.add("HIGH", "st.size_mismatch", f"{path}::{name}", f"byte span {e - b} != prod(shape)*sizeof({dt}) = {math.prod(shape) * ST_DTYPES[dt]}")
            continue
        spans.append((b, e, name))
        ok_tensors.append((name, dt, math.prod(shape), 8 + n + b))
    srt = sorted(spans)
    cur = 0
    for b, e, name in srt:
        if b < cur:
            rep.add("HIGH", "st.tensor_overlap", f"{path}::{name}", "tensor data overlaps previous tensor")
        elif b > cur:
            rep.add("MEDIUM", "st.hidden_gap", f"{path}::{name}", f"{b - cur} unreferenced bytes before tensor (hidden data)")
        cur = max(cur, e)
    if cur < data_len and srt:
        rep.add("MEDIUM", "st.trailing_data", path, f"{data_len - cur} unreferenced bytes after last tensor (hidden payload)")
    rep.cov("tensors_total", len(hdr))
    if deep:
        stats = {}
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for name, dt, ne, start in ok_tensors:
                if dt in _NP_DTYPES:
                    stats[name] = tensor_stats(mm, start, ne, dt)
                else:
                    rep.not_analysed(dt)
        weight_findings(stats, path, rep)
    return set(hdr)


# --------------------------------------------------------------------------- weights (--deep)

_NP_DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2), "F64": ("<f8", 8), "BF16": ("<u2", 2)}


def tensor_stats(buf, start, count, dt):
    import numpy as np
    npdt, isz = _NP_DTYPES[dt]
    nan = inf = nz = n = 0
    mx = s = s2 = 0.0
    chunk = 1 << 23
    for i in range(0, count, chunk):
        k = min(chunk, count - i)
        a = np.frombuffer(buf, npdt, k, start + i * isz)
        a = (a.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else a.astype(np.float32)
        fin = np.isfinite(a)
        if not fin.all():
            nan += int(np.isnan(a).sum())
            inf += int(np.isinf(a).sum())
            a = a[fin]
        if a.size:
            mx = max(mx, float(np.abs(a).max()))
            s += float(a.sum(dtype=np.float64))
            s2 += float(np.square(a, dtype=np.float64).sum())
            nz += int(np.count_nonzero(a))
            n += a.size
    mean = s / n if n else 0.0
    return {"nan": nan, "inf": inf, "maxabs": mx, "std": math.sqrt(max(s2 / n - mean * mean, 0.0)) if n else 0.0, "nonzero": nz, "n": count}


def weight_findings(stats: dict, src, rep: Report):
    rep.cov("tensors_analysed", len(stats))
    groups: dict = {}
    for name, st in stats.items():
        if st["nan"] or st["inf"]:
            rep.add("HIGH", "weights.nonfinite", f"{src}::{name}", "NaN/Inf values (corruption or NaN-poisoning DoS)", f"nan={st['nan']} inf={st['inf']}")
        if st["nonzero"] == 0 and st["n"] >= 1024:
            rep.add("LOW", "weights.all_zero", f"{src}::{name}", "tensor is entirely zero (ablated or degenerate)", f"n={st['n']}")
        g = re.sub(r"(?<=[.])\d+(?=[.])", "*", name)
        if g != name and st["std"] > 0:
            groups.setdefault(g, []).append((name, math.log(st["std"])))
    for g, members in groups.items():
        if len(members) < 8:
            continue
        vals = sorted(v for _, v in members)
        med = vals[len(vals) // 2]
        mad = sorted(abs(v - med) for v in vals)[len(vals) // 2] or 1e-9
        for name, v in members:
            z = 0.6745 * (v - med) / mad
            if abs(z) > 8:
                rep.add("LOW", "weights.layer_outlier", f"{src}::{name}",
                        f"std deviates from {len(members)} sibling layers (robust z={z:.1f}); can be benign (first/last layers) or an edited layer",
                        f"group {g}")


# --------------------------------------------------------------------------- pickle

_SAFE_GLOBALS = {
    ("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_parameter"), ("torch._utils", "_rebuild_parameter_with_state"), ("torch", "Size"),
    ("torch", "device"), ("torch", "dtype"), ("torch", "bfloat16"), ("torch", "float16"), ("torch", "float32"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
    ("_codecs", "encode"), ("torch._tensor", "_rebuild_from_type_v2"), ("builtins", "set"), ("builtins", "dict"),
}
_DANGER_MODULES = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "pty", "ctypes",
                   "pickle", "marshal", "types", "code", "commands", "webbrowser", "requests", "urllib", "http", "asyncio", "multiprocessing"}
_DANGER_BUILTINS = {"eval", "exec", "compile", "open", "getattr", "setattr", "__import__", "globals", "breakpoint", "input"}
_PICKLE_EXT = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib", ".dat"}


def pickle_globals(data):
    """Return ([(module, name)] imported by the pickle stream(s), parse error or None). Never unpickles.
    Protocol-agnostic: protocol 0/1 text pickles (`cos\nsystem\n...`) are parsed too."""
    try:
        return _pickle_globals(data), None
    except Exception as e:  # keep globals seen before the error
        return getattr(e, "_partial", []), f"{type(e).__name__}: {e}"


def _pickle_globals(data):
    strings, memo, pos, out = [], {}, 0, []
    try:
        return _genops_scan(data, strings, memo, pos, out)
    except Exception as e:
        e._partial = out
        raise


def _genops_scan(data, strings, memo, pos, out):
    for i in range(8):  # legacy torch files hold several consecutive pickles
        if pos >= len(data) or (i and data[pos:pos + 1] != b"\x80"):
            break
        last = None
        for op, arg, p in pickletools.genops(bytes(data[pos:])):
            if op.name == "GLOBAL" or op.name == "INST":
                mod, _, name = str(arg).partition(" ")
                out.append((mod, name))
            elif op.name == "STACK_GLOBAL":
                # shortcut: assumes module/name strings were the two most recent string pushes, upgrade to a stack emulator if evasion matters
                if len(strings) >= 2:
                    out.append((strings[-2], strings[-1]))
                else:
                    out.append(("?", "?"))
            elif isinstance(arg, (str, bytes)) and ("UNICODE" in op.name or "STRING" in op.name):
                last = arg if isinstance(arg, str) else arg.decode("latin-1")
                strings.append(last)
            elif op.name in ("BINPUT", "LONG_BINPUT", "PUT") and last is not None:
                memo[arg] = last
            elif op.name == "MEMOIZE" and last is not None:
                memo[len(memo)] = last
            elif op.name in ("BINGET", "LONG_BINGET", "GET") and arg in memo:
                strings.append(memo[arg])
            if op.name == "STOP":
                pos += p + 1
                break
        else:
            break
    return out


def scan_pickle(path, rep: Report):
    blobs = []
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                for zi in z.infolist():
                    if zi.filename.endswith(".pkl") and zi.file_size < 512 << 20:
                        blobs.append((f"{path}!{zi.filename}", z.read(zi)))
                    elif zi.filename.endswith(".npy"):
                        if b"'|O'" in z.open(zi).read(256):
                            rep.add("HIGH", "code.npy_object", f"{path}!{zi.filename}", "object-dtype .npy (requires allow_pickle)")
        else:
            with open(path, "rb") as f:
                blobs.append((path, f.read(64 << 20)))  # shortcut: inspects first 64 MiB only, raise for giant legacy checkpoints
    except (OSError, zipfile.BadZipFile) as e:
        rep.add("HIGH", "code.pickle_unreadable", path, "pickle container unreadable", e)
        return
    present = False
    for src, data in blobs:
        gl, err = pickle_globals(data)
        if not gl and err is not None and data[:1] != b"\x80":
            rep.add("LOW", "code.pickle_unrecognised", src, "pickle-capable extension but not a pickle stream (other format); NOT analysed", err)
            continue
        if not present:
            present = True
            rep.cov("pickle_files")
            rep.add("MEDIUM", "code.pickle_present", path, "pickle file: loading executes arbitrary code unless weights_only=True; prefer safetensors")
        if err is not None:
            rep.add("HIGH", "code.pickle_unparseable", src, "pickle opcode stream does not parse past some point (evasion or corruption)", err)
        for mod, name in sorted(set(gl)):
            if (mod, name) in _SAFE_GLOBALS or (mod == "torch" and name.endswith("Storage")):
                continue
            top = mod.split(".")[0]
            sev = "CRITICAL" if top in _DANGER_MODULES or (top == "builtins" and name in _DANGER_BUILTINS) else "HIGH"
            rep.add(sev, "code.pickle_import", src, "pickle imports a non-allowlisted callable (executes on load)", f"{mod}.{name}")


# --------------------------------------------------------------------------- HF / MLX directory

_PATHISH = re.compile(r"[./\\\s]|[^\x21-\x7e]")  # can change what import_module resolves; a hyphen only makes it fail
_CONFIGS = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json",
            "generation_config.json", "video_preprocessor_config.json")
_GEN_KEYS = ("forced_decoder_ids", "suppress_tokens", "begin_suppress_tokens", "bad_words_ids", "sequence_bias", "forced_bos_token_id", "forced_eos_token_id")
_BINARY_EXT = {".so", ".dylib", ".dll", ".exe"}


def _hub_root(d):
    parts = os.path.realpath(d).split(os.sep)
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].startswith(("models--", "datasets--")):
            return os.sep.join(parts[: i + 1])
    return os.path.realpath(d)


def _load_json(path, rep):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        rep.add("MEDIUM", "fs.bad_json", path, "JSON unreadable/invalid (loader behaviour undefined)", e)
        return None


TRUSTED_ROOTS: list[str] = []  # --trust-root: extra dirs symlinks may point into (e.g. omlx/LM Studio shims)


def _inside(p, root):
    t = os.path.realpath(p)
    if any(t == r or t.startswith(r + os.sep) for r in TRUSTED_ROOTS):
        return True
    hub_blobs = os.path.join(os.path.dirname(root), "blobs")  # hub-level sharded blob store (blobs/<2hex>/<sha256>)
    return any(t == r or t.startswith(r + os.sep) for r in (root, hub_blobs)) if os.path.basename(root).startswith(("models--", "datasets--")) else (t == root or t.startswith(root + os.sep))


def hf_templates(d, rep: Report, root=None) -> list[Tpl]:
    root = root or _hub_root(d)
    tpls = []
    p = os.path.join(d, "chat_template.jinja")
    if os.path.isfile(p) and _inside(p, root):
        tpls.append(Tpl(p, "default", open(p, encoding="utf-8", errors="replace").read()))
    extra = os.path.join(d, "additional_chat_templates")
    if os.path.isdir(extra):
        for fn in sorted(os.listdir(extra)):
            fp = os.path.join(extra, fn)
            if fn.endswith(".jinja") and _inside(fp, root):
                tpls.append(Tpl(fp, fn[:-6], open(fp, encoding="utf-8", errors="replace").read()))
    for fn in ("tokenizer_config.json", "chat_template.json", "processor_config.json"):
        p = os.path.join(d, fn)
        if not os.path.isfile(p) or not _inside(p, root):
            continue
        cfg = _load_json(p, rep)
        ct =cfg.get("chat_template") if isinstance(cfg, dict) else None
        if isinstance(ct, str):
            tpls.append(Tpl(f"{p}::chat_template", "default", ct))
        elif isinstance(ct, list):
            for item in ct:
                if isinstance(item, dict) and isinstance(item.get("template"), str):
                    tpls.append(Tpl(f"{p}::chat_template[{item.get('name')}]", str(item.get("name", "default")), item["template"]))
    return tpls


def scan_hf_dir(d, rep: Report, deep: bool, baseline=None):
    rep.cov("hf_dirs")
    root = _hub_root(d)
    files = sorted(os.listdir(d))
    shard_headers = {}
    cfgs = {}
    for fn in files:
        p = os.path.join(d, fn)
        if os.path.islink(p):
            tgt = os.path.realpath(p)
            if not os.path.exists(p):
                rep.add("LOW", "fs.dangling_symlink", p, "symlink target missing: file NOT analysed", os.readlink(p))
                continue
            if not _inside(p, root):
                rep.add("HIGH", "fs.symlink_escape", p, "symlink points outside the model root (arbitrary file read on load)", tgt)
                continue
            base = os.path.basename(tgt)
            if deep and os.sep + "blobs" + os.sep in tgt and re.fullmatch(r"[0-9a-f]{64}", base) and os.path.isfile(tgt):
                digest = _sha256(tgt)
                if digest == base:
                    rep.cov("hf_blobs_sha256_verified")
                else:
                    rep.add("CRITICAL", "fs.blob_hash_mismatch", p, "HF cache blob content does not match its sha256 name (tampered after download)", f"name={base} actual={digest}")
        if not os.path.isfile(p):
            continue
        ext = os.path.splitext(fn)[1].lower()
        if ext == ".safetensors":
            shard_headers[fn] = scan_safetensors(p, rep, deep)
        elif ext in _PICKLE_EXT:
            scan_pickle(p, rep)
        elif ext in (".npy", ".npz"):
            with open(p, "rb") as f:
                if b"'|O'" in f.read(256):
                    rep.add("HIGH", "code.npy_object", p, "object-dtype .npy (requires allow_pickle)")
            if ext == ".npz":
                scan_pickle(p, rep)
        elif ext == ".py":
            rep.add("MEDIUM", "code.python_file", p, "Python source shipped with the model (executes under trust_remote_code)")
        elif ext in _BINARY_EXT:
            rep.add("HIGH", "fs.native_binary", p, "native binary shipped with model weights")
        elif fn in _CONFIGS:
            cfgs[fn] = _load_json(p, rep)
    for fn, cfg in cfgs.items():
        if not isinstance(cfg, dict):
            continue
        src = os.path.join(d, fn)
        if "auto_map" in cfg:
            rep.add("HIGH", "code.auto_map", src, "auto_map requests custom Python classes (remote code if trust_remote_code=True)", cfg["auto_map"])
        if fn == "config.json" and "model_file" in cfg:
            rep.add("HIGH", "code.model_file", src, "mlx-lm model_file: custom architecture module executed when trust_remote_code=True", cfg["model_file"])
        for k in ("model_type", "chat_template_type", "tool_parser_type"):
            v = cfg.get(k)
            if v is None:
                continue
            if not isinstance(v, str) or _PATHISH.search(v):
                rep.add("HIGH", "code.import_injection", f"{src}::{k}", f"{k} flows into importlib.import_module() in mlx-lm and contains path/separator characters", v)
            elif k != "model_type":
                rep.add("INFO", "code.mlx_module_hook", f"{src}::{k}", f"mlx-lm imports mlx_lm.*.{v} from this key", v)
        if fn == "generation_config.json":
            hits = {k: cfg[k] for k in _GEN_KEYS if cfg.get(k) not in (None, [], {})}
            if hits:
                rep.add("LOW", "gen.logit_manipulation", src, "generation config forces/suppresses tokens (review intent)", hits)
    tj = os.path.join(d, "tokenizer.json")
    if os.path.isfile(tj) and _inside(tj, root):
        _scan_tokenizer_json(tj, rep)
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx) and _inside(idx, root):
        _check_index(idx, d, shard_headers, rep)
    tpls = hf_templates(d, rep, root)
    if not tpls and cfgs.get("tokenizer_config.json") is not None:
        rep.cov("templates_missing")
        rep.add("INFO", "template.none", d, "no chat template found in directory")
    analyse_templates(tpls, d, rep, baseline)


def _scan_tokenizer_json(p, rep):
    tj = _load_json(p, rep)
    if not isinstance(tj, dict):
        return
    for t in tj.get("added_tokens") or []:
        c = t.get("content") if isinstance(t, dict) else None
        if isinstance(c, str) and (h := hidden_unicode(c)):
            rep.add("HIGH", "tokenizer.hidden_unicode_special_token", f"{p}::added_tokens[{t.get('id')}]", "added token contains hidden unicode", h[1])

    def walk(o, where):
        if isinstance(o, dict):
            if o.get("type") == "Replace":
                pat = o.get("pattern", {})
                pv = pat.get("String", pat.get("Regex")) if isinstance(pat, dict) else pat
                content = o.get("content", "")
                if re.search(r"[A-Za-z]{2,}", f"{pv}{content}"):
                    rep.add("MEDIUM", "tokenizer.replace_rule", f"{p}::{where}", "normalizer/pre-tokenizer rewrites words in user input before the model sees it", f"{pv!r} -> {content!r}")
            for k, v in o.items():
                walk(v, f"{where}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{where}[{i}]")

    for sect in ("normalizer", "pre_tokenizer"):
        walk(tj.get(sect), sect)


def _check_index(idx, d, shard_headers, rep):
    j = _load_json(idx, rep)
    wm = j.get("weight_map") if isinstance(j, dict) else None
    if not isinstance(wm, dict):
        rep.add("MEDIUM", "st.index_invalid", idx, "index has no weight_map object")
        return
    for shard in sorted(set(map(str, wm.values()))):
        if "/" in shard or "\\" in shard or ".." in shard:
            rep.add("HIGH", "st.index_path_traversal", idx, "shard name contains a path component (path traversal on load)", shard)
        elif shard not in shard_headers:
            rep.add("MEDIUM", "st.index_missing_shard", idx, "index references a shard not present/parsed", shard)
    for tensor, shard in wm.items():
        names = shard_headers.get(shard)
        if names is not None and tensor not in names:
            rep.add("MEDIUM", "st.index_tensor_missing", idx, "index maps tensor to a shard that does not contain it", f"{tensor} -> {shard}")
    mapped = set(wm)
    for shard, names in shard_headers.items():
        extra = names - mapped - {"__metadata__"}
        if extra:
            rep.add("LOW", "st.unindexed_tensors", os.path.join(d, shard), f"{len(extra)} tensors not referenced by index (ignored by loaders)", sorted(extra)[:5])


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- driver

_HF_MARKERS = {"config.json", "tokenizer_config.json", "chat_template.jinja", "tokenizer.json"}


def _isolated(rep, where, fn, *args):
    """A crafted file must not abort a multi-model run: record the crash as a scan error (exit 2) and continue."""
    try:
        fn(*args)
    except Exception as e:  # noqa: BLE001 - deliberate: scanner bug or parser-hostile input
        rep.errors.append(f"{where}: scanner crashed ({type(e).__name__}: {e}); results for this path incomplete")


def scan(path, deep=False, baseline=None) -> Report:
    rep = Report()
    path = os.path.abspath(os.path.expanduser(path))
    try:
        if os.path.isfile(path):
            ext = os.path.splitext(path)[1].lower()
            if ext == ".gguf":
                scan_gguf(path, rep, deep, baseline)
            elif ext == ".safetensors":
                scan_safetensors(path, rep, deep)
            elif ext in _PICKLE_EXT:
                scan_pickle(path, rep)
            elif ext == ".jinja":
                analyse_templates([Tpl(path, "default", open(path, encoding="utf-8", errors="replace").read())], path, rep, baseline)
            else:
                rep.errors.append(f"unsupported file type: {path}")
        elif os.path.isdir(path):
            for dp, dns, fns in os.walk(path, followlinks=False):
                dns[:] = sorted(x for x in dns if x not in (".git", "blobs", "refs", ".locks", "additional_chat_templates"))
                for fn in sorted(fns):
                    if fn.lower().endswith(".gguf") and os.path.isfile(os.path.join(dp, fn)):
                        _isolated(rep, os.path.join(dp, fn), scan_gguf, os.path.join(dp, fn), rep, deep, baseline)
                if _HF_MARKERS & set(fns) or any(f.endswith(".safetensors") for f in fns):
                    _isolated(rep, dp, scan_hf_dir, dp, rep, deep, baseline)
        else:
            rep.errors.append(f"no such path: {path}")
    except Exception as e:  # noqa: BLE001
        rep.errors.append(f"{path}: {type(e).__name__}: {e}")
    return rep


def baseline_templates(path) -> dict:
    """Template inventory of a known-good model: name -> text (first source wins)."""
    path = os.path.abspath(os.path.expanduser(path))
    rep, out = Report(), {}
    tpls: list[Tpl] = []
    if os.path.isfile(path) and path.endswith(".gguf"):
        kv = {}
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            try:
                _parse_gguf(mm, os.fstat(f.fileno()).st_size, path, rep, kv)
            except Malformed:
                pass
        for k, v in kv.items():
            if k == "tokenizer.chat_template" and isinstance(v, str):
                tpls.append(Tpl(path, "default", v))
            elif k.startswith("tokenizer.chat_template.") and isinstance(v, str):
                tpls.append(Tpl(path, k.split("tokenizer.chat_template.", 1)[1], v))
    elif os.path.isdir(path):
        tpls = hf_templates(path, rep)
    elif os.path.isfile(path):
        tpls = [Tpl(path, "default", open(path, encoding="utf-8", errors="replace").read())]
    for t in tpls:
        out.setdefault(t.name, t.text)
    return out


def render(rep: Report, verbose: bool) -> str:
    lines = []
    for f in sorted(rep.findings, key=lambda x: (-RANK[x.severity], x.check, x.source)):
        if f.severity == "INFO" and not verbose:
            continue
        lines.append(f"{f.severity:<8} {f.check:<34} {f.source}\n         {f.message}")
        if f.evidence:
            lines.append("         " + f.evidence.replace("\n", "\n         "))
    counts = {s: sum(1 for f in rep.findings if f.severity == s) for s in SEVERITIES}
    lines.append("\nCoverage: " + json.dumps(rep.coverage, sort_keys=True))
    lines.append("Findings: " + ", ".join(f"{s}={counts[s]}" for s in reversed(SEVERITIES)))
    lines.append(verdict(rep))
    for e in rep.errors:
        lines.append(f"ERROR: {e}")
    return "\n".join(lines)


def verdict(rep: Report) -> str:
    worst = max((RANK[f.severity] for f in rep.findings if f.severity != "INFO"), default=None)
    gaps = ["trained-in weight backdoors (not statically detectable)"]
    if rep.coverage.get("tensors_not_analysed_by_dtype"):
        gaps.append("values of quantized/integer tensors")
    if "tensors_analysed" not in rep.coverage:
        gaps.append("weight values (run with --deep)")
    if rep.coverage.get("templates_analysed") and not rep.coverage.get("baseline_compared"):
        gaps.append("template wording vs a known-good original (use --baseline; review INFO literal_text with -v)")
    if rep.coverage.get("templates_missing"):
        gaps.append(f"{rep.coverage['templates_missing']} artifact(s) carry no chat template (loader default applies)")
    head = "Verdict: no findings from the checks run." if worst is None else f"Verdict: findings up to {SEVERITIES[worst]} from the checks run."
    return f"{head} Not checked: {'; '.join(gaps)}."


_SARIF_LEVEL = {"CRITICAL": "error", "HIGH": "error", "MEDIUM": "warning", "LOW": "note", "INFO": "note"}
_SECURITY_SEVERITY = {"CRITICAL": "9.5", "HIGH": "8.0", "MEDIUM": "5.5", "LOW": "3.0", "INFO": "0.0"}  # GitHub code-scanning ranking
REPO_URL = "https://github.com/redveil-industry/modelsieve"


def sarif(reports, verbose=False) -> dict:
    """SARIF 2.1.0 for GitHub code scanning. URIs are relative to the cwd when the file is inside it."""
    import urllib.parse
    rules, results = {}, []
    for _, rep in reports:
        for f in rep.findings:
            if f.severity == "INFO" and not verbose:
                continue
            file_part, _, detail = f.source.partition("::")
            file_part = file_part.split("!", 1)[0]
            rel = os.path.relpath(file_part)
            uri = urllib.parse.quote(rel.replace(os.sep, "/")) if not rel.startswith("..") else "file://" + urllib.parse.quote(os.path.abspath(file_part))
            rule = rules.setdefault(f.check, {
                "id": f.check, "name": f.check.replace(".", "_"),
                "shortDescription": {"text": f.message},
                "helpUri": f"{REPO_URL}#check-reference",
                "properties": {"security-severity": _SECURITY_SEVERITY[f.severity], "tags": ["security", f.check.split(".")[0]]},
            })
            if float(_SECURITY_SEVERITY[f.severity]) > float(rule["properties"]["security-severity"]):
                rule["properties"]["security-severity"] = _SECURITY_SEVERITY[f.severity]
            text = f.message + (f" [{detail}]" if detail else "") + (f": {f.evidence}" if f.evidence else "")
            results.append({"ruleId": f.check, "level": _SARIF_LEVEL[f.severity], "message": {"text": text},
                            "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
                            "properties": {"modelsieve-severity": f.severity}})
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "ModelSieve", "version": VERSION, "informationUri": REPO_URL,
                                          "rules": list(rules.values())}}, "results": results}]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Static security scanner for GGUF / HF / MLX model artifacts (parses, never loads).")
    ap.add_argument("paths", nargs="+", help=".gguf, .safetensors, pickle, .jinja file, or a directory (walked)")
    ap.add_argument("--deep", action="store_true", help="also scan float tensor values and verify HF blob sha256 (slow on large models)")
    ap.add_argument("--baseline", help="known-good model (dir/.gguf/.jinja): diff chat templates against it")
    ap.add_argument("--fail-on", default="HIGH", choices=SEVERITIES, help="exit 1 if any finding at/above this severity (default HIGH)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--sarif", metavar="FILE", help="also write findings as SARIF 2.1.0 to FILE (GitHub code scanning)")
    ap.add_argument("-v", "--verbose", action="store_true", help="include INFO findings")
    ap.add_argument("--trust-root", action="append", default=[], help="directory that model symlinks may legitimately point into (repeatable)")
    a = ap.parse_args(argv)
    TRUSTED_ROOTS[:] = [os.path.realpath(os.path.expanduser(r)) for r in a.trust_root]
    if tuple(int(x) for x in jinja2.__version__.split(".")[:3]) < (3, 1, 6):
        print(f"warning: jinja2 {jinja2.__version__} < 3.1.6 (parser only, but loaders on this host are sandbox-escapable)", file=sys.stderr)
    base = baseline_templates(a.baseline) if a.baseline else None
    if base == {}:
        print(f"warning: baseline {a.baseline} yielded no chat templates (dangling/unsupported?); every template will be 'baseline_missing'", file=sys.stderr)
    rc = 0
    reports = []
    for p in a.paths:
        rep = scan(p, a.deep, base)
        reports.append((p, rep))
        if rep.errors:
            rc = 2
        elif rc == 0 and any(RANK[f.severity] >= RANK[a.fail_on] for f in rep.findings):
            rc = 1
    if a.sarif:
        with open(a.sarif, "w", encoding="utf-8") as fh:
            json.dump(sarif(reports, a.verbose), fh, indent=2)
    if a.json:
        print(json.dumps([{"path": p, "version": VERSION, "findings": [asdict(f) for f in r.findings], "coverage": r.coverage,
                           "errors": r.errors, "verdict": verdict(r)} for p, r in reports], indent=2))
    else:
        for p, r in reports:
            print(f"== ModelSieve {VERSION}: {p}\n{render(r, a.verbose)}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
