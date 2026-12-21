#!/usr/bin/env python3
"""Render the results of tools/conformance_run.sh (#58).

Usage:
    tools/conformance_report.py <run-dir> <results-dir>

<run-dir> is conformance_run.sh's $OUT/<label>: meta.tsv (key<TAB>value),
matrix.tsv (one row per suite run: config suite result log suite-out libdir
linkage summary) and each suite's log. The logs are the unchanged output of
symbol_audit.py, spec_examples.sh, sos_tests.sh and dvm_smoke.sh; this script
only parses the per-launch and per-test lines those tools print. It writes
<label>.tsv, <label>.json and <label>.md into <results-dir>.

TSV columns: config suite test np result detail, where a suite row has
test = np = "-", a per-test verdict row has np = "*", and a per-launch row
has np = "np<N>". Paths of the run's work directories are dropped from the
details so the committed files do not depend on where the run happened.
"""

import json
import os
import re
import sys

CONFIGS = {
    "H": ("harness", "default", "UCX, UCX_TLS unset", True,
          "tools/sos_tests_negative.sh: the SOS harness's refusal and verdict rules"),
    "C1": ("claim", "default", "UCX, UCX_TLS unset (sysv/posix + cma on one host)", True, ""),
    "C2": ("claim", "progress-thread", "UCX, UCX_TLS=tcp,self", True, ""),
    "C3": ("claim", "libfabric + progress-thread",
           "libfabric, FI_PROVIDER='tcp;ofi_rxm' (MANUAL provider progress, library progress thread)", True, ""),
    "C4": ("claim", "libfabric", "libfabric, FI_PROVIDER='tcp;ofi_rxm', OPENSHMEM_RS_FI_PROGRESS=auto "
           "(verified provider progress)", True, ""),
    "P": ("progress evidence", "UCX default + progress-thread, libfabric default + progress-thread (its own builds)",
          "UCX default TLS and UCX_TLS=tcp,self; libfabric FI_PROVIDER='tcp;ofi_rxm'", True,
          "tools/progress_matrix.sh: each row must match its expected verdict"),
    "N1": ("documented non-conformant", "default", "UCX, UCX_TLS=tcp,self", False,
           "recorded, not gated (§Execution Model, progress without offload)"),
    "N2": ("documented non-conformant", "libfabric", "libfabric, FI_PROVIDER='tcp;ofi_rxm', "
           "OPENSHMEM_RS_FI_PROGRESS unset (MANUAL progress)", False,
           "recorded, not gated (§Execution Model, progress without offload)"),
    "M1": ("claim (MULTIPLE)", "progress-thread (the C2 library)",
           "UCX, UCX_TLS=tcp,self, an --enable-mt libucp (MT_UCX_PREFIX), shmem_init_thread(SHMEM_THREAD_MULTIPLE)",
           True, ""),
    "M3": ("claim (MULTIPLE)", "libfabric + progress-thread (the C3 library)",
           "libfabric, FI_PROVIDER='tcp;ofi_rxm' (FI_THREAD_SAFE grant: SafeDomain), "
           "shmem_init_thread(SHMEM_THREAD_MULTIPLE)", True, ""),
}
SUITES = {
    "sos_negative": "SOS harness negative checks",
    "progress_matrix": "passive progress (tests-c/passive_progress.c, tools/progress_matrix.sh)",
    "init_mode": "libfabric init mode (examples/hello.c with SMA_DEBUG=1)",
    "thread_level": "thread level (tests-c/query_thread.c init + multiple, SMA_DEBUG=1)",
    "symbols": "symbol audit (tools/symbol_audit.py)",
    "spec_examples": "OpenSHMEM 1.3 specification example_code (74902a8, tools/spec_examples.sh)",
    "spec_examples14": "OpenSHMEM 1.4 specification example_code (bc79f9a, SPEC_VERSION=1.4 tools/spec_examples.sh)",
    "spec_ctx": "OpenSHMEM 1.4 example_code/shmem_ctx.c (bc79f9a, SPEC_VERSION=1.4 THREAD_LEVEL=MULTIPLE "
                "tools/spec_examples.sh, OpenMP)",
    "sos_unit": "SOS v1.3.5 test/unit (tools/sos_tests.sh)",
    "sos_spec_example": "SOS v1.4.5 test/spec-example (SOS_SUITE=spec-example tools/sos_tests.sh)",
    "sos_unit145": "SOS v1.4.5 test/unit in-scope (SOS_SUITE=unit145 tools/sos_tests.sh)",
    "sos_multiple145": "SOS v1.4.5 needs-multiple (SOS_SUITE=multiple145 tools/sos_tests.sh)",
    "smoke": "openshmem-c/examples (tools/dvm_smoke.sh)",
    "serialized": "SERIALIZED smoke (tests-c/query_thread.c serialized, SMA_DEBUG=1; recorded, not gated)",
}
ORDER = ["sos_negative", "progress_matrix", "init_mode", "thread_level", "symbols", "spec_examples",
         "spec_examples14", "spec_ctx", "sos_unit", "sos_unit145", "sos_spec_example", "sos_multiple145", "smoke",
         "serialized"]
# Suites whose tools print per-launch PASS/FAIL lines and no verdict list.
RUN_ONLY = ("smoke", "progress_matrix", "init_mode", "thread_level", "serialized")
# Suites whose tools print the expected-fail harness verdict list.
VERDICT_SUITES = ("spec_examples", "spec_examples14", "spec_ctx", "sos_unit", "sos_spec_example", "sos_unit145",
                  "sos_multiple145")
# Verdicts that are not a failure of the run: a test that passed, one the
# harness ignores (a bug in the source), one that does not apply at the run's
# PE counts, and one DEFERred because it requests a thread level above the
# suite's (spec_examples14's shmem_ctx; it runs in M1/M3's spec_ctx).
NOT_FAILED = ("pass", "ignored", "skip", "deferred")

RUN_RE = re.compile(r"^(PASS|FAIL|SKIP|NOTRUN)\s+np(\d+)\s+(\S+)\s*(.*)$")
VERDICT_RE = re.compile(r"^(pass|xfail|STALE|FAIL|ignored|skip|deferred|NOTE)\s+(\S+)\s*(.*)$")
BUILD_RE = re.compile(r"^(CCFAIL|LDFAIL)\s+(\S+)\s+(.*)$")
SMOKE_BUILD_RE = re.compile(r"^BUILD FAIL (\S+)")
NEG_RE = re.compile(r"^(ok|BAD)\s+(\S+)\s+(.*)$")
PROGRESS_RE = re.compile(r"^(PASS|UNEXPECTED)\s+(.+?)\s+np(\d+)\s+(expected=\S+\s+rc=\S+)")
PATH_RE = re.compile(r"\s*\((?:/|~)[^()]*\)")


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOME = os.path.expanduser("~")


def clean(text, out):
    """Drop "(/path)" groups and make the remaining paths location-independent."""
    text = PATH_RE.sub("", text)
    text = text.replace(out, "<out>").replace(ROOT, "<repo>")
    return text.replace(HOME, "~").strip()


def read_tsv(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def parse_suite(suite, log, out):
    """-> (tests: {name: {"verdict", "detail", "runs": [(np, result, detail)]}})"""
    tests = {}

    def test(name):
        return tests.setdefault(name, {"verdict": None, "detail": "", "runs": []})

    try:
        lines = open(log, errors="replace").read().splitlines()
    except OSError:
        return tests
    for line in lines:
        if suite == "sos_negative":
            m = NEG_RE.match(line)
            if m:
                t = test(m.group(2))
                t["verdict"] = "pass" if m.group(1) == "ok" else "FAIL"
                t["detail"] = clean(m.group(3), out)
            continue
        if suite == "progress_matrix":
            m = PROGRESS_RE.match(line)
            if m:
                test(m.group(2))["runs"].append(("np" + m.group(3), "PASS" if m.group(1) == "PASS" else "FAIL",
                                                 m.group(4)))
            continue
        if suite == "symbols":
            if re.match(r"^\d+/\d+ implemented", line) or line.startswith("FAIL:"):
                t = test("symbol_audit")
                t["detail"] = (t["detail"] + " " + line).strip()
            continue
        m = RUN_RE.match(line)
        if m:
            test(m.group(3))["runs"].append(("np" + m.group(2), m.group(1), clean(m.group(4), out)))
            continue
        m = BUILD_RE.match(line)
        if m:
            t = test(m.group(2))
            t["runs"].append(("build", m.group(1), clean(m.group(3), out)))
            continue
        m = SMOKE_BUILD_RE.match(line)
        if m and suite == "smoke":
            t = test(m.group(1))
            t["verdict"], t["detail"] = "FAIL", "build failed"
            continue
        if suite in VERDICT_SUITES:
            m = VERDICT_RE.match(line)
            if m:
                t = test(m.group(2))
                if m.group(1) == "NOTE":
                    t["detail"] = (t["detail"] + " NOTE: " + clean(m.group(3), out)).strip()
                else:
                    t["verdict"] = m.group(1)
                    t["detail"] = clean(m.group(3), out)
    if suite == "symbols":
        t = tests.get("symbol_audit")
        if t:
            t["verdict"] = "FAIL" if "FAIL:" in t["detail"] else "pass"
    if suite in RUN_ONLY:
        for t in tests.values():
            if t["verdict"] is None:
                bad = [np for np, res, _ in t["runs"] if res not in ("PASS", "NOTRUN")]
                notrun = [np for np, res, _ in t["runs"] if res == "NOTRUN"]
                # NOTRUN (the transport did not grant the level) is never a pass.
                t["verdict"] = "FAIL" if bad else ("notrun" if notrun else "pass")
                t["detail"] = ("fails at " + " ".join(bad)) if bad else (
                    ("not run at " + " ".join(notrun)) if notrun else "")
    return tests


def cell(t, suite):
    if t is None:
        return "—"
    v = t["verdict"] or "?"
    if suite == "progress_matrix":
        # "pass" = every launch matched the row's expected verdict.
        return "%s (%s)" % (v, "; ".join(sorted({r["detail"] for r in t["runs"]})))
    if v in NOT_FAILED:
        return v
    bad = sorted({r["np"] for r in t["runs"] if r["result"] not in ("PASS", "SKIP")})
    return "**%s**%s" % (v, (" (" + " ".join(bad) + ")") if bad else "")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, results = sys.argv[1], sys.argv[2]
    out = os.path.abspath(run)
    meta = {k: v for k, v in (r[:2] for r in read_tsv(os.path.join(run, "meta.tsv")) if len(r) >= 2)}
    label = meta["label"]
    matrix = read_tsv(os.path.join(run, "matrix.tsv"))

    rows, data = [], {}
    for r in matrix:
        cfg, suite, result, log, _sout, libdir, link, summary = (r + [""] * 8)[:8]
        tests = parse_suite(suite, log, out) if log not in ("", "-") else {}
        # Keep the count line only: drop "(SOS ...; np ...; logs in ...)"
        # and the tool's final "<tool>: OK" (the result column has it).
        summary = re.sub(r"\s*\([^)]*\)", "", clean(summary, out))
        summary = re.sub(r"\s*(spec_examples|sos_tests): (OK|FAIL)", "", summary).strip()
        if suite in RUN_ONLY + ("sos_negative",) and tests:
            # These tools print no count line: count their per-test verdicts.
            npass = sum(1 for t in tests.values() if t["verdict"] == "pass")
            summary = "%d/%d %s" % (npass, len(tests), "checks hold" if suite == "sos_negative" else "pass")
        data.setdefault(cfg, {})[suite] = {
            "result": result, "summary": summary, "linkage": link,
            "libdir": clean(libdir, out) if libdir != "-" else None,
            "tests": {name: {"verdict": t["verdict"], "detail": t["detail"],
                             "runs": [{"np": np, "result": res, "detail": d} for np, res, d in t["runs"]]}
                      for name, t in sorted(tests.items())},
        }
        rows.append((cfg, suite, "-", "-", result, summary + (" linkage " + link if link not in ("", "-") else "")))
        for name, t in sorted(tests.items()):
            rows.append((cfg, suite, name, "*", t["verdict"] or "?", t["detail"]))
            for np, res, d in t["runs"]:
                rows.append((cfg, suite, name, np, res, d))

    os.makedirs(results, exist_ok=True)
    base = os.path.join(results, label)
    with open(base + ".tsv", "w") as f:
        f.write("# conformance_run.sh results for %s (generated; columns: config suite test np result detail)\n"
                % label)
        for r in rows:
            f.write("\t".join(x.replace("\t", " ") for x in r) + "\n")
    with open(base + ".json", "w") as f:
        json.dump({"meta": meta, "configs": {c: {"role": CONFIGS.get(c, ("?",) * 5)[0],
                                                 "build": CONFIGS.get(c, ("?",) * 5)[1],
                                                 "transport": CONFIGS.get(c, ("?",) * 5)[2],
                                                 "gated": CONFIGS.get(c, ("?",) * 5)[3],
                                                 "suites": s} for c, s in data.items()}},
                  f, indent=1, sort_keys=True)
        f.write("\n")

    cfgs = [c for c in CONFIGS if c in data]
    md = []
    w = md.append
    w("# OpenSHMEM 1.4 conformance evidence run: `%s`" % label)
    w("")
    w("Generated by `openshmem-c/tools/conformance_run.sh` (do not edit; rerun the tool). "
      "Machine-readable rows: [`%s.tsv`](%s.tsv), [`%s.json`](%s.json)." % (label, label, label, label))
    w("")
    w("| | |")
    w("|---|---|")
    for k in (["commit", "date", "host", "nps", "configs", "launcher", "cc", "rustc", "fi_info", "omp_num_threads",
               "lib_default", "lib_progress-thread", "lib_libfabric", "lib_libfabric-progress-thread", "ucx_M1"]
              + ["init_mode_" + c for c in CONFIGS]):
        if k in meta:
            w("| %s | `%s` |" % (k, clean(meta[k], out).replace("|", "\\|")))
    w("")
    w("## Configurations")
    w("")
    w("| id | role | build | transport | gated | rows OK |")
    w("|---|---|---|---|---|---|")
    for c in cfgs:
        role, build, tr, gated, note = CONFIGS[c]
        ok = sum(1 for s in data[c].values() if s["result"] == "OK")
        w("| %s | %s%s | %s | %s | %s | %d/%d |" % (c, role, ("; " + note) if note else "", build, tr,
                                                   "yes" if gated else "no", ok, len(data[c])))
    w("")
    w("## Suites")
    w("")
    w("| suite | " + " | ".join(cfgs) + " |")
    w("|---|" + "---|" * len(cfgs))
    for s in ORDER:
        if not any(s in data[c] for c in cfgs):
            continue
        cells = []
        for c in cfgs:
            e = data[c].get(s)
            cells.append("—" if e is None else "%s%s: %s" % (
                "OK" if e["result"] == "OK" else "**%s**" % e["result"],
                "" if e["linkage"] in ("", "-", "0/0") else " (linkage %s)" % e["linkage"],
                e["summary"]))
        w("| %s | %s |" % (SUITES.get(s, s), " | ".join(cells)))
    w("")
    w("A suite is OK when the tool exited 0: for the expected-fail harnesses that means every "
      "test passed or failed exactly as its expected-fail entry records (no stale entry, no "
      "unlisted failure). A `deferred` test requests a thread level above its suite's "
      "(it is built and run by the MULTIPLE configurations' suites instead). Linkage `ok/total` counts the "
      "suite's binaries whose RUNPATH and ldd "
      "resolution name that configuration's libopenshmem.")
    w("")
    w("## Tests that did not pass")
    w("")
    nonpass = []
    for c in cfgs:
        for s in ORDER:
            for name, t in data[c].get(s, {}).get("tests", {}).items():
                if t["verdict"] not in NOT_FAILED:
                    nonpass.append((c, s, name, t))
    if not nonpass:
        w("None.")
    else:
        w("| config | suite | test | verdict | detail |")
        w("|---|---|---|---|---|")
        for c, s, name, t in nonpass:
            bad = ["%s: %s" % (np, d) for np, res, d in
                   ((r["np"], r["result"], r["detail"]) for r in t["runs"]) if res not in ("PASS", "SKIP")]
            head = re.sub(r"^<- (\w+) failure, not listed:.*", r"\1 failure, not in the expected-fail list",
                          t["detail"])
            detail = head + ("<br>" + "<br>".join(bad) if bad else "")
            w("| %s | %s | `%s` | %s | %s |" % (c, s, name, t["verdict"], detail.replace("|", "\\|")))
    w("")
    w("## Pass list")
    for s in ORDER[1:]:  # every suite but the harness checks
        cs = [c for c in cfgs if s in data[c]]
        if not cs:
            continue
        names = sorted({n for c in cs for n in data[c][s]["tests"]})
        w("")
        w("### %s" % SUITES.get(s, s))
        w("")
        if not names:
            if all(data[c][s]["result"] == "NOTRUN" for c in cs):
                w("Not run: %s" % "; ".join("%s %s" % (c, data[c][s]["summary"]) for c in cs))
                continue
            w("No in-scope tests: %s" % "; ".join("%s %s" % (c, data[c][s]["summary"]) for c in cs))
            continue
        w("| test | " + " | ".join(cs) + " |")
        w("|---|" + "---|" * len(cs))
        for n in names:
            w("| `%s` | %s |" % (n, " | ".join(cell(data[c][s]["tests"].get(n), s) for c in cs)))
    w("")
    with open(base + ".md", "w") as f:
        f.write("\n".join(md))
    print("report: %s.{tsv,json,md} (%d rows)" % (base, len(rows)))


if __name__ == "__main__":
    main()
