from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

from core.config import load_config
from core.fusion import fuse
from core.types import Prediction
from evaluation.metrics import accuracy, expected_calibration_error, mcc

# Hyperparameter selection on a validation stream (ACL18 Validation, one seed); the test split is never read.
#   Reference run V0: the R1 setting N=10, C_base=10, lambda=2, delta=0.3. It is only the starting point;
#            no setting is held fixed as a reference.
#   Stage 1, offline: N, C_base, lambda (4 x 5 x 4 = 80 settings), by re-fusing the System-1 priors and BDI
#            chains logged in V0. K and gamma are not tuned.
#   Stage 2, online: delta over the fixed grid 0.30, 0.31, ..., 0.60 (31 values); one validation run each at the
#            Stage-1 choice.

LABELS = ["UP", "DOWN"]
N_GRID = (3, 5, 7, 10)
C_GRID = (2.5, 5.0, 10.0, 20.0, 40.0)
LAMBDA_GRID = (0.5, 1.0, 2.0, 4.0)
FIXED = {"K": 5, "gamma": 0.5}
V0 = dict(FIXED, **{"N": 10, "C_base": 10.0, "lambda": 2.0, "delta": 0.3})
DELTA_GRID = tuple(round(0.30 + 0.01 * i, 2) for i in range(31))
TIE = 0.002
N_TOLERANCE = 0.01
ECE_BINS = 10
SETTING_KEYS = ("N", "K", "gamma", "C_base", "lambda", "delta")


def _read(run_dir, name):
    with open(os.path.join(run_dir, name), "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_complete(run_dir):
    if not os.path.exists(os.path.join(run_dir, "DONE")):
        raise SystemExit("%s is not finished (no DONE marker)" % run_dir)


def _hyperparameters(run_dir):
    with open(os.path.join(run_dir, "run_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)["config"]["neural_btom"]


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _same(a, b):
    if a is None or b is None:
        return a == b
    return abs(float(a) - float(b)) < 1e-9


def setting(fusion, delta):
    return dict(FIXED, N=int(fusion["N"]), C_base=float(fusion["C_base"]), delta=float(delta),
                **{"lambda": float(fusion["lambda"])})


def run_tag(params):
    if all(_same(params[k], V0[k]) for k in SETTING_KEYS):
        return "v0"
    return "hp-N%d-C%g-L%g-D%g" % (params["N"], params["C_base"], params["lambda"], params["delta"])


def write_plan(path, runs):
    with open(path, "w", encoding="utf-8") as f:
        for tag, params in runs:
            f.write("%s\t%s\n" % (tag, " ".join("--set neural_btom.%s=%s" % (key, json.dumps(params[key]))
                                                 for key in SETTING_KEYS)))
    print("plan: %d run(s) -> %s" % (len(runs), path))


def _locate(v0, out):
    v0 = os.path.normpath(v0)
    val_dir = os.path.dirname(os.path.dirname(v0))
    out = out or os.path.join(val_dir, "_selection")
    os.makedirs(out, exist_ok=True)
    return v0, val_dir, os.path.basename(v0), out


# ---------- Stage 1: offline sweep over V0 ----------

def load_records(run_dir):
    labels = {o["t"]: o["label"] for o in _read(run_dir, "outcomes.jsonl")}
    return [{"prior": p["details"]["system1"]["prior"], "label": labels[p["t"]],
             "chains": [(c["action"], c["mean_entropy"]) for c in p["details"]["chains"]]}
            for p in _read(run_dir, "predictions.jsonl")
            if p["t"] in labels and p["details"].get("system1") and p["details"].get("chains")]


def evaluate(records, labels, *, n, c_base, lam, gamma, k, n_bins):
    y_true, y_pred, conf, correct = [], [], [], []
    for r in records:
        posterior = fuse(r["prior"], r["chains"][:n], labels, gamma=gamma, k=k, c_base=c_base, lam=lam).posterior
        pred = Prediction.from_distribution(posterior, labels)
        y_true.append(r["label"])
        y_pred.append(pred.action)
        conf.append(pred.confidence)
        correct.append(pred.action == r["label"])
    return {"accuracy": accuracy(y_true, y_pred), "mcc": mcc(y_true, y_pred),
            "ece": expected_calibration_error(conf, correct, n_bins=n_bins)}


def sweep(records):
    rows = []
    for n, c_base, lam in itertools.product(N_GRID, C_GRID, LAMBDA_GRID):
        scores = evaluate(records, LABELS, n=n, c_base=c_base, lam=lam, gamma=FIXED["gamma"], k=FIXED["K"],
                          n_bins=ECE_BINS)
        rows.append(dict({"N": n, "C_base": c_base, "lambda": lam}, **scores))
    return rows


def choose_fusion(rows):
    best = max(r["mcc"] for r in rows)
    best_by_n = {n: max(r["mcc"] for r in rows if r["N"] == n) for n in N_GRID}
    n_star = min(n for n in N_GRID if best_by_n[n] >= best - N_TOLERANCE)
    at_n = [r for r in rows if r["N"] == n_star]
    top = max(r["mcc"] for r in at_n)
    near = [r for r in at_n if r["mcc"] >= top - TIE]
    return {"best_mcc": best, "best_mcc_by_N": best_by_n, "N_star": n_star, "near_best": len(near),
            "choice": min(near, key=lambda r: (r["ece"], -r["mcc"]))}


def edge_warnings(choice):
    return ["%s=%g is at the edge of its grid %s" % (key, choice[key], list(grid))
            for key, grid in (("C_base", C_GRID), ("lambda", LAMBDA_GRID)) if choice[key] in (min(grid), max(grid))]


def stage_fusion(v0, out):
    _check_complete(v0)
    hp = _hyperparameters(v0)
    differ = {k: hp.get(k) for k in SETTING_KEYS if not _same(hp.get(k), V0[k])}
    if differ:
        raise SystemExit("%s is not the R1 reference run %s: it was run with %s" % (v0, json.dumps(V0), json.dumps(differ)))
    records = load_records(v0)
    triggered = sum(1 for o in _read(v0, "outcomes.jsonl")
                    if ((o.get("observe") or {}).get("adaptation") or {}).get("triggered"))
    print("V0 %s: %d instances, adaptation triggered %d times -> offline sweep %s"
          % (v0, len(records), triggered, "exact" if triggered == 0 else
             "APPROXIMATE (V0's chains are held fixed for every setting)"))
    rows = sweep(records)
    pick = choose_fusion(rows)
    choice = pick["choice"]
    ranked = sorted(rows, key=lambda r: (-r["mcc"], r["ece"]))
    print("%4s %7s %6s | %8s %8s %8s" % ("N", "C_base", "lambda", "acc", "mcc", "ece"))
    for r in ranked[:12]:
        print("%4d %7g %6g | %8.4f %8.4f %8.4f %s" % (r["N"], r["C_base"], r["lambda"], r["accuracy"], r["mcc"],
                                                     r["ece"], "<- choice" if r is choice else ""))
    print("best validation MCC per N: %s (overall best %.4f)"
          % (json.dumps({n: round(v, 4) for n, v in pick["best_mcc_by_N"].items()}), pick["best_mcc"]))
    print("CHOICE (smallest N within %.2f of the best MCC = %d; then max MCC, ties within %.3f -> lower ECE): %s"
          % (N_TOLERANCE, pick["N_star"], TIE, json.dumps({k: choice[k] for k in ("N", "C_base", "lambda", "mcc", "ece")})))
    for warning in edge_warnings(choice):
        print("WARNING: %s" % warning)

    print("STAGE 2 delta: fixed grid %g to %g, step 0.01 (%d runs)" % (DELTA_GRID[0], DELTA_GRID[-1], len(DELTA_GRID)))
    runs = {}
    for delta in DELTA_GRID:
        params = setting(choice, delta)
        runs[run_tag(params)] = params
    if "v0" in runs:
        print("the Stage-1 choice equals V0's setting, so V0 itself is the delta=%g candidate" % V0["delta"])
    _write_json(os.path.join(out, "stage1.json"),
                {"v0": v0, "n_instances": len(records), "adaptations_in_v0": triggered, "choice": choice,
                 "best_mcc": pick["best_mcc"], "best_mcc_by_N": pick["best_mcc_by_N"], "N_star": pick["N_star"],
                 "edge_warnings": edge_warnings(choice), "delta_grid": list(DELTA_GRID), "runs": runs, "rows": ranked})
    write_plan(os.path.join(out, "plan_delta.tsv"), [(t, p) for t, p in runs.items() if t != "v0"])
    return 0


# ---------- Stage 2: delta from online validation runs ----------

def _scores(y_true, preds):
    return {"accuracy": accuracy(y_true, [p.action for p in preds]), "mcc": mcc(y_true, [p.action for p in preds]),
            "ece": expected_calibration_error([p.confidence for p in preds],
                                              [p.action == y for p, y in zip(preds, y_true)], n_bins=ECE_BINS)}


def evaluate_run(val_dir, seed, params):
    tag = run_tag(params)
    run_dir = os.path.join(val_dir, "neural_btom@" + tag, seed)
    _check_complete(run_dir)
    hp = _hyperparameters(run_dir)
    for key in SETTING_KEYS:
        if not _same(hp.get(key), params[key]):
            raise SystemExit("%s was run with %s=%r, expected %r" % (run_dir, key, hp.get(key), params[key]))
    outcomes = _read(run_dir, "outcomes.jsonl")
    labels = {o["t"]: o["label"] for o in outcomes}
    preds = [(Prediction.from_record(p), labels[p["t"]]) for p in _read(run_dir, "predictions.jsonl") if p["t"] in labels]
    triggered = sum(1 for o in outcomes if ((o.get("observe") or {}).get("adaptation") or {}).get("triggered"))
    return dict(tag=tag, run_dir=run_dir, params=params, instances=len(preds), adaptations=triggered,
                **_scores([y for _, y in preds], [p for p, _ in preds]))


def stage_delta(v0, out):
    v0, val_dir, seed, out = _locate(v0, out)
    with open(os.path.join(out, "stage1.json"), "r", encoding="utf-8") as f:
        stage1 = json.load(f)
    results = [evaluate_run(val_dir, seed, params) for params in stage1["runs"].values()]
    best = max(r["mcc"] for r in results)
    winner = min((r for r in results if r["mcc"] >= best - TIE), key=lambda r: (r["ece"], -r["mcc"]))
    for r in results:
        print("delta %-5g | %5d inst | acc %.4f mcc %.4f ece %.4f | adaptations %5d | %s %s"
              % (r["params"]["delta"], r["instances"], r["accuracy"], r["mcc"], r["ece"], r["adaptations"],
                 r["run_dir"], "<- choice" if r is winner else ""))
    print("CHOICE (max MCC; ties within %.3f -> lower ECE): delta = %g" % (TIE, winner["params"]["delta"]))
    selected = winner["params"]
    print("selected neural_btom settings: %s" % json.dumps(selected))
    current = load_config().get("neural_btom", {})
    changed = {k: {"config.json": current.get(k), "selected": selected[k]}
               for k in SETTING_KEYS if not _same(current.get(k), selected[k])}
    if changed:
        print("differs from config.json: %s" % json.dumps(changed))
        print("note: changing config.json makes the existing test runs refuse to resume (their settings no longer match)")
    else:
        print("config.json already holds the selected settings")
    _write_json(os.path.join(out, "selection.json"), {"results": results, "selected": winner,
                                                      "differs_from_config": changed})
    return 0


def plan_v0(out):
    os.makedirs(out, exist_ok=True)
    write_plan(os.path.join(out, "plan_v0.tsv"), [("v0", V0)])
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Neural BToM hyperparameter selection on a validation stream")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan-v0", help="write the settings of the reference run V0 (the R1 setting)")
    s.add_argument("--out", required=True)
    for name, text in (("fusion", "Stage 1: offline sweep of N, C_base, lambda; plans the delta runs"),
                       ("delta", "Stage 2: pick delta from its validation runs")):
        s = sub.add_parser(name, help=text)
        s.add_argument("v0", help="run directory of V0, e.g. runs/finance/ACL18/Validation/neural_btom@v0/seed0")
        s.add_argument("--out", default=None, help="default: <split dir>/_selection")
    args = p.parse_args(argv)
    if args.cmd == "plan-v0":
        return plan_v0(args.out)
    if args.cmd == "fusion":
        v0, _, _, out = _locate(args.v0, args.out)
        return stage_fusion(v0, out)
    return stage_delta(args.v0, args.out)


if __name__ == "__main__":
    sys.exit(main())
