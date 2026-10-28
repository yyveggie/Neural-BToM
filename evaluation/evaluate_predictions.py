from __future__ import annotations

import argparse
import logging
import sys

from evaluation.metrics import encode_labels, confusion_matrix, summarize
from evaluation.runs import domain_labels, infer_domain, load_run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Metrics of one prequential run.")
    parser.add_argument("run_dir")
    parser.add_argument("--include-incomplete", action="store_true",
                        help="evaluate the observed part of a run without a DONE marker")
    parser.add_argument("--n-bins", type=int, default=10, help="ECE bins")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    records = load_run(args.run_dir, include_incomplete=args.include_incomplete)
    if not records:
        print("No observed predictions in %s" % args.run_dir)
        return 1
    domain = infer_domain(args.run_dir, records)
    labels = domain_labels(domain) or None
    y_true = [r["label"] for r in records]
    y_pred = [r["action"] for r in records]
    metrics = summarize(y_true, y_pred, [r["confidence"] for r in records],
                        [r["distribution"] for r in records], domain=domain, positive="UP",
                        labels=labels, n_bins=args.n_bins)
    print("Run      : %s" % args.run_dir)
    print("Domain   : %s" % domain)
    for name, value in metrics.items():
        print("%-18s %s" % (name, int(value) if name == "n" else "%.4f" % value))
    true_codes, pred_codes, order = encode_labels(y_true, y_pred, labels)
    matrix = confusion_matrix(true_codes, pred_codes, len(order))
    print("Confusion matrix (rows = label, columns = prediction):")
    print(" " * 8 + " ".join("%8s" % label for label in order))
    for label, row in zip(order, matrix):
        print("%-8s" % label + " ".join("%8d" % v for v in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
