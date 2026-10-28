#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from core.config import load_config, public_config, resolve_path
from core.domains import get_domain
from experiments.prequential import RUN_CONFIG, run_prequential

logger = logging.getLogger("neural_btom.run")


def predictive_sections(method):
    own = "neural_btom" if method.split("@")[0].startswith("neural_btom") else "baselines"
    return (own, "finance", "psychiatry")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=("finance", "psychiatry"), default="finance")
    p.add_argument("--dataset", default="ACL18", help="finance: ACL18 | CMIN-US | CMIN-CN (ignored for psychiatry)")
    p.add_argument("--split", default=None, help="finance: Test (default) | Validation | Train; psychiatry: test")
    p.add_argument("--method", default="neural_btom")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--stocks", nargs="*", default=None, help="restrict a finance stream to these stocks")
    p.add_argument("--limit", type=int, default=None, help="only the first N instances (smoke tests)")
    p.add_argument("--config", default=None, help="path to config.json")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   help="override a setting, e.g. --set neural_btom.delta=0.5 (value parsed as JSON)")
    p.add_argument("--tag", default=None, help="suffix for the method directory when settings are overridden")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--replay-file", default=None, help="prediction file of an external model (cmin, ...)")
    p.add_argument("--workers", type=int, default=1,
                   help="predict the instances of one release step (trading date) concurrently")
    p.add_argument("--mock-llm", action="store_true",
                   help="offline dry run with a fake LLM (outputs are meaningless; written to runs_mock/)")
    return p.parse_args(argv)


def apply_overrides(config, overrides):
    for item in overrides:
        key, _, raw = item.partition("=")
        if not key or not _:
            raise ValueError("--set expects key.path=value, got %r" % item)
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def build_stream(args, config):
    if args.domain == "finance":
        from data.financial import build_stream as finance_stream
        fin = config["finance"]
        split = args.split or "Test"
        stream = finance_stream(args.dataset, split, window_size=int(fin["window_size"]), stocks=args.stocks,
                                anonymize_entities=bool(fin["anonymize_entities"]), mask_dates=bool(fin["mask_dates"]),
                                max_posts_per_day=fin.get("max_posts_per_day"))
        dataset = args.dataset
    else:
        from data.psychiatric import build_stream as psych_stream
        split = args.split or "test"
        stream = psych_stream(config["psychiatry"], split=split)
        dataset = "PSY"
    if args.limit:
        stream = stream[: args.limit]
        split = "%s_first%d" % (split, args.limit)
    return dataset, split, stream


def check_resumable(run_dir, config, method="neural_btom", backbone=None, provider=None):
    path = os.path.join(run_dir, RUN_CONFIG)
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        previous = json.load(f).get("config", {})
    for section in predictive_sections(method):
        if previous.get(section) != config.get(section):
            raise RuntimeError("%s was created with different '%s' settings; use --tag or another --runs-dir"
                               % (run_dir, section))
    old_model = (previous.get("backbone") or {}).get("model")
    if backbone and old_model and old_model != backbone:
        raise RuntimeError("%s was run with backbone %s, not %s; use another --runs-dir" % (run_dir, old_model, backbone))
    old_provider = (previous.get("backbone") or {}).get("provider")
    interchangeable = set((config.get("api") or {}).get("interchangeable_providers") or [])
    if provider and old_provider and old_provider != provider and {old_provider, provider} <= interchangeable:
        logger.warning("%s: resuming through provider %s (started on %s; listed as interchangeable)",
                       run_dir, provider, old_provider)
    elif provider and old_provider and old_provider != provider:
        raise RuntimeError("%s was run through provider %s, not %s; use another --runs-dir"
                           % (run_dir, old_provider, provider))


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    apply_overrides(config, args.overrides)
    if args.overrides and not args.tag:
        logger.warning("settings overridden without --tag: results go to the default method directory")

    domain_kwargs = {}
    if args.domain == "psychiatry":
        domain_kwargs["categories_file"] = resolve_path(config, config["psychiatry"]["categories_file"])
    domain = get_domain(args.domain, **domain_kwargs)
    dataset, split, stream = build_stream(args, config)
    if not stream:
        logger.error("empty stream")
        return 1

    default_root = "runs_mock" if args.mock_llm else config["paths"]["runs_dir"]
    runs_dir = resolve_path(config, args.runs_dir or default_root)
    method_dir = args.method + ("@" + args.tag if args.tag else "")
    if args.mock_llm:
        logger.warning("MOCK LLM: outputs are random placeholders for testing the pipeline, not results")

    from experiments.registry import build_predictor
    for seed in args.seeds:
        run_dir = os.path.join(runs_dir, args.domain, dataset, split, method_dir, "seed%d" % seed)
        predictor = build_predictor(args.method, domain, config, dataset=dataset, mock_llm=args.mock_llm,
                                    mock_seed=seed, replay_file=args.replay_file, runs_dir=runs_dir)
        llm = getattr(predictor, "llm", None)
        check_resumable(run_dir, config, args.method, getattr(llm, "model", None), getattr(llm, "provider", None))
        handler = logging.FileHandler(os.path.join(_ensure(run_dir), "run.log"), encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        try:
            logger.info("%s | %s %s %s | seed %d | %d instances -> %s", predictor.name, args.domain, dataset,
                        split, seed, len(stream), run_dir)
            run_cfg = public_config(config)
            if llm is not None:
                run_cfg["backbone"] = {"provider": llm.provider, "model": llm.model,
                                       "extra_body": llm.extra_body}
            run_cfg["cli"] = {k: v for k, v in vars(args).items() if k != "overrides"}
            run_cfg["cli"]["overrides"] = list(args.overrides)
            summary = run_prequential(predictor, stream, run_dir, seed, run_config=run_cfg,
                                      llm_usage=getattr(llm, "usage", None), workers=args.workers)
            logger.info("finished seed %d: accuracy %s, %d LLM calls", seed,
                        "n/a" if summary.accuracy is None else "%.4f" % summary.accuracy,
                        summary.llm_usage.get("calls", 0))
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
    return 0


def _ensure(path):
    os.makedirs(path, exist_ok=True)
    return path


if __name__ == "__main__":
    sys.exit(main())
