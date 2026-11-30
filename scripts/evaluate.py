"""Offline benchmark. See README.md for inputs and reproducibility.

Run from the checkout: python -m scripts.evaluate --help
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from heapq import nsmallest
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from tri.api import Action, Catalog, Tri, TriConfig, build_from_dict, load_run
from tri.game.patch import PatchLog


def identity(build):
    return build.build_id or build.signature()


def split_builds(builds, fraction, seed, cutoff=None):
    """Keep exact duplicate signatures and supplied lineage IDs together."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    keys = []
    for b in builds:
        sig = ("picks", b.signature())
        key = ("lineage", (b.meta or {}).get("lineage_id") or b.build_id) if (
            (b.meta or {}).get("lineage_id") or b.build_id) else sig
        parent[root(sig)] = root(key)
        keys.append(key)
    groups = [root(k) for k in keys]
    if cutoff is not None:
        dated = [b.timestamp is not None and math.isfinite(b.timestamp) for b in builds]
        test_groups = {g for b, g, ok in zip(builds, groups, dated) if ok and b.timestamp >= cutoff}
        train = [b for b, g, ok in zip(builds, groups, dated)
                 if ok and b.timestamp < cutoff and g not in test_groups]
        test = [b for b, ok in zip(builds, dated) if ok and b.timestamp >= cutoff]
        return train, test
    distinct = sorted(set(groups), key=repr)
    n = min(len(distinct) - 1, max(1, round(len(distinct) * fraction)))
    chosen = {distinct[i] for i in np.random.default_rng(seed).permutation(len(distinct))[:n]}
    return ([b for b, g in zip(builds, groups) if g not in chosen],
            [b for b, g in zip(builds, groups) if g in chosen])


def mask_build(build, fraction, rng):
    """Mask both kinds when present; preserve stats, context, and slot targets."""
    hidden = set()
    for picks in (build.talents, build.mantras):
        if picks:
            n = max(1, round(len(picks) * fraction))
            hidden.update(rng.choice(sorted(picks), n, replace=False).tolist())
    return replace(build, talents=[x for x in build.talents if x not in hidden],
                   mantras=[x for x in build.mantras if x not in hidden]), hidden


def proportion(n, d):
    return n / d if d else None


def distribution(rows, ids):
    """Paired corpus/completion rates, measured in the full target build's region."""
    index = {it: i for i, it in enumerate(ids)}
    n, p = len(rows), len(ids)
    if not n:
        return None

    def matrix(side):
        coords = [(j, index[x]) for j, r in enumerate(rows) for x in r[side] if x in index]
        y, x = zip(*coords) if coords else ([], [])
        return csr_matrix((np.ones(len(x), dtype=np.float64), (y, x)), shape=(n, p))

    truth, generated = matrix("truth"), matrix("generated")
    a, b = [np.asarray(x.sum(axis=0)).ravel() / n for x in (truth, generated)]
    union = (a + b) > 0
    co_a, co_b = [(x.T @ x).toarray() / n for x in (truth, generated)]
    mask = np.triu((co_a + co_b) > 0, k=1)
    order = sorted(np.flatnonzero(union), key=lambda i: (-abs(a[i] - b[i]), ids[i]))[:10]
    pair_error = np.abs(co_a - co_b)
    pairs = nsmallest(10, zip(*np.nonzero(mask)), key=lambda ij: (-pair_error[ij], ids[ij[0]], ids[ij[1]]))
    sizes = {}
    for k, kind in enumerate(("talents", "mantras")):
        x = np.array([r["target_size"][k] for r in rows])
        y = np.array([r["generated_size"][k] for r in rows])
        sizes[kind] = dict(corpus_mean=float(x.mean()), generated_mean=float(y.mean()),
                           mean_absolute_error=float(np.abs(x - y).mean()),
                           corpus_histogram=dict(sorted(Counter(x.tolist()).items())),
                           generated_histogram=dict(sorted(Counter(y.tolist()).items())))
    return dict(
        pick_rate_mae=float(np.abs(a - b)[union].mean()) if union.any() else None,
        observed_items=int(union.sum()),
        item_pick_rates={ids[i]: dict(corpus=float(a[i]), generated=float(b[i])) for i in np.flatnonzero(union)},
        largest_pick_rate_errors=[dict(item=ids[i], corpus=float(a[i]), generated=float(b[i])) for i in order],
        cooccurrence_mae=float(pair_error[mask].mean()) if mask.any() else None,
        observed_pairs=int(mask.sum()), sizes=sizes,
        largest_cooccurrence_errors=[dict(items=[ids[i], ids[j]], corpus=float(co_a[i, j]),
                                           generated=float(co_b[i, j])) for i, j in pairs],
        exact_slot_count_share=proportion(sum(r["target_size"] == r["generated_size"] for r in rows), n),
    )


def completion_metrics(tri, builds, fraction, seed):
    rng = np.random.default_rng(seed)
    rows, regions = [], defaultdict(list)
    for b in builds:
        partial, hidden = mask_build(b, fraction, rng)
        if not hidden:
            continue
        region = tri.space.reading(tri.space.point(b, loo=False).u).region
        capacity = len(b.talents), len(b.mantras)
        ans = tri.complete(partial, capacity=capacity)
        items = set(ans.items())
        row = dict(hidden=len(hidden), hits=len(items & hidden), truth=b.item_set(),
                   generated=items, target_size=capacity, generated_size=(len(ans.talents), len(ans.mantras)))
        rows.append(row)
        regions[region].append(row)

    def summarize(group):
        hidden, hits = [sum(r[k] for r in group) for k in ("hidden", "hits")]
        return dict(builds=len(group), hidden=hidden, recovered=hits, recall=proportion(hits, hidden),
                    distribution=distribution(group, tri.catalog.ids))

    return dict(overall=summarize(rows),
                by_region={k: dict(name=tri.space.region_names[k], **summarize(rs))
                           for k, rs in sorted(regions.items())})


def review_folds(reviews, similarity, threshold=0.95):
    by_build = defaultdict(list)
    for r in reviews:
        by_build[identity(r.original)].append(r)
    latest = {key: sorted(rs, key=lambda r: (r.timestamp is not None, r.timestamp or 0))[-1]
              for key, rs in by_build.items()}
    for key, r in latest.items():
        exclude = {rr.review_id for k, rs in by_build.items()
                   if k == key or similarity(r.review_id, latest[k].review_id) >= threshold for rr in rs}
        yield r, exclude


def review_metrics(tri, seed):
    """Historical LOBO metric (default review, micro-pooled add/remove F1)."""
    if not tri.reviews:
        raise ValueError("Review benchmark needs stored reviews")
    rows = []
    for truth, exclude in review_folds(tri.reviews, tri.ledger.similarity):
        fold = tri.with_reviews([r for r in tri.reviews if r.review_id not in exclude])
        ans = fold.review(truth.original, 1)[0]
        expected = {(o.action.value, o.item_id) for o in truth.operations
                    if o.action in (Action.ADD, Action.REMOVE)}
        actual = {(c.action, c.item) for c in ans.changes if c.action in {"add", "remove"}}
        rows.append([sum((a, i) in expected for a, i in actual if a == kind)
                     for kind in ("add", "remove")] +
                    [sum(a == kind for a, _ in s) for s in (actual, expected) for kind in ("add", "remove")])
    counts = np.asarray(rows)
    add, remove, pa, pr, ta, tr = counts.sum(0).tolist()
    rng = np.random.default_rng(seed)
    totals = counts[rng.integers(len(rows), size=(1000, len(rows)))].sum(1)
    hits, denom = 2 * totals[:, :2].sum(1), totals[:, 2:].sum(1)
    f1_draws = np.divide(hits, denom, out=np.zeros(1000), where=denom > 0)
    agreement, detail = tri.review_agreement(detail=True)
    return dict(units=len(rows), f1=proportion(2 * (add + remove), pa + pr + ta + tr),
                f1_bootstrap_se=float(f1_draws.std(ddof=1)),
                add_precision=proportion(add, pa), remove_precision=proportion(remove, pr),
                recall=proportion(add + remove, ta + tr), expected_edits=ta + tr, predicted_edits=pa + pr,
                agreement=agreement, agreeing_reviews=sum(r["agreement"] == 1 for r in detail),
                active_reviews=len(detail))


def read_json(path):
    return json.loads(path.read_text())


def input_hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def review_run(run, snapshot):
    # Use the operational adapter only at the offline CLI boundary. No network.
    from bot.ingest import is_audit_row, review_from_row
    from bot.service import ModelService

    data = read_json(snapshot)
    svc = ModelService(str(run))
    report = svc.set_memory([review_from_row(row) for row in data["reviews"] if not is_audit_row(row)],
                            data.get("locators", []))
    for key, setter in (("tri_rules", svc.set_rules), ("item_values", svc.set_values),
                        ("tri_answers", svc.set_answers)):
        if key in data:
            setter(data[key])
    return svc.tri, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("builds", "catalog", "patches", "config", "run", "snapshot", "output"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--cutoff", type=float, help="Patch time as Unix seconds (test includes cutoff)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--hide-fraction", type=float, default=0.25)
    p.add_argument("--test-limit", type=int, default=500)
    a = p.parse_args(argv)
    if not (a.builds or a.run) or (a.builds and not a.catalog) or (a.snapshot and not a.run):
        p.error("supply --builds with --catalog and/or --run; --snapshot requires --run")
    if not (0 < a.test_fraction < 1 and 0 < a.hide_fraction < 1 and a.test_limit > 0):
        p.error("fractions must be between 0 and 1, and --test-limit positive")
    out = dict(settings={k: v for k, v in vars(a).items() if not isinstance(v, Path)},
               input_sha256={k: input_hash(v) for k, v in vars(a).items()
                             if isinstance(v, Path) and k not in {"output", "run"}},
               random_split=None, temporal_split=None, reviews=None)
    if a.builds:
        catalog = Catalog.from_json(str(a.catalog))
        raw = read_json(a.builds)
        if not isinstance(raw, list):
            p.error("--builds must be a JSON array of Build objects")
        builds = [build_from_dict(x) for x in raw]
        if not all(len(b.items()) == len(b.item_set()) and b.item_set() <= catalog.items.keys()
                   for b in builds):
            p.error("--builds must be normalized, with unique picks known to --catalog")
        n_raw = len(builds)
        builds = [b for b in builds if b.items() and not any(catalog.voi_only(x) for x in b.items())]
        out["corpus"] = dict(input_builds=n_raw, evaluated_ruleset_builds=len(builds),
                             dated=sum(b.timestamp is not None and math.isfinite(b.timestamp) for b in builds))
        patches = PatchLog.from_json(read_json(a.patches)) if a.patches else PatchLog()
        for key, cutoff in (("random_split", None), ("temporal_split", a.cutoff)):
            if key == "temporal_split" and cutoff is None:
                continue
            train, test = split_builds(builds, a.test_fraction, a.seed, cutoff)
            if not train or not test:
                out[key] = dict(train=len(train), test=len(test), unavailable="empty split")
                continue
            cfg = TriConfig.from_dict(read_json(a.config)) if a.config else TriConfig()
            cfg.seed = cfg.space.seed = a.seed
            model = Tri(catalog, cfg)
            model.patches = PatchLog([x for x in patches.patches if cutoff is None or x.time < cutoff])
            start = perf_counter()
            fit = model.fit(train)
            fit_secs = perf_counter() - start
            order = np.random.default_rng(a.seed).permutation(len(test))[:a.test_limit]
            result = completion_metrics(model, [test[i] for i in order], a.hide_fraction, a.seed)
            out[key] = dict(train=len(train), fit_reference_builds=fit["builds"], test=len(test),
                            fit_seconds=fit_secs, evaluate_seconds=perf_counter() - start - fit_secs, **result)
    if a.run:
        start = perf_counter()
        model, report = review_run(a.run, a.snapshot) if a.snapshot else (load_run(a.run), None)
        out["reviews"] = dict(load=report, **review_metrics(model, a.seed))
        out["reviews"]["seconds"] = perf_counter() - start
    encoded = json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
