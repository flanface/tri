"""Checks used by explicit model fitting; never run when a review is stored."""
from __future__ import annotations

import copy
from typing import List, Sequence

import numpy as np

from tri.core.types import Action, Build, Kind, Review
from tri.rules.passes import CENTRAL, FOUNDATIONAL, LUXURY


def _no_rules(tri):
    """An engine with pass rules switched off (worth only)."""
    eng = tri.engine()
    eng.rb = copy.copy(eng.rb)
    eng.rb.rules = []
    return eng


def _popularity_fill(tri, b: Build, n: int, kind: Kind) -> List[str]:
    c = tri.catalog
    p = tri._worth.prior
    avail = c.availability_in(b)
    sel = set(b.items())
    out = []
    for t in np.argsort(-p):
        it = c.ids[t]
        if len(out) >= n:
            break
        if c.items[it].kind != kind or it in sel or not avail[t]:
            continue
        x = c.items[it]
        if any(e in sel for e in x.exclusive_with) or any(it in c.items[s].exclusive_with for s in sel):
            continue
        if x.prerequisites and not all(q in sel for q in x.prerequisites):
            continue
        sel.add(it); out.append(it)
    return out


def completion_benchmark(tri, builds: Sequence[Build], hide_frac: float = 0.3, n: int = 1000,
                         seed: int = 0) -> dict:
    """Refill hidden talents of held-out builds (see module docstring)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(builds))[:n]
    eng, eng0 = tri.engine(), _no_rules(tri)
    score = {"tri": 0.0, "worth_only": 0.0, "popularity": 0.0}
    by_pass = {name: {p: [0, 0] for p in (FOUNDATIONAL, CENTRAL, LUXURY)} for name in score}
    total = hidden_n = 0
    cats = tri.categories()
    for i in order:
        b = builds[int(i)]
        tal = [t for t in b.talents if t in tri.catalog.index]
        k = int(len(tal) * hide_frac)
        if k == 0:
            continue
        hide = set(rng.choice(tal, k, replace=False).tolist())
        vis = copy.copy(b)
        vis.talents = [t for t in b.talents if t not in hide]
        vis.mantras = [m for m in b.mantras if m in tri.catalog.index]
        cap = (len(tal), len(vis.mantras))
        got_tri = {c.item for c in eng.complete(vis, cap).changes if c.action == "add"}
        got_w = {c.item for c in eng0.complete(vis, cap).changes if c.action == "add"}
        got_p = set(_popularity_fill(tri, vis, k, Kind.TALENT))
        score["tri"] += len(got_tri & hide) / k
        score["worth_only"] += len(got_w & hide) / k
        score["popularity"] += len(got_p & hide) / k
        for name, got in (("tri", got_tri), ("worth_only", got_w), ("popularity", got_p)):
            for h in hide:
                ps = cats.get(h, LUXURY)
                by_pass[name][ps][0] += h in got; by_pass[name][ps][1] += 1
        total += 1; hidden_n += k
    out = {name: round(v / max(total, 1), 4) for name, v in score.items()}
    out.update(n=total, hidden=hidden_n, hide_frac=hide_frac,
               by_pass={name: {p: round(a / b, 4) if b else None for p, (a, b) in d.items()}
                        for name, d in by_pass.items()},
               hidden_by_pass={p: b for p, (a, b) in by_pass["tri"].items()})
    return out


def _ops_f1(engine, reviews: Sequence[Review]) -> float:
    """F1 of (action, item) operations, engine answers vs reviews."""
    tp = pp = tt = 0
    for r in reviews:
        alt = engine.review(r.original, 1, keep_size=True)[0]
        P = {(c.action, c.item) for c in alt.changes}
        T = {(o.action.value, o.item_id) for o in r.operations if o.action in (Action.ADD, Action.REMOVE)}
        tp += len(P & T); pp += len(P); tt += len(T)
    if pp + tt == 0:
        return 1.0
    return 2 * tp / (pp + tt)
