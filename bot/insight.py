"""Text views of archetypes, authored rules and items."""
from __future__ import annotations

import os
import threading
from typing import List, Optional
import numpy as np

ATLAS_SAMPLE = int(os.environ.get("TRI_ATLAS_SAMPLE", "3000"))
LOCK = threading.Lock()                 # atlas cache; taken before svc.lock


def _key(svc) -> tuple:
    t = svc.tri
    rid = t.reviews[-1].review_id if t.reviews else None
    locs = tuple(sorted((l.locator_id, l.archetype) for l in (t.locators or [])))
    return (id(t.space), len(t.reviews), rid, locs, len(t.patches.patches) if t.patches is not None else 0)


class _Cache:
    def __init__(self):
        self.key = None
        self.atlas = self.view = self.cands = None


def _cache(svc) -> _Cache:
    c = getattr(svc, "_insight_cache", None)
    if c is None:
        c = svc._insight_cache = _Cache()
    k = _key(svc)
    if c.key != k:
        c.__init__()
        c.key = k
    return c


def _atlas(svc):
    from tri.api import categorize as C
    from tri.api import insight as V
    c = _cache(svc)
    if c.atlas is None:
        c.atlas = C.build_atlas(svc.tri, sample=ATLAS_SAMPLE)
    if c.cands is None:
        c.cands = C.discover(svc.tri, c.atlas)
    if c.view is None:
        c.view = V.atlas_view(svc.tri, c.atlas, candidates=c.cands)
    return c


def _arch_index(at, name: Optional[str]) -> int:
    i = at.index(name or "")
    if i is None:
        raise ValueError(f"unknown archetype {name!r}; one of: " + ", ".join(at.names[:8])
                         + (f" (+{len(at.names) - 8} more)" if len(at.names) > 8 else ""))
    return i


def _item(svc, name: str) -> str:
    it = svc.resolve(name) if name else None
    if it is None or it not in svc.tri.catalog.index:
        raise ValueError(f"unknown item {name!r}")
    return it


def _tells(tri, name: str, k: int = 2) -> List[dict]:
    """The picks that tell a locator archetype from its twins: the archetypes the map
    confuses it with whose split passed the held-out check.
    [{name, items: [{item, sign}], symbol}]."""
    ls = tri.locset
    if ls is None or not ls.refining:
        return []
    from tri.api import archetype_key
    key = archetype_key(name)
    if key not in ls.kix:
        return []
    a = ls.kix[key]
    out = []
    for q in sorted(ls.pair_of(key), key=lambda q: -q["overlap"])[:k]:
        other = ls.keys[q["b"] if q["a"] == a else q["a"]]
        its = [dict(item=tri.catalog.ids[i], sign=1 if lo > 0 else -1) for i, lo in ls.distinct(key, other, 5)]
        if its:
            sym = f"{ls.names[key]} ↔ {ls.names[other]}: " + " ".join(
                ("+" if t["sign"] > 0 else "−") + t["item"] for t in its)
            out.append(dict(name=ls.names[other], overlap=q["overlap"], items=its, symbol=sym))
    return out


def insight(svc, kind: str, archetype: Optional[str] = None, item: Optional[str] = None,
            build=None, limit: int = 10) -> dict:
    """See the module docstring. Returns dict(text, data)."""
    from tri.api import categorize as C
    from tri.api import insight as V
    tri = svc.tri
    data, text = {}, ""
    if kind == "categorize":
        with svc.lock:
            cat = C.categorize(tri, build)
        cat.pop("u", None)
        return dict(text=cat["text"], data=cat)
    if kind == "atlas":
        with LOCK, svc.lock:
            c = _atlas(svc)
            at = c.atlas
            data = dict(names=at.names, shares=[round(float(s), 4) for s in at.share],
                        located=round(float(at.w[at.placed].sum() / max(at.w.sum(), 1e-12)), 4),
                        readings={k: int((at.kind == k).sum()) for k in C.READINGS}, candidates=len(c.cands),
                        source=at.source)
        return dict(text=f"{len(at.names)} archetypes · {100 * data['located']:.0f}% located", data=data)
    if kind in ("rules", "lookup"):
        from tri.api import statements as ST
        with svc.lock:
            it = _item(svc, item) if item else None
            if kind == "lookup":
                return dict(text=it, data=ST.lookup(tri, it))
            data = ST.model_rules(tri, it, limit=limit or 25)
            return dict(text=f"{data['total']} rules", data=data)
    if kind not in ("card", "suggest", "quality"):
        raise ValueError(f"unknown insight: {kind}")
    with LOCK, svc.lock:
        c = _atlas(svc)
        at = c.atlas
        if kind == "card":
            a = _arch_index(at, archetype)
            nm = at.names[a]
            card = V.archetype_card(tri, at, a)
            data = dict(name=nm, builds=card["builds"], share=card["share"], readings=card["readings"],
                        neighbours=[dict(name=n["name"], distance=round(n["distance"], 3),
                                         items=[s["item"] for s in n["items"]]) for n in card["neighbours"]],
                        tells=_tells(tri, nm), consensus=card.get("consensus", []))
            text = nm
        elif kind == "suggest":
            rows = []
            for cd in c.cands:
                rows.append(dict(id=cd["id"], builds=cd["builds"], share=round(cd["share"], 4), medoid=cd["medoid"],
                                 signature=[s["item"] for s in cd["signature"]],
                                 nearest=[dict(name=n["name"], distance=round(n["distance"], 3)) for n in cd["nearest"]],
                                 growth=cd["growth"]))
            data = dict(candidates=rows, unplaced=int((~at.placed).sum()))
            text = f"{len(rows)} candidates"
        elif kind == "quality":
            data = C.quality(tri, at)
            text = f"located {100 * data['located_share']:.0f}%"
    return dict(text=text, data=data)


# ------------------------------------------------------------------ intersections (inline [A ^ B ^ C])
def intersect(svc, names: List[str], k: int = 3, exclude=(), picks: int = 8) -> dict:
    """k representative builds where the named archetypes meet
    (tri.analysis.categorize.intersection); each with its archetype shares
    and its picks with the highest field worth."""
    from tri.api import categorize as C

    from .links import canonical_link, parse_build_link
    with LOCK, svc.lock:
        at = _atlas(svc).atlas
        S = [_arch_index(at, n) for n in names]
        res = C.intersection(at, S, k=k, exclude=set(exclude))
        cat = at.bm.catalog
        for r in res["rows"]:
            i = r["i"]
            have = np.flatnonzero(at.X[i])
            order = have[np.argsort(-np.asarray(at.Q[i], float)[have])]
            r["talents"] = [cat.ids[t] for t in order if cat.items[cat.ids[t]].kind == "talent"][:picks]
            r["mantras"] = [cat.ids[t] for t in order if cat.items[cat.ids[t]].kind == "mantra"][:picks // 2]
            link = None
            if r["id"]:
                try:
                    parse_build_link(str(r["id"]))
                    link = canonical_link(str(r["id"]))
                except Exception:
                    link = None
            r["link"] = link
    arch = res["archetypes"]
    if len(set(arch)) < 2:
        raise ValueError("name at least two different archetypes")
    lines = [" ^ ".join(arch)]
    if not res["rows"]:
        lines.append("no builds to show")
    best = max((r["strength"] for r in res["rows"]), default=0.0)
    if res["rows"] and best < 0.5:
        lines.append(f"weak intersection: the best build keeps {100 * best:.0f}% of an even split; nearest builds:")
    if not res["near_locators"]:
        lines.append("few builds near a locator here; reading the whole sample")
    for n, r in enumerate(res["rows"], 1):
        name = f"[{r['id']}](<{r['link']}>)" if r["link"] else str(r["id"] or f"build {r['i']}")
        sh = " · ".join(f"{a} {100 * p:.0f}%" for a, p in r["shares"].items())
        lines.append(f"{n}. {name} · strength {r['strength']:.2f} · {sh}")
        if r["talents"]:
            lines.append("   talents: " + ", ".join(r["talents"]))
        if r["mantras"]:
            lines.append("   mantras: " + ", ".join(r["mantras"]))
    return dict(text="\n".join(lines), data=res)
