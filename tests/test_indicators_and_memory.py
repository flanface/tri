from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from bot.replies import Line, _apply_note, apply_reply
from bot.reviews import Draft, DraftError, ReviewDesk
from tri.api import Action, Build, Catalog, Item, Kind, Locator, Operation, Reason, Review, ReviewError, Tri, load_run, validate_review
from tri.core.codec import build_to_dict
from tri.engine.defs import TriConfig
from tri.engine.fitting import _Fitting
from tri.infer.engine import PassEngine
from tri.infer.scorer import weighted_score
from tri.model.defs import SpaceConfig, WorthConfig
from tri.model.matrix import BuildMatrix, before_item_time
from tri.model.space import ConceptSpace
from tri.model.worth import FieldWorth, RowStack
from tri.reviews.authority import ReviewLedger
from tri.reviews.defs import LocatorConfig
from tri.reviews.locators import LocatorSet
from tri.rules.passes import Rulebook


def _catalog():
    return Catalog({x: Item(x, Kind.TALENT) for x in ("A", "B")})


def _build(origin="Voidwalker", oath="Arcwarder", items=("A",)):
    return Build({}, {}, list(items), [], meta={"Origin": origin, "Oath": oath})


def test_load_run_identifies_invalid_review_before_loading_model(tmp_path):
    stale = Review("stale", _build(), [Operation(Action.ADD, "Missing", reason=Reason.GENERALLY_GOOD)], "e")
    with pytest.raises(ReviewError, match="review stale: unknown item Missing"):
        load_run(tmp_path, _catalog(), reviews=[stale])


def test_review_partners_match_both_contexts_and_survive_serialization(tmp_path):
    cat = _catalog()
    svc = NS(catalog=cat, resolve=lambda x: x if x in cat.index else None, archetypes=lambda: ["Gank"])
    desk = ReviewDesk(str(tmp_path / "drafts.json"))
    desk.drafts[1] = Draft(1, 1, "", "demo", "demo", 0, float("inf"), build_to_dict(_build()))
    result = apply_reply(desk, 1, "+ B SY > origin, Oath: arc warder\n# Gank: A, origin", svc)
    assert all(ok for _, _, ok in result.lines), result.text()
    review, _ = desk.review(desk.require(1), cat)
    assert review.operations[0].related == ["origin:Voidwalker", "oath:arc warder"]
    assert review.notes[0]["items"] == ["A", "origin:Voidwalker"]
    ledger = ReviewLedger([review], cat)
    assert ledger.claims_for(_build())["B"][0] == "add"
    assert "B" not in ledger.claims_for(_build(origin="Castaway"))
    assert "B" not in ledger.claims_for(_build(oath="Silentheart"))
    invalid = Review("bad", _build(), [Operation(Action.ADD, "B", reason=Reason.SYNERGY_WITH,
                                                related=["origin:Castaway"])], "r")
    with pytest.raises(ReviewError, match="does not match"):
        validate_review(invalid, cat)
    with pytest.raises(DraftError, match="Unknown archetype"):
        _apply_note(desk, 1, Line(1, "# Gnak: A", "note", note="Gnak: A"), svc)


def test_indicator_works_with_precomputed_vectors_and_respects_reach_and_chasm():
    cat = _catalog()
    space = NS(cfg=NS(bandwidth=1.), catalog=cat, ys=lambda builds: np.array([[-1.], [1.]]),
               u_of=lambda y: y)
    xa = (np.array([1., 0.]), np.ones(2))
    ls = LocatorSet([Locator("a", _build(), "Gank"), Locator("b", _build(), "Duel")], space,
                    LocatorConfig(refine=False, min_confidence=.6), reach=1.5, vec=lambda b: xa)
    ls.set_indicators([dict(key="gank", items=[0], tokens=["Origin: void walker"], u=np.array([0.]))])
    assert ls.tell_weight("gank", [0], ["origin:voidwalker"]) == 0
    u = np.array([0.])
    assert ls.note(u, b=_build(), xa=xa)[ls.kix["gank"]] > .8
    assert ls.note(u, b=_build(origin="Castaway"), xa=xa)[ls.kix["gank"]] == pytest.approx(.5)
    for point in (np.array([1.]), np.array([3.])):
        assert np.allclose(ls.note(point, b=_build(), xa=xa), ls.read_many(point[None])[0][0])
    assert ls.note(u, b=_build(), xa=xa, force="duel")[ls.kix["duel"]] == 1

    # Exercise the prediction path, which has the precomputed vectors as well as b.
    space.point = lambda *args, **kw: NS(u=u)
    space.reading = lambda *args, **kw: NS(regions=[(0, "region", 1.)])
    space.region_auto = []
    engine = PassEngine(cat, space, Rulebook(cat), None)
    engine.locset = ls
    engine._answer_weapon = lambda b: b
    engine._waive = lambda b, _: b
    engine._weapon_base = lambda b, m: (b, NS(forbid={}), m)
    engine._forbid_chain = lambda w: w
    engine._weapon_guard = lambda *args: set()
    engine._focus = lambda b, mem, avail, q, u: (avail, {})
    engine._score = lambda *args: dict(z=np.zeros(2), indicative={}, support=np.zeros(2))
    assert engine.situations(_build(), 1)[0].family == "gank"
    assert engine.situations(_build(origin="Castaway"), 1)[0].family is None
    engine.stated_for = lambda _: "duel"
    assert engine.situations(_build(), 1)[0].family == "duel"


def test_indicator_changes_close_family_call_in_reading_and_inference():
    cat = _catalog()
    u = np.array([.12])
    space = NS(cfg=NS(bandwidth=1.), catalog=cat, ys=lambda builds: np.array([[-1.], [1.]]),
               u_of=lambda y: y, point=lambda *args, **kw: NS(u=u), region_auto=[],
               reading=lambda *args, **kw: NS(regions=[(0, "region", 1.)]))
    ls = LocatorSet([Locator("a", _build(), "Gank"), Locator("b", _build(), "Duel")], space,
                    LocatorConfig(refine=False), reach=1.5,
                    vec=lambda b: (np.array([i in b.item_set() for i in cat.ids]), np.ones(2)))
    b = _build()
    tri = Tri(cat)
    tri.space, tri.locset = space, ls
    tri._embed = lambda _: np.array([0.])
    tri.reviews = [Review("tell", _build(), [], "reviewer",
                          notes=[{"kind": "archetype", "archetype": "Gank", "items": ["A", "Oath: Arc Warder"]}])]
    tri._sync_indicators()
    coarse = ls.read(u)
    assert coarse.best == "Duel" and .5 < coarse.confidence < .6
    assert ls.read(u, b=b, compete=True).archetype == "Gank"
    assert ls.read(u, b=b).archetype == "Duel"
    assert ls.indicated(u, b)[0]["review_id"] == "tell"
    for nonmatch in (_build(items=("B",)), _build(oath="Silentheart")):
        assert ls.read(u, b=nonmatch, compete=True).archetype == "Duel"
        assert ls.indicated(u, nonmatch) == []
    assert ls.read(u, b=b, force="duel", compete=True).archetype == "Duel"
    assert ls.indicated(u, b, force="duel") == []

    engine = PassEngine(cat, space, Rulebook(cat), None)
    engine.locset = ls
    engine._score = lambda *args: dict(z=np.zeros(2), indicative={}, support=np.zeros(2))
    assert engine.situations(b, 1)[0].family == "gank"
    assert engine.situations(_build(items=("B",)), 1)[0].family == "duel"
    engine._review_scored = lambda b, s, locked, keep_size: s.family
    assert engine.review(b, 1) == ["gank"]
    engine.ledger = ReviewLedger(tri.reviews, cat)
    assert engine.review(b, 1) == ["duel"]


def test_newest_statement_names_own_build_and_denial_clears_it():
    t = _Fitting()
    b = _build()
    t.reviews = [
        Review("old", b, [], "e", timestamp=1, notes=[{"kind": "archetype", "archetype": "Duel", "items": ["A"]}]),
        Review("new", b, [], "e", timestamp=2, notes=[{"kind": "is", "archetype": "Gank"}]),
    ]
    t._note_stated()
    assert t._stated_for(_build()) == "gank"
    t.reviews.append(Review("deny", b, [], "e", timestamp=3, notes=[{"kind": "not", "archetype": "Gank"}]))
    t._note_stated()
    assert t._stated_for(_build()) is None


def test_worth_overlay_matches_combined_rows_and_gates_context():
    cat = _catalog()
    base = BuildMatrix.from_builds([_build(), _build(items=("B",))], cat)
    rev = BuildMatrix.from_builds([_build(items=("A", "B"))], cat, tokens=base.tokens)
    coords = np.array([[0.], [1.], [.1]])
    cfg = WorthConfig(k=3)
    touched = sparse.csr_matrix([[0., 1.]])
    overlay = FieldWorth(base, RowStack(coords[:2], extra=coords[2:]), cfg, review_rows=rev, touched=touched)
    stacked = FieldWorth(base.append(rev), coords, cfg, is_review=np.array([False, False, True]),
                         touched=sparse.vstack([sparse.csr_matrix((2, 2)), touched]).tocsr())
    assert overlay.ref.base is base
    point = NS(u=np.array([.3]), logits=np.zeros(2))
    np.testing.assert_allclose(overlay.pick_rate(), stacked.pick_rate())
    np.testing.assert_allclose(overlay.rates(point).q, stacked.rates(point).q)
    overlay.conditions = {2: {1: ((), ("oath:arcwarder", "origin:voidwalker"))}}
    assert overlay.rates(point, context={"oath:arcwarder", "origin:voidwalker"}).q[1] > overlay.rates(point).q[1]


def test_worth_inherits_space_settings_but_preserves_saved_overrides():
    base = BuildMatrix.from_builds([_build(), _build(items=("B",))], _catalog())
    coords = np.array([[0.], [1.]])
    point = NS(u=np.array([0.]), logits=np.zeros(2))
    cfg = TriConfig()
    cfg.space.bandwidth, cfg.space.patch_factor = 1.2, 0.75

    def rates(config):
        restored = TriConfig.from_dict(config.to_dict())
        worth = FieldWorth(base, coords, restored.worth, space_cfg=restored.space)
        worth.set_change_times({0: 1.0})
        return worth.rates(point)

    inherited = rates(cfg)
    cfg.worth.bandwidth, cfg.worth.patch_factor = 1.2, 0.75
    explicit = rates(cfg)
    np.testing.assert_array_equal(inherited.weights, explicit.weights)
    np.testing.assert_array_equal(inherited.support, explicit.support)
    cfg.worth.bandwidth, cfg.worth.patch_factor = 0.6, 0.25
    legacy = rates(cfg)
    assert legacy.weights.sum() < inherited.weights.sum()
    assert legacy.support[0] < inherited.support[0]


def test_core_accepts_plain_scoring_kernel_and_metric_functions():
    cat = _catalog()
    base = BuildMatrix.from_builds([_build(), _build(items=("B",))], cat)
    coords = np.array([[0.], [1.]])
    point = NS(u=np.array([0.]), logits=np.zeros(2))
    cfg = WorthConfig(k=2)
    worth = FieldWorth(base, coords, cfg, kernel=lambda d2, h: np.ones_like(d2))
    np.testing.assert_array_equal(worth.rates(point).weights, base.w)

    metric = ConceptSpace(cat, SpaceConfig(metric_calibrate=False),
                          metric_weights=lambda bm, rows, y: np.array([1., 2.]))
    np.testing.assert_array_equal(metric.metric_weights(base, Y=coords), [1., 2.])

    parts = {"x": np.array([1., 2.])}
    np.testing.assert_array_equal(weighted_score(1., parts, [(2., lambda p: p["x"])]), [3., 5.])


def test_item_time_mask_keeps_boundary_and_optionally_exempts_reviews():
    t = np.array([-np.inf, 10., 20.])
    item_times = np.array([-np.inf, 10., 30.])
    expected = [[False, True, True], [False, False, True], [False, False, True]]
    np.testing.assert_array_equal(before_item_time(t, item_times), expected)
    expected[-1] = [False, False, False]
    np.testing.assert_array_equal(before_item_time(t, item_times, np.array([False, False, True])), expected)
