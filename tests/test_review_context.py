from types import SimpleNamespace as NS

import numpy as np
import pytest

from bot.questions import parse_answers
from bot.replies import parse_line
from tri.api import (Action, Build, Catalog, Item, Kind, Operation, Reason, Review,
                     ReviewError, review_from_dict, review_to_dict, validate_review)
from tri.infer.caution import CautionConfig, assess
from tri.infer.defs import Alternative, Change
from tri.reviews.authority import ReviewLedger


def test_endorsement_round_trip_keeps_existing_pick_without_relaxing_cap():
    b = Build({}, {}, ["A"], [])
    catalog = Catalog({i: Item(i, Kind.TALENT) for i in "AB"}, talent_cap_base=1)
    line = parse_line(1, "! 1 // enables the combo")
    assert (line.kind, line.spec) == ("endorse", "1")
    structured = parse_line(2, "! 1 SY > 2")
    assert (structured.reason, structured.related) == (Reason.SYNERGY_WITH.value, ["2"])
    keep = Operation(Action.ENDORSE, "A", note=line.note)
    r = review_from_dict(review_to_dict(Review("one", b, [keep], "reviewer")))
    validate_review(r, catalog)
    assert r.operations[0].note == "enables the combo"
    assert r.apply(catalog).items() == ["A"]
    assert not r.added() and not r.removed()
    with pytest.raises(ReviewError, match="over the talent cap"):
        validate_review(Review("two", b, [keep, Operation(Action.ADD, "B", reason=Reason.NECESSARY_FOR_ARCHETYPE)],
                               "reviewer"), catalog)
    with pytest.raises(ReviewError, match="needs a reason"):
        validate_review(Review("three", b, [Operation(Action.ENDORSE, "A")], "reviewer"), catalog)
    with pytest.raises(ReviewError, match="absent"):
        validate_review(Review("four", b, [Operation(Action.ENDORSE, "B", note="fits")], "reviewer"), catalog)


def test_newer_endorsement_wins_nearby_but_not_across_chasm():
    def build(k):
        return Build({}, {}, ["A"], [], build_id=k)

    r1 = Review("old", build("0"), [Operation(Action.REMOVE, "A", reason=Reason.LESS_NECESSARY_SPACE)],
                "first", timestamp=1)
    r2 = Review("new", build("1"), [Operation(Action.ENDORSE, "A", note="essential")], "second", timestamp=2)
    embed = lambda b: np.array([int(b.build_id)])
    near = ReviewLedger([r1, r2], embed=embed, kernel=lambda a, b: 1.0 if a[0] == b[0] else 0.96)
    assert near.claims_for(build("0"))["A"][:3] == ("keep", 1.0, "new")
    far = ReviewLedger([r1, r2], embed=embed, kernel=lambda a, b: float(a[0] == b[0]))
    assert far.claims_for(build("0"))["A"][:3] == ("remove", 1.0, "old")
    assert far.claims_for(build("2")) == {}


def _case():
    sit = NS(mode=0, q=np.array([0.49, 0.51]), support=np.array([1.0, 1.0]))
    eng = NS(situations=lambda *args, **kw: [sit], _kind=lambda i: "t",
             _pass_here=lambda *args: "luxury")
    tri = NS(cfg=NS(caution=CautionConfig()), catalog=NS(index={"A": 0, "B": 1}),
             _answered=lambda *args: (eng, None, ()), force=lambda name: None, locset=None)
    al = Alternative(["A"], [], 1.0, 0.0, [Change(item="A", action="add")], [], 0, "one",
                     passes={"A": "luxury"})
    return tri, Build({}, {}, [], []), al


@pytest.mark.parametrize("mode", ["review", "complete"])
def test_questions_require_a_decision_the_answer_can_change(mode):
    tri, b, al = _case()
    c = assess(tri, b, [al], mode=mode)
    assert c.held and not c.questions
    al.sidegrades = [{"remove": ["A"], "add": ["B"]}]
    qs = [q.to_dict() for q in assess(tri, b, [al], mode=mode).questions]
    assert len(qs) == 1 and qs[0]["alternative"] == "B"
    answers = parse_answers("1. no", qs).want
    assert answers == {"A": False, "B": True}
    assert not assess(tri, b, [al], answers={"want": answers}, mode=mode).questions
    assert not assess(tri, b, [al], mode=mode, ask=False).questions


def test_ambiguous_concept_only_asks_when_completion_differs():
    tri, b, al = _case()
    tri._embed = lambda b: None
    tri.locset = NS(keys=["one", "two"], cfg=NS(min_confidence=.6),
                    read=lambda *args: NS(located=False, posterior={"one": .5, "two": .5}))
    assert not assess(tri, b, [al], mode="complete", compare=lambda _: al).questions
    forced = {"one": al, "two": NS(items=lambda: ["B"])}
    qs = assess(tri, b, [al], mode="complete", compare=forced.__getitem__).questions
    assert [q.kind for q in qs] == ["archetype"]
