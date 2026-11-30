import json

import numpy as np
import pytest

from scripts.evaluate import distribution, main, mask_build, review_folds, split_builds
from tri.api import Build, Catalog, Item, Kind, Review, TriConfig, build_to_dict


def build(key, time, talents, lineage=None):
    return Build({}, {}, talents, ["m"], build_id=key, timestamp=time, meta={"lineage_id": lineage})


def test_temporal_split_excludes_undated_and_cross_cutoff_duplicates():
    earlier = build("earlier", 1, ["a"])
    duplicate = build("duplicate", 1, ["b"])
    old_line = build("old", 1, ["c"], "group")
    late = build("late", 2, ["b"])
    new_line = build("new", 3, ["d"], "group")
    unknown = build("unknown", None, ["e"])
    train, test = split_builds([earlier, duplicate, old_line, late, new_line, unknown], .5, 0, cutoff=2)
    assert train == [earlier]
    assert test == [late, new_line]


def test_random_split_groups_lineages_and_duplicates_transitively():
    builds = [build("earlier", 1, ["x"], "group"), build("old", 1, ["y"], "group"),
              build("new", 2, ["y"]), build("other", 2, ["z"])]
    train, test = split_builds(builds, .5, 0)
    assert {len(train), len(test)} == {1, 3}
    assert ([b.build_id for b in train] == ["other"]) != ([b.build_id for b in test] == ["other"])


def test_mask_and_paired_distribution():
    b = build("id", 1, ["a", "b"])
    partial, hidden = mask_build(b, .5, np.random.default_rng(1))
    assert "m" in hidden and len(hidden) == 2
    assert partial.item_set() | hidden == b.item_set()
    result = distribution([dict(truth={"a", "m"}, generated={"b", "m"}, target_size=(1, 1),
                                generated_size=(1, 1))], ["a", "b", "m"])
    assert result["pick_rate_mae"] == pytest.approx(2 / 3)
    assert result["item_pick_rates"]["a"] == {"corpus": 1, "generated": 0}
    assert result["cooccurrence_mae"] == 1
    assert result["observed_pairs"] == 2
    assert result["largest_cooccurrence_errors"][0] == {
        "items": ["a", "m"], "corpus": 1, "generated": 0,
    }
    assert result["exact_slot_count_share"] == 1


def test_review_folds_use_newest_and_drop_all_reviews_of_close_builds():
    a, b, c = [build(x, 1, [x]) for x in "abc"]
    reviews = [Review("a1", a, [], "e", timestamp=1), Review("a2", a, [], "e", timestamp=2),
               Review("b1", b, [], "e", timestamp=1), Review("c1", c, [], "e", timestamp=1)]
    results = {r.review_id: ids for r, ids in review_folds(reviews, lambda left, right:
               .95 if {left, right} == {"a2", "b1"} else .949)}
    assert results == {"a2": {"a1", "a2", "b1"}, "b1": {"a1", "a2", "b1"}, "c1": {"c1"}}


def test_cli_fits_both_corpus_splits(tmp_path):
    ids = [f"Talent {i}" for i in range(18)]
    catalog = Catalog({x: Item(x, Kind.TALENT) for x in ids} | {"m": Item("m", Kind.MANTRA)})
    catalog_path, builds_path, config_path, output = (tmp_path / f"{k}.json" for k in
                                                       ("catalog", "builds", "config", "output"))
    catalog_path.write_text(json.dumps(catalog.to_dict()))
    builds_path.write_text(json.dumps([build_to_dict(build(str(i), i, ids[i:i + 3])) for i in range(16)]))
    cfg = TriConfig()
    cfg.space.dim, cfg.space.batch, cfg.space.epochs, cfg.space.min_steps = 2, 16, 1, 1
    cfg.space.device, cfg.space.n_regions, cfg.space.region_select, cfg.space.val_frac = "numpy", 2, "fixed", 0
    config_path.write_text(json.dumps(cfg.to_dict()))
    main(["--builds", str(builds_path), "--catalog", str(catalog_path), "--config", str(config_path),
          "--cutoff", "8", "--output", str(output), "--test-limit", "3"])
    report = json.loads(output.read_text())
    assert report["temporal_split"]["train"] == report["temporal_split"]["test"] == 8
    for kind in ("random_split", "temporal_split"):
        overall = report[kind]["overall"]
        assert overall["builds"] == 3
        assert 0 <= overall["recall"] <= 1
        assert sum(r["hidden"] for r in report[kind]["by_region"].values()) == overall["hidden"]


def test_saved_config_ignores_retired_inference_flags():
    config = TriConfig().to_dict()
    old = {"swap_guard": False, "iffy_margin": 1.0, "max_iffy_frac": 0.0,
           "fill_capacity": False, "repair_rounds": 0}
    config["infer"].update(old)
    assert old.keys().isdisjoint(TriConfig.from_dict(config).to_dict()["infer"])
