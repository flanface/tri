<div align="center">
  <h1>tri</h1>
  <a href="https://discord.gg/xcvUFBDSUs" style="text-decoration:none;"><img src="https://img.shields.io/discord/1224467205299900627?label=Discord&logo=discord&logoColor=white&style=for-the-badge"></a>
  <a href="https://github.com/flanface/tri" style="text-decoration:none;"><img src="https://img.shields.io/badge/Language-Python-blue?style=for-the-badge"></a> <br>
  <a href="https://github.com/flanface/tri"> <img src="assets/atlas_export1.png" width="75%"> </a>
</div>

tri is a backend learning engine for Deepwoken talent and mantra selection. It analyses a build, completes a partial build and learns from expert reviews.

This is part of a larger project to mathematically understand the practice of Deepwoken building. This is a varied discipline, but the largest centralized generally accepted notion of "building" breaks the art into the **selection of mantras and talents**, **optimization of character stats**, and the **development of a concept**. Stat allocation is a solved problem, but talent/mantra selection has historically been understood as unsolvable.

There is some valid dogma behind this. Automatic talent selection is a problem that is identical to automatically upkeeping a build library, which no builder has managed to do over an extended period of time. A library needs maintainence because every patch, new talent and shift in the meta has to be carried into every build by hand, which is a chore.

tri (the human one) hypothesizes, from experience, that talent selection is actually a highly structured procedure that rigorously follows a set of rules that builders will have internalized after some time building. the problem is that there are 700+ talents to take, and each talent naturally has many builds leading into it. it is difficult for builders to conjure this ruleset intuitively much less to articulate it.

while a builder might memorize a rule like "overworld ganking builds always take replenishing knockout", the quantification of the archetype of the build, in this case being overworld ganking, is very difficult to automatically determine. common approaches to this solution discretizes the archetype, which we feel is enforcing too much structure onto conceptual building. the main point of interest tri raises is the concept space, a continuous map of builds in which an expert review reaches only the builds near the one it was made on, and never crosses into another archetype family.

another issue is that while the selection of foundational and conceptuall central talents is formulaic, the worth of luxury talents is volatile and highly build dependent, which is why tri uses a second space, the worth space, which encodes the "worth" of cards in reference to the build that it is on as additional context in filling out talent slots.

## How it works

Hard game constraints (requirements, prerequisites, exclusions, the talent cap and mantra slots) and hand-authored rules filter or force items. Every other item gets one score that combines the fitted field, the pick rate of nearby builds and the reviews in reach. Slots are then filled by score. A review acts as soon as it is stored, with no refit, and reproduces on its own build; when two reviews of near-identical builds disagree, the newer one wins.

An endorsement records why an existing pick stays without editing the build. Use `! 3 // reason` to endorse pick 3, `+ Item SY > oath, origin` to record synergy with the build's context, and `# Gank: Item, origin` to record an archetype indicator. Explicit tokens such as `origin:Voidwalker` also work.

## Interpretability

For the concept space projection:

- **What the dots are.** Every dot is one build. tri fits a model that predicts, for every talent and mantra, how likely a build like this one is to take it. The map is built so that the distance between two dots is how differently the model values items for them. Two builds at the same spot would be pushed to the same picks.

- **What the axes are.** The full concept space has many dimensions. The three axes shown are the directions with the most variance, a PCA projection. Think of a football, the length carries the most variance, so it is PCA1; the height and width carry less, so they are PCA2 and PCA3.

- **What the axes mean for Deepwoken.** On the run these notes were written against, PCA1 carried 43% of the variance (high end: picks like Exoskeleton; low end: picks like Spark Swap), PCA2 12% (Exhaustion Strike against Conquer Your Fears) and PCA3 6% (Crystal Path against Spark Revenge). The numbers and the items at each end change from run to run; tri reports them for the run it loads.

- **Archetypes.** PCA1 and PCA2 mostly decide a build's archetype. PCA3 mostly describes intraconceptual variation.

- **Pom conventions plane.** If you plot out the concept map, you may notice that all "conventional" pvp builds lie on a plane. This plane is the PCA1-2 plane, which is projected in the archetype atlas plot. This plane represents "standard" talent picking ruleset for pvp builds, where vertical deviance (PCA3) is the variation from conventional builds.

- **Mixed region 0** A region with no distinctive picks is named "mixed" and gets no archetype label. A mixed region far down PCA1 and far out on PCA3 (low on the standard picks, high on the nonstandard ones) usually holds builds that either have no coherent concept or were never really picked through.

## Interactive graphs

The [project site](https://flanface.github.io/tri/) hosts the concept space, archetype atlas, worth space and relative worth space. Drag to rotate, zoom, or search for a build or item. To update the graphs, run `python -m bot.site build --run runs/<run-id>` from the repository root and push the updated `site/` directory. GitHub Pages must use **GitHub Actions** as its publishing source. The build uses the saved run and review tables, not `builds.json`. Use `--no-tables` for a run-only site.

## Learning notebooks

The [notebooks](notebooks) explain the review-based predictor using small, runnable examples. No corpus or database is needed. Install with `pip install -e ".[notebooks]"` and run `jupyter lab notebooks`.

- [Mathematics and implementation](notebooks/01_review_math.ipynb)
- [Python API usage](notebooks/02_python_usage.ipynb)

### Offline evaluation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m scripts.evaluate \
  --builds /data/normalized-builds.json --catalog /data/catalog.json \
  --patches /data/patches.json --cutoff PATCH_UNIX_SECONDS \
  --run /data/run --snapshot /data/review-snapshot.json \
  --output /tmp/tri-evaluation.json
```

Use the corpus arguments, the review arguments, or both. The script does not fetch data. The
corpus input is an array of `build_to_dict` records with catalog item IDs, Unix timestamps, and
optional `meta.lineage_id` values. A supplied cutoff trains only on rows strictly before it, tests
on or after it, and drops pre-cutoff rows that share a lineage or duplicate signature with test
rows. Missing dates are excluded from the temporal split. Both corpus splits fit fresh models with
no review memory. `--config` takes a full `TriConfig.to_dict()` JSON; keep the config, seed, and
inputs fixed when comparing results. For a strict historical replay, supply a catalog and patch log
appropriate to the cutoff. The script excludes patches dated at or after that cutoff from fitting.

Recall is pooled over masked picks. Talent and mantra counts are capped at the original build's
counts, without overriding game constraints. Region buckets are assigned using the unmasked target,
not passed to completion. Rates are listed for every item observed on either side. The report
includes the largest pairwise co-occurrence differences and the mean absolute difference over all
observed pairs. Exact slot-count share and size histograms expose underfilling.

Review F1 pools add/remove edits on the newest review of each build, holding out that build's
reviews and reviews of builds at similarity ≥ 0.95. Use a local copy of a fitted run not trained on the test
reviews; the standard loader may populate derived caches in its directory. The optional local
database export loads fixed locators, rules, values and answers for
all folds; it therefore evaluates holding out reviews, not all external evidence. Full-log
agreement and the number of exactly reproduced active reviews are reported separately. Store
reports and any private inputs outside the repository.

## Acknowledgements

- Talent and mantra requirements from [pocamind/data](https://github.com/pocamind/data).
- The reviewer team.
- TriTheGuy (namesake + system design)
