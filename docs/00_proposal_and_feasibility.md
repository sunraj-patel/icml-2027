# Beyond Random Splits: Proposal and Feasibility Report (Phases 1-3)

Status date: 2026-12-07. Author of record: Sunraj Patel. This document is a working record, not a manuscript.
Verification tags used throughout: **[FT]** full text read by me this session; **[ABS]** abstract page only;
**[SNIP]** search-result snippet only (not opened); **[NV]** not verified, from memory, must be checked before citing.
No inferred fact is presented as verified.

## 0. Blocking questions for the author (answers change the plan)

1. **Dual-submission status of the two prior manuscripts.** `battery/` contains a finished journal package
   (cover letter addressed to *Journal of Energy Storage*; `submission/` zip, figures, highlights). `ml_paper/`
   contains a draft headed "Digital Discovery (manuscript prepared for submission)". I cannot tell from the files whether
   either was submitted, is under review, or is published. If either is in review/published, ICML's dual-submission and
   prior-work policy means those results can be reused only as clearly cited background or as re-derived data, not as
   headline contributions. **Needed: status of each.**
2. **Author scope.** ICML full-paper deadline is **2027-01-22 AoE** (abstract 2027-01-14) per the ICML 2027 call [SNIP, icml.cc
   search result; confirm on the official page]. That is 6.5 weeks from today. Is this a solo effort? The full mandate does not fit in
   6.5 weeks solo (Section 8).
3. **Pre-emption of the perovskite draft.** `ml_paper/paper/ml.tex` is dated 20-23 Oct 2026; Han & Zhou (same database,
   publication- and institution-grouped splits, temporal split, 13 models) were posted 8 Oct 2026 [FT]. The perovskite manuscript's novelty
   claim likely needs rewriting regardless of ICML. The battery cover letter cites a public Zenodo DOI and GitHub repo: has the battery
   paper actually been submitted, and are the repos already public?
4. **Compute.** Sanganak / gpu01-02 access is assumed for the grid in Section 6; confirm.

## 1. Closest prior work and what it already covers

| Work | Verification | What it does | Overlap with this mandate |
|---|---|---|---|
| Han & Zhou, arXiv 2610.12766 (Oct 2026), perovskite PV | **[FT]** (PDF, saved locally) | Hierarchy of splits: random / duplicate-free (L1) / publication (L2) / institution (L3) / temporal. Institutions for 94.7% of 4,683 publications (796 institutions) via OpenAlex corresponding-author affiliation. 13 models, MAE per split, rank correlation between random and grouped partitions over 10 partitions, lookup-table and kNN "recall" controls, a matched-training-size ablation isolating the effect of same-publication / same-institution relatives (MAE drop 0.215 +/- 0.008 pts publication, 0.106 +/- 0.008 pts institution), overlap shares reported per split. Releases data, institution map, splits, models. Recommends level 3 or temporal for generalisation claims; recommends lookup-table baselines. | **Very high** for Part I (perovskite only) and for the institution/temporal protocol. They already show rank collapse across splits, which is the headline of Part I. |
| Jablonka, arXiv 2602.17730, "Clever Materials" | **[FT]** HTML | Tests whether bibliographic metadata predicted from descriptors can stand in for descriptors, five tasks incl. battery capacity (33,701 rows) and perovskite PCE. **Runs only random 10-fold CV; runs no group or time split.** Recommends group/time splits as audits. | Medium. Motivates the problem; no split comparison, no detector. Battery-capacity effect reported qualitatively as negligible. |
| Witman & Schindler, MatFold, Digital Discovery 2025 | **[SNIP]** (publisher page returned 403) | Toolkit for standardized, increasingly strict chemical/structural hold-out splits (K-fold, nested), saved split JSON. | High for the "software that builds splits" idea. Chemistry/structure groups, not provenance (lab, DOI, time). Must be read before claiming difference. |
| Kapoor & Narayanan, Patterns 2023 | **[SNIP]** | Leakage taxonomy (8 types), model info sheets, survey of papers across fields. | High for the taxonomy (Part II). A materials/provenance-specific taxonomy must be positioned against it. |
| Kaufman et al., TKDD 2012 | **[SNIP]** | Formal definition of leakage, detection when data collection is not controlled, causal-graph view. | Formal precedent. |
| Yang et al. (CMU), static detection of leakage in notebooks | **[SNIP]** | Code-level data-flow analysis. | Different object (code, not data). Not a baseline for a data-level audit. |
| Deepchecks train-test validation suite | **[SNIP]** (docs) | Data-level checks: sample overlap, date leakage (needs datetime column), feature-label correlation change. | **The right baseline for Part II.** Cleanlab near-duplicate tooling: not verified. |
| Roberts et al., Ecography 2017 | **[SNIP]** | Block CV for structured data; blocking can induce extrapolation. | Ecology's version of Part III. |
| Wadoux et al., Ecol. Modelling 2021 | **[SNIP]** | Argues spatial CV has no theoretical underpinning for map accuracy and can be more biased than standard CV when probability sampling is available. | **Direct counter-argument** to "grouped is always more honest". Must be engaged. |
| Bates, Hastie, Tibshirani, JASA 2023 | **[SNIP]** | CV estimates average error over training sets, not the fitted model's error; naive CI undercover. | Needed for the uncertainty and CI design. |
| Rabinowicz & Rosset, JASA 2022 | **[SNIP]** | When standard CV is valid under correlated data; bias-corrected CVc. | Estimand theory for correlated observations. |
| Meredig et al. 2018 (LOCO-CV); Li et al. MD-HIT (npj Comput Mater 2024); Sheridan 2013 (time-split); Lo-Hi (Steshin); DataSAIL (Joeres et al., Nat Commun 2025); Gulrajani & Lopez-Paz 2021 (DomainBed) | **[SNIP]** | Cluster/time/similarity-based splitting and model selection under domain shift. | Establish that "random overestimates" is well known. DataSAIL is the closest ML-methodology splitter. |
| TabReD (ICLR 2025) | **[SNIP]** | Temporal evaluation changes method rankings in tabular benchmarks. | Ranking-reversal under temporal splits already shown on non-scientific tabular data. |
| Zhuang & Barnard JCIM 2024; Huang & Cole Sci Data 2020; Jacobsson et al. Nat Energy 2022 | prior work in repo / **[NV]** for details | Battery-data ML and source datasets. | Dataset provenance. |

**Not yet done (flagged, not skipped):** WILDS, Wild-Time, scaffold-split papers, Cleanlab, group-shift and "accuracy on the line"
literature, MPEA/AM-fatigue dataset papers beyond search snippets, a systematic count of how many papers use which split.
The mandated Part I literature database does not exist yet (Section 7, task L1).

## 2. Novelty assessment

**Part I (benchmark of split strategies across models), as mandated: not novel enough alone.**
Han & Zhou [FT] already deliver the random -> duplicate -> publication -> institution -> temporal hierarchy with 13 models and
rank-correlation analysis on perovskites. Repeating this on batteries plus a third domain would be a replication/extension; ICML
reviewers will likely read it as application-specific benchmarking, which the mandate itself says is not the goal.
It remains valuable as the *empirical substrate* for Parts II-III and as multi-domain evidence that their perovskite findings generalise
(or do not: a negative result is publishable support).

**Part II (leakage detector): partially novel, risky.** Code-level detectors exist (Yang et al.), generic data-level checks exist
(Deepchecks). Gaps I can state but must still verify: no tool I have found targets *provenance* leakage (source/publication/lab
overlap, same-paper series, cross-paper value recurrence) or reports its severity relative to deployment questions. Risk: a software
package alone is not an ICML contribution. It must be justified by a measurement-theoretic claim.

**Part III (split-selection framework): the least occupied space, but only if it is more than a flowchart.**
Han & Zhou recommend level 3/temporal essentially universally. The mandate explicitly does not want universal grouped splits, and
the statistics literature (Wadoux 2021; Roberts 2017; Bates 2023) says the right split depends on the deployment sampling design.
A framework that ties split choice to an explicit *estimand* and to statistical power (number and size of groups, imbalance, CI width)
would be new relative to what I found. Not yet verified against: DomainBed-style model-selection analyses.

### Proposed core contribution (hypothesis, not a result)

*Correction after review.* An earlier draft of this section said the decomposition idea was not covered by anything read in full. That was
wrong: Han & Zhou [FT] already run a counterfactual that fixes the test devices and the training-set size and varies only whether
same-publication or same-institution relatives are present in training, which separates relative-leakage from sample-size effects. We
build on that design (it is the identification strategy we adopt), we do not claim to invent it.

**What is not covered by what I read in full: the estimand argument.** Every split is an estimator of a specific deployment risk
(new observations from known sources / new publications / new labs / future experiments / new systems). Han & Zhou attribute the
same-institution advantage entirely to leakage and recommend the strictest split (level 3 or temporal) for generalisation claims. That
attribution holds only if the deployment target is new laboratories. If the question is new devices from laboratories already represented,
shared-institution information is legitimate, and calling it leakage conflates leakage with a different deployment question. Claim to
test: (1) the same numerical gap is "leakage" or "legitimate information" depending on the deployment estimand; (2) the bias and variance of
a split as an estimator of its target depend on the number and size of groups (H5; cf. Wadoux 2021, Roberts 2017); (3) a single
"strictest split" recommendation therefore misleads for some deployment questions; (4) reporting protocol pairs with a measured recurrence
profile is more informative than any single split.

**Instrument: fixed-test-set counterfactual decomposition.** Hold the test records fixed; vary the training set along ladders of relation
to each test record (exact duplicate removed, same-source relatives removed, same-institution relatives removed, cross-source value-recurrence
removed, later-in-time removed), with training size matched. Decompose **MAE or MSE only** (R2 is not additive across strata) into
contributions per relation channel. Fixing the test set avoids the identification problem of stratifying by split-dependent membership,
where the within-stratum change mixes "different test subpopulation" with "less related training data". Cluster bootstrap over sources for CIs.

**Preliminary check on existing battery output (computed today from `battery/results/leakage_channels.csv`, 5 repeated splits, mean over
splits; value-recurrence stratum only; Oaxaca-style composition term = change in stratum weight x mean MAE contrast).** The composition
term is a small share of the random->DOI MAE gap: capacity 8%, voltage 3%, conductivity 4%, Coulombic efficiency 6%, energy 0%.
So **for the value-recurrence stratum, the composition term would fail the original kill criterion (a) on battery data.** The recurrence share
barely changes under DOI grouping (capacity 0.307 -> 0.291) because cross-paper value repetition survives it. This matches the earlier
battery finding that a DOI split costs little. It does not show absence of same-source leakage: a DOI split removes the same-source stratum
by construction, so a large composition term there would be true by design and is not a test. The same-source channel must be measured with the fixed-test-set
counterfactual instead. Interpretation I commit to: the headline cannot be "grouped splits expose large leakage"; for battery the
data say DOI grouping changes little while a separate recurrence channel survives it.

**Kill criteria (revised, pre-committed).** The decomposition is dropped as the headline if, on at least two of three domains: (a) no
channel in the fixed-test-set ladder accounts for more than 20% of the random->grouped MAE gap beyond what matched-size shrinkage explains;
(b) channel definitions are not stable under reasonable alternatives (value tolerance, name normalisation); or (c) lookup-table plus kNN
recall controls plus the Han & Zhou-style ablation reproduce every conclusion. If (a)-(c) fire, the paper is rescoped to the estimand and
power analysis (H5) plus the detector, or to a workshop/benchmark-track submission, and says so.

## 3. Research questions and pre-registered hypotheses (draft, freeze before Phase 5)

- **H1 (channel attribution).** In the fixed-test-set, size-matched counterfactual, at least one relation channel (same-source,
  same-institution, cross-source recurrence, later-in-time) accounts for a non-trivial share (>20%) of the random->grouped MAE gap in >= 2
  domains. Decomposition on MAE/MSE, not R2. Falsified by kill criterion (a); the battery value-recurrence composition term (0-8%)
  already counts against the recurrence channel on that dataset.
- **H1b (estimand dependence).** The same measured gap is classified as leakage or legitimate information depending on the deployment
  question, and for at least one deployment question the strictest split has larger estimator variance than a milder split (links to H5).
- **H2 (ranking).** Rank correlation (Kendall tau) of model rankings between random and group/temporal splits is below the
  within-split seed-to-seed tau (the noise floor), in >= 2 domains. Note: Han & Zhou report a similar finding in perovskites; novelty is the
  noise-floor calibration and cross-domain test, not the first observation. Null result will be reported.
- **H3 (not all gaps are leakage).** Under a *synthetic no-leakage* control (data simulated with group structure and covariate shift
  but no recurrence), grouped splits still lower performance; the framework attributes this to the within-stratum term, not to leakage.
- **H4 (detector).** Provenance-aware audit achieves higher recall than Deepchecks-style generic checks on natural-like contamination
  at matched false-positive rate. Falsified if not.
- **H5 (selection).** The grouped split's CI width grows as number of groups falls; below a threshold of effective groups the grouped estimate is
  less informative than a random split on the deployment question "new observations from known sources". This operationalises the Wadoux
  caveat. Threshold to be estimated, not assumed.
- **H6 (reporting).** Reporting >= 2 protocols changes the qualitative conclusion in a nontrivial share of benchmark comparisons.

Never optimise conclusions toward a large degradation. All splits, strata definitions and thresholds are frozen before looking at test
metrics; sensitivity analyses are reported with all alternatives.

## 4. Dataset feasibility audit

| Domain | Dataset | Verified facts | Metadata present | Status |
|---|---|---|---|---|
| Batteries (materials) | Huang & Cole 2020 *Sci Data* 7, 260, figshare 10.6084/m9.figshare.11888115 | `battery.csv` 292,313 rows, 42,873 DOIs (from `battery/DESIGN.md`, my own prior audit) | DOI, date, title, journal; no lab IDs | Data on disk; splits code exists |
| Photovoltaics (materials/devices) | Jacobsson et al., Perovskite Database (PDP export in `ml_paper/data/dataset_json_enriched.csv`, 43,398 device records per README) | counts per repo README | DOI; no lab IDs; institutions would need OpenAlex reconstruction | Data on disk. **Han & Zhou already released an institution map; check license/availability before rebuilding** |
| Third domain (mechanical/aerospace) | Candidates found in search snippets: MPEA mechanical-properties dataset (Sci Data 2020, 630 alloys); AM-alloy fatigue database (Sci Data 2023); HEA fatigue dataset (Sci Data 2022, only 66 records). NIMS steel data, NASA C-MAPSS, airfoil/CFD sets are from memory **[NV]**. | none of the record counts or per-record reference fields is verified | unknown | **Unresolved.** Test = does the dataset carry a per-record reference/source and >= ~30 sources with >= ~1,000 records? If no candidate passes, report the third domain as a *negative feasibility finding* and substitute a non-materials scientific tabular domain with source metadata (e.g. chemistry/biology with assay or document source), labelled as such. Do not force mechanical/aerospace. |

Lab/institution grouping is **reconstructed**, not recorded, in both on-disk datasets. Under the mandate's own taxonomy that is evidence
category (b)/(c): every lab-level result must say "institution of the corresponding author via OpenAlex" with a measured resolution rate,
and be run with and without records of unresolved affiliation.

## 5. Literature database plan (Phase 1 deliverable, not yet built)

Schema: paper, authors, year, venue, DOI (resolved against Crossref/OpenAlex; unresolved = flagged), dataset and n, task, model(s),
reported split, grouping/temporal metadata availability, metrics, reproducibility (code/data released), and **evidence class**:
(a) explicitly documented, (b) reconstructed from released code, (c) inferred from text, (d) not establishable, plus a quoted-location
pointer (section/line) for each (a)-(b) entry. Two annotators or one annotator plus a scripted check on a 20% sample for agreement.
Sampling frame: OpenAlex query with fixed keyword strings per domain, fixed date window, inclusion/exclusion rules logged. Target n is
~150 papers; report the sampling frame so the protocol distribution is not misread as population-representative. No entry enters the database
without a resolved DOI and a located passage.

## 6. Experimental design (Phases 4-6), scoped

- **Splits (per dataset):** random record-level; duplicate-free random; group-by-source (DOI); group-by-institution (reconstructed);
  temporal (publication date, two cut-offs); entity/material-grouped; temporal + source combined where each side has enough groups.
- **Models:** ridge/elastic net, Random Forest, XGBoost, LightGBM, CatBoost, one MLP (tabular, with embeddings). Same preprocessing, fitted on
  training folds only; same tuning budget (N trials) inside nested/inner grouped validation that respects the outer split (inner folds are
  grouped at the same level as the outer split so tuning cannot see test groups).
- **Replication:** >= 20 seeds for random-based splits; for grouped splits, repeated grouped partitions plus leave-group-out where feasible.
  Cluster (group) bootstrap CIs; paired comparisons via paired differences across partitions with the Bates-et-al. caveat that CV-based
  intervals undercover (use nested CV or report as descriptive).
- **Metrics:** R2, MAE, RMSE absolute and relative change; Kendall tau of model ranks vs seed-noise floor; overlap shares (source, lab, entity,
  duplicates); covariate/target shift (adversarial-classifier AUC, MMD or energy distance on features) kept as separate columns from leakage measures.
- **Separating phenomena:** (1) leakage = recurrence strata; (2) shift = covariate/target divergence between train and test, measured
  independently; (3) domain generalisation = within-stratum loss on *novel* stratum; (4) sampling variability = seed/partition SD and
  group-bootstrap CI. Synthetic controls (H3) prove the separation is not an artefact.
- **Compute tracking:** wall-clock and CPU-hours per run logged to the results file.

### Detector evaluation (avoiding the circularity trap)
Injecting exact duplicates and detecting exact duplicates gives trivial recall. Contamination injection must mimic natural forms:
(i) exact duplicate; (ii) unit-converted / rounded duplicate; (iii) perturbed near-duplicate (noise in features, name variants);
(iv) same-source series spread across splits; (v) value recurrence from different sources; (vi) temporal reversal; (vii) preprocessing
fitted on all data (a pipeline-level leak, detected through held-out score inflation rather than data matching, flagged as out of scope unless
code is audited); (viii) target-derived feature (e.g. energy = capacity x voltage, already seen in the battery data as "Calculated" rows).
Report precision/recall/F1 per contamination type and level (0-50%), plus false-positive rate on **naturally occurring** unlabeled data
and on clean synthetic data. State explicitly: precision on injected leakage does not estimate false positives on natural leakage. Baselines:
exact-hash match, Deepchecks-style checks, kNN-distance threshold, "high performance implies leakage" heuristic (expected to fail; included
to show why). Robustness: drop 0-80% of metadata fields and report degradation. Overhead vs n from 1e3 to 1e6 rows.

## 7. Task list and records

Completed: repo connected to `github.com/sunraj-patel/icml-2027` (README only); prior-work survey of the two local projects; first-pass
novelty search (Section 1); full-text read of Han & Zhou and Jablonka.

Open (ordered): L1 build literature DB + sampling frame; D1 determine third-domain candidate and run feasibility test (Section 4);
D2 check Han & Zhou data/institution-map release terms; E1 re-implement strata definitions and reproduce the battery recurrence finding in a new pipeline; E2 synthetic no-leakage control (H3); E3 freeze preregistration; M1 grid; S1 detector + contamination suite; S2 selection framework and
power analysis; R1 adversarial review; W1 manuscript.

Failed / blocked so far: MatFold full text (publisher 403, so only snippet-level); arXiv HTML for 2610.12766 (404; PDF used instead).
Not run: any experiment. No numbers in this document are new results.

## 8. Timeline against the 2027-01-22 deadline (6.5 weeks)

| Weeks | Work | Gate |
|---|---|---|
| 1 (Dec 7-13) | answer blocking questions; D1, D2; strata + preregistration draft; L1 DB first 50 papers | third domain go/no-go |
| 2-3 | E1/E2 on battery and perovskite; grid M1 on both | H1 early read; kill-criterion check |
| 4 | detector S1 (contamination suite); third-domain runs if viable | detector vs baselines |
| 5 | selection framework S2, decision tree, reporting checklist; statistics | all figures scripted |
| 6 (to Jan 14 abstract / Jan 22 paper) | adversarial review, manuscript (8 pages + appendix), reproducibility checklist | submit |

Dropped for ICML scope unless time remains: neural-network model families beyond one MLP; full ~150-paper database (a ~60-paper verified
core goes in the paper, the rest in the repo); a polished package beyond tests + docs + two worked examples.

## 9. Preliminary verdict: **MODIFY**

- Not GO as mandated: Part I overlaps Han & Zhou [FT]; Part II as a software package alone is not an ICML contribution; Part III as a flowchart is thin.
- Not ABANDON: nothing I read in full does the estimand-first analysis (what each split estimates, bias/variance versus number of groups,
  when the same gap is leakage versus legitimate information), the provenance-aware detector with natural-like contamination, or the
  power-aware selection rule. Han & Zhou do supply the fixed-test-set counterfactual design we extend; the novelty gap is the estimand and
  uncertainty analysis, not the ablation.
- Recommended reframing: *what does each evaluation split estimate, and when is its gap leakage?* A methodology paper with the benchmark as
  evidence, the counterfactual decomposition as instrument, the detector and decision tree as consequences.
- Honest risk: an existing result in this repo family (DOI grouping changes battery performance by only 0.02-0.08 R2; composition term 0-8%)
  argues *against* a dramatic-degradation story. The paper must be able to stand on that.
- Final verdict is conditional on the answers in Section 0.

## 10. Scope update (author's answers, 2026-12-07)

Author states: (1) the battery and perovskite manuscripts are **submitted**; (2) the paper's core contributions are **multiple engineering datasets, a benchmark over them, and a method for detecting leakage**. Solo/compute still unanswered.

### Consequences
- **Submitted manuscripts.** ICML restricts substantial overlap with work under review elsewhere (I have not re-read the exact policy text; check it on icml.cc before the abstract deadline). Working rule: no battery or perovskite analysis, figure or table from those manuscripts appears in the ICML paper. The two datasets may appear only as additional benchmark datasets with *new* analyses, cited to the submitted works as concurrent, and only after the author confirms with co-readers that this is acceptable. Default plan: leave them out of headline results.
- **Venue fit risk.** A datasets-plus-benchmark paper is a weaker fit for ICML's main track than a methodology paper; reviewers will ask what is learned beyond "splits matter". The estimand analysis (what each split estimates, when a gap is leakage) and the detector's controlled-contamination evaluation are what carry the methodological claim. If the datasets/benchmark become the primary contribution, a NeurIPS Datasets & Benchmarks-type venue is the natural alternative; I have not verified its current deadlines. Decision point: end of week 2.
- **Dataset licensing limits the benchmark.** NIMS fatigue data prohibit mass download and redistribution without permission [SNIP], so it cannot be shipped in a benchmark repository; it could only be supported by a download script, if terms allow.

### Candidate engineering datasets (all from search snippets, **[SNIP]**; none downloaded or audited yet)
Pass criteria for inclusion: >= ~1,000 records, >= ~30 distinct sources or units, a recorded source/unit/time field (not reconstructed), open licence permitting redistribution of splits at least.

| Candidate | Domain | Group/time structure claimed | Concern |
|---|---|---|---|
| Copper-based alloys database (Sci Data 2023, DOI per record) | metallurgy | source DOI per record; years 1993-2021 give a time axis | size and fields unverified |
| Low-temperature alloys (Sci Data 2025: yield/tensile strength, elongation, Charpy) | mechanical | literature-curated; per-record reference not confirmed | per-record source unconfirmed |
| MPEA mechanical properties (Sci Data 2020, 630 alloys) | mechanical | reference per record | small; 630 rows limits group-level power |
| SCM-blended concrete (Mendeley 2025, 1,456 mixes, 136 publications, 27 countries) | civil/structural | publication and country groups | per-record reference column unconfirmed |
| AM-alloy fatigue database (Sci Data 2023) | mechanical | literature-compiled | size unverified |
| NIMS steel fatigue (437-sample subsets in the literature) | mechanical | heat-treatment batch structure not confirmed in sources I found | licence forbids redistribution; subsets differ across papers |
| NASA C-MAPSS (FD001-FD004) | aerospace prognostics | engine-unit trajectories (e.g. 100/100 engines FD003, 260/259 FD002); natural *entity* leakage across cycles | simulated, not experimental; NASA catalog says "unavailable for download" while PCoE repository reportedly hosts it, so re-verify access. N-CMAPSS is a successor, unverified |
| AirfRANS (NeurIPS 2022 D&B) | aerospace/CFD | geometry and Reynolds/angle-of-attack generalisation tasks already defined by the authors | simulation data; "source" = geometry, not a publication |
| Starrydata (thermoelectric, Figshare snapshots, 202,178 curves in the 2025-07-01 release) | functional materials | sample-id and publication structure; per-snapshot versions give a time axis | digitised curves, many near-duplicate points per sample: strong natural leakage test case |

Possible reading: only datasets with a *natural, documented* source/unit/time key can test provenance leakage. Simulated sets (C-MAPSS, AirfRANS) test entity/geometry leakage and make a useful second mechanism class; literature-curated sets (copper alloys, concrete, Starrydata, low-temperature alloys) test publication leakage. Target: >= 3 domains with >= 2 leakage mechanisms, with every dataset's provenance fields documented as recorded versus reconstructed.

### Revised paper structure (if scope holds)
1. Taxonomy of provenance-structured leakage and an estimand-first account of what each split measures (methodology).
2. Benchmark: N >= 4 engineering datasets (chosen by Section 10 criteria) x split ladder x 6 model families, with the counterfactual fixed-test-set decomposition where the metadata allows.
3. Detector: provenance-aware audit evaluated by controlled contamination with natural-like injections and against Deepchecks-style baselines.
4. Selection framework and checklist, grounded in group-count/power analysis.

### Immediate next steps (week 1)
1. Download-and-audit each candidate in the table; record rows, groups, group-size distribution, time coverage, licence, and which fields are recorded vs reconstructed. Output: `docs/01_dataset_audit.md` and a CSV. Drop any that fail the criteria and say why.
2. Read the exact ICML 2027 policy on concurrent submission and the call for papers; confirm deadlines.
3. Author confirms solo/compute and whether the two submitted datasets may appear as extra benchmark data.
