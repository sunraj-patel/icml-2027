# AM fatigue database: institution entity resolution (2026-12-07)

Script: `python3 -I scripts/am_institutions.py` (needs `audit_raw/amfat/am.xlsx`, `networkx`). Candidate merges: `docs/02_am_institution_merges.csv`.
Everything here is **reconstruction** from a recorded field, not recorded lab identity.

## Input
618 distinct DOIs in the metadata sheet, each with one `institution` string: a `;`-separated list of organisation names in Web-of-Science style (e.g. `Auburn Univ; Univ North Florida`). The lists are alphabetical in every example I printed, so **the corresponding-author/primary institution is not recoverable**. 585 distinct normalised organisation names.

## Resolution
- Normalisation: lower-case, punctuation stripped, whitespace collapsed.
- String-similarity candidates (SequenceMatcher ratio >= 0.85): 26 pairs, **reviewed by me by eye**; 1 true duplicate (`quintus technol ab` / `qunitus technol ab`, a typo), 25 are different organisations (e.g. Kyoto vs Tokyo Inst Technol, Taiyuan vs Wuhan Univ Sci & Technol). Precision of automatic fuzzy merging at this threshold = 1/26, so **it must not be used unreviewed**.
- Keyword scan found parent/child naming (hierarchy): ASTAR (two institutes) and Coimbra Polytechnic (ISEC vs Inst Politecn Coimbra). Merged as "level 1" (3 merges). `Univ Coimbra` is a separate university and was not merged.
- Not resolved (known limits): umbrella bodies such as Chinese Acad Sci (29 papers; many institutes under one name) and Fraunhofer are treated as one entity, which may merge distinct labs; I did not check country/sub-unit. No gold labels exist, so a true error rate cannot be computed. What is measured: merge-review precision above and the sensitivity of the grouping results below.

## Consequences for institution-aware splits
1. **Exactly disjoint institution splits are impossible here.** In the paper-institution bipartite graph, one connected component holds **500 of 618 papers (80.9%)**; removing the 10 highest-degree institutions still leaves a giant component of 64.6% (level 1: 399 papers). Grouping by connected components would give one huge group.
2. **So institution leakage must be minimised and measured, not removed.** 5-fold assignments, share of papers with an institution that also appears on a paper in another fold (20 seeds):

| Grouping used to assign folds | Residual overlap |
|---|---:|
| random at paper level | 0.885 (sd 0.007) |
| paper -> its most frequent institution (a proxy for "primary", reconstructed) | 0.666 (sd 0.018) |
| greedy-modularity communities (99 communities) of the institution co-authorship graph | 0.387 (sd 0.001) |

   Community grouping lowers overlap by half but does not eliminate it, and its largest fold holds 21.2% of papers. The tiny sd under community grouping reflects a fixed community partition (only the packing order varies), not stability of the estimate. Overlap values are descriptive on one dataset, one clustering algorithm; I did not test alternative clusterings.
3. **Methodological point for the paper:** institution-aware evaluation on multi-affiliation data needs a leakage-minimising partition plus a reported residual-overlap statistic, in line with the mandate to measure overlap rather than assert disjointness. DataSAIL (Joeres et al. 2025) targets this kind of problem [SNIP]; its use here is untested.

## Open items
- Decide the production institution grouping (communities vs modal institution) before looking at any model results, and freeze it.
- Check Chinese Acad Sci / Fraunhofer sub-unit handling; try one alternative community algorithm for sensitivity.
- Country (108 groups for S-N) is recorded and could serve as a coarser, cleaner "acquisition environment" grouping with no entity resolution.
