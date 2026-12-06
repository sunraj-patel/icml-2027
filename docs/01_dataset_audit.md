# Dataset audit, round 1 (2026-12-07)

Reproduce: `python3 -I scripts/audit_all.py` (reads untracked `audit_raw/`, writes `docs/01_dataset_audit.csv`).
Numbers below are computed from downloaded files unless tagged. "Recorded" = a field in the source file; "reconstructed" = derived by us.
Group sizes are rows per group; `eff` = 1/sum(p^2), the effective number of equally sized groups (it bounds how many groups a grouped split really has).

## Downloaded and audited

| Dataset | Source / licence | Rows | Grouping field | Groups | Median size | Max size (share) | eff | Time field | Institution field |
|---|---|---:|---|---:|---:|---|---:|---|---|
| Copper alloys (Sci Data 2023) | figshare c.6475600, CC0 | 1,831 | DOI, recorded | 46 | 17.5 | 374 (20%) | 13.6 | none (Crossref lookup would be reconstructed) | none |
| MPEA mechanical (Sci Data 2020) | figshare 12642953, licence field empty in API; Citrine GitHub repo exists: **licence not confirmed** | 1,545 (630 distinct formulas) | Reference ID, recorded | 265 | 4 | 78 (5%) | 101.6 | publication year 2004-2019, recorded | none |
| SCM concrete (Mendeley 2025) | npwgdyy4np v2, CC BY 4.0 | 1,456 | Reference (DOI), recorded on only 137 rows; **forward-filled by us** | 137 | 6 | 122 (8%) | 49.3 | none | none |
| AM fatigue DB, S-N | figshare 22337629 (xlsx), licence field empty in API: **not confirmed** | 15,146 points / 1,610 curves | DOI, recorded | 459 | 25 | 146 (1%) | 292.1 | publication year 2006-2023, recorded | institution string, recorded |
| AM fatigue DB, e-N | same | 1,840 / 236 curves | DOI | 79 | 16 | 150 (8%) | 39.6 | 2010-2022 | recorded |
| AM fatigue DB, da/dN | same | 178,061 / 614 curves | DOI | 135 | 781 | 8,786 (5%) | 51.4 | 2005-2023 | recorded |

AM fatigue S-N additional groupings: institution string 370 groups (eff 199), material 96 (eff 5.8, top material 36% of points), curve id 1,610 (eff 1,195).

## Findings that change the plan

1. **The AM fatigue database is the strongest candidate.** It is the only audited set where institution, country, year and DOI are all *recorded*, not reconstructed, which is the scarce resource the mandate needs for laboratory- and institution-aware splits. It also has a natural hierarchy: point -> curve (dataset id) -> DOI -> institution.
2. **Caveat on its institution field.** One value per paper (mean 1.0 distinct institution strings per DOI), stored as a `;`-separated list of all authors' institutions. So the median institution string maps to one DOI; institution grouping on the raw string is nearly identical to DOI grouping, and a genuine lab-level split requires splitting the list into entities and handling papers with several institutions (a graph/connected-components grouping). That entity resolution is reconstruction and must be reported with its error. Not yet done.
3. **Within-curve correlation is large.** S-N points sit on 1,610 curves (median 8 points) inside 459 papers. A split that is random at point level shares curves across train and test, which is a natural leakage channel one level below the DOI. Row counts overstate independent information.
4. **Material imbalance.** One alloy accounts for 36% of S-N points (eff 5.8 material groups). Entity-aware (material-held-out) evaluation has very few effective groups, so its CIs will be wide (this matters for H5).
5. **Copper alloys: only 46 DOIs, eff 13.6.** Group-level uncertainty will dominate; useful as the low-group-count regime in the power analysis, weak as a main benchmark. Hardness is available for 1,614 rows, conductivity 1,826, yield strength only 163, UTS 276.
6. **Concrete: the source reference is recorded on 137 of 1,456 rows.** Forward-filling assumes rows of one paper are contiguous; this is an assumption (mix ids such as `R1_F40`, `R1_F55` suggest per-reference blocks, but I did not verify against the papers). Labelled "reconstructed". Missing values are coded as -1 (e.g. 1,061 of 1,456 splitting-tensile values, 1,440 of 1,456 creep values), which would silently become a feature value if not handled. Only compressive strength is complete (1,456), so it is the only usable target.
7. **No exact feature-duplicate clusters span groups** in copper (91 clusters, 0 spanning), MPEA (55, 0), and no S-N/e-N/da-dN point duplicates span DOIs; concrete has 1 cluster spanning references. This means exact cross-group duplication is rare in these sets, unlike the text-mined battery data, so leakage here would have to come through near-duplicates, shared processing/material families, curve structure and time. That is a result worth stating because it limits what an exact-match detector can find.
8. **Time coverage is front-loaded recent.** AM S-N: 2017-2022 holds about 93% of points (14,128 of 15,146), so any temporal split puts a handful of early years in training; reported as a limitation, not hidden.

## Not downloaded; status

| Candidate | Status | Why |
|---|---|---|
| NIMS steel fatigue | **Excluded** from the shipped benchmark | Terms [SNIP] prohibit mass download and redistribution |
| NASA C-MAPSS | Not checked | NASA catalog text says the C-MAPSS entries were unavailable for download [SNIP]; the PCoE mirror was not tested. Simulated data: tests entity (engine unit) leakage only |
| AirfRANS | Not downloaded | GitHub repo licence reported as ODbL-1.0 (API). Simulated; group = geometry, not a publication. Large |
| Starrydata | Not downloaded | Project page URL I tried returned "Page not found"; snapshot route (figshare) and licence not confirmed |
| Low-temperature alloys (Sci Data 2025) | Not reachable | DOAJ page returned 403; find the article directly |

## Decisions for the author
- **Primary benchmark candidates:** AM fatigue (S-N, e-N, da/dN), MPEA, concrete (compressive strength only), copper alloys (low-group-count regime). Simulated sets and Starrydata remain optional for a second leakage mechanism.
- Confirm licences for MPEA and AM fatigue before redistributing derived splits (APIs returned an empty licence field; the papers are in Scientific Data, which normally uses CC BY, but I have not confirmed it for these records).
- Accept the entity-resolution work for institutions (item 2) as a first task, with its error measured.
