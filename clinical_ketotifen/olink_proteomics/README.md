# Plasma proteomics: ketotifen phase II trial in soft tissue sarcoma

Plasma proteomic data from the phase II trial of ketotifen in soft tissue sarcoma
(EudraCT 2022-002311-39, Bank of Cyprus Oncology Centre), measured with the
**Olink Reveal** proximity extension assay (1,033 proteins).

**File:** `Ketotifen_STS_Olink_Reveal_proteomics.xlsx`

| Sheet | Contents |
|---|---|
| Read me | Study, assay, identifiers, colour key, analysis summary |
| Samples | One row per plate well: sample code, patient study ID, arm, timepoint, QC, plate position |
| NPX_matrix | NPX for every assay × patient sample, with LOD, fraction above LOD and filtering flag (862 retained) |
| LOD | Olink fixed limits of detection per assay |
| Delta_NPX | Per-patient change from baseline (ΔNPX) for the 9 paired chemotherapy-arm patients |
| Interaction_results | limma Treatment × Time interaction for the 862 retained proteins; 31 nominal candidates (P < 0.05) highlighted; none significant after Benjamini–Hochberg correction |
| NPX_long | Full Olink results report (long format) with patient-identifying columns removed |

**Units.** NPX (Normalized Protein eXpression) is a relative log2 unit; values are comparable
within an assay, not between assays.

**Identifiers.** Patients appear only as trial study IDs (`00001-Ket` … `00015-Ket`).
Sample codes are `KETnn_BL` (baseline), `KETnn_C3` (after cycle 3) and `KETnn_EOT`
(end of treatment). For patient 00010-Ket, the paired analysis uses the after-cycle-3
sample, as no end-of-treatment sample was collected.

**Analysis.** R 4.5.0, OlinkAnalyze 4.4.0, limma 3.66.0. Proteins were retained if they
passed assay QC and were above LOD in ≥50% of samples.

Clinical and imaging data from the trial are available on reasonable request from the
corresponding author.
