# AcyCluDB — ACM SIGMOD 2027 Demonstrations Track Submission Checklist

Use this checklist from Overleaf compilation through final Microsoft CMT submission and Conflict-of-Interest (COI) lock to eliminate any risk of desk-rejection.

---

## 1. Overleaf Compilation & Layout Audit (ZERO Desk-Rejection)

1. **Create Overleaf Project:**
   - Upload `paper/main.tex`, `paper/references.bib`, and the `paper/figures/` folder containing:
     - `figures/fig_buffer_race.pdf`
     - `figures/fig_mvcc_bandit.pdf`
     *(Upload `paper/appendix_course.tex` and `figures/fig_evoguard_drift.pdf` in a **separate** Overleaf project or keep `appendix_course.tex` out of the SIGMOD submission PDF!)*
2. **Compiler Settings in Overleaf:**
   - Menu $ightarrow$ Compiler: **pdfLaTeX**
   - TeX Live version: **2024 or latest (2025/2026)** so the newest `acmart` class is loaded automatically.
   - Main document: `main.tex`.
3. **Mandatory SIGMOD 2027 Desk-Rejection Audit (Check Every Box):**
   - [ ] Document class is **EXACTLY** `\documentclass[sigconf,9pt]{acmart}` (9pt font, US Letter 8.5" × 11").
   - [ ] Compiled PDF is **EXACTLY $\le$ 4 pages** (target 3.85–4.00 full pages; **ZERO** stray lines or references spilling onto page 5).
   - [ ] **NO layout tampering:** zero overrides to `\textwidth`, `\textheight`, `\columnsep`, `\baselinestretch`, `geometry`, or negative `\vspace` hacks.
   - [ ] **Non-anonymous author block:** all 5 student authors + faculty advisor listed with real names, `Indian Institute of Technology Ropar`, institutional emails (`@iitrpr.ac.in`), and valid 16-digit `\orcid{XXXX-XXXX-XXXX-XXXX}` identifiers.
   - [ ] **Demo video URL updated:** `INSERT_VIDEO_ID` inside the Abstract replaced with the live unlisted YouTube link (tested in an incognito browser window).
   - [ ] **Zero undefined references/citations:** inspect Overleaf log for `??`, `Citation ... undefined`, `Overfull \hbox` > 5pt, or missing figure warnings.
   - [ ] **Balanced last page:** both columns on Page 4 terminate evenly via `\balance`.
   - [ ] **Vector figures crisp at 400% zoom:** confirm `fig_arch` (TikZ), `fig_buffer_race.pdf`, and `fig_mvcc_bandit.pdf` render as crisp vector graphics with readable axis labels.
   - [ ] **PDF metadata & fonts embedded:** open downloaded PDF in Adobe Reader / `pdffonts main.pdf` and verify Page Size = `612 x 792 pts (letter)` and all fonts are embedded (`yes`).

---

## 2. Author ORCID & Institutional Metadata Checklist (Complete Before Jan 8)

ACM SIGMOD 2027 mandates verified ORCIDs for all authors in CMT and `main.tex`:

| Role | Full Name | Email | ORCID Registered? | Linked in CMT Profile? |
| :--- | :--- | :--- | :---: | :---: |
| Author 1 | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |
| Author 2 | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |
| Author 3 | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |
| Author 4 | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |
| Author 5 | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |
| Advisor  | *[Insert Name]* | `...@iitrpr.ac.in` | [ ] | [ ] |

- [ ] Author order in `main.tex` matches CMT author order **identically**.
- [ ] Corresponding author email is active and monitored daily through notification.

---

## 3. January 11 — Microsoft CMT Submission Checklist

- [ ] **Track:** Confirm submission is placed in **Demonstrations Track** (not Research Track).
- [ ] **Title & Abstract:** Copy clean plain-text title and abstract (including the YouTube video URL) into CMT metadata fields so they match `main.tex`.
- [ ] **Primary / Secondary Subject Areas:** Select *Data Streams*, *Database Storage & Indexing / MVCC*, *Machine Learning for Databases*, and *Data Mining / Clustering*.
- [ ] **Upload Final 4-Page PDF:** Upload compiled `main.pdf` (renamed e.g. `AcyCluDB_SIGMOD2027_Demo.pdf`), re-download from CMT, and visually verify all 4 pages in CMT's previewer.
- [ ] **Equipment / Demo Requirements Field (if prompted):** Note "Standard 1× power outlet + table space + Wi-Fi optional (all PostgreSQL 16 + FastAPI workloads run 100% locally on presenter laptop; external monitor optional)."
- [ ] **Submit before 23:59 AoE on January 11** (aim to lock final PDF by **18:00 IST on January 11** to avoid last-minute portal congestion).

---

## 4. January 12 — Conflict-of-Interest (COI) Declaration Checklist

SIGMOD strictly enforces accurate COI declarations (missing or abusive COIs can result in desk-rejection):

- [ ] **Audit Every Author's Recent Co-Authors (past 24–36 months):** Collect full list of co-authors and advisors/advisees for all 5 students and the faculty advisor.
- [ ] **Institutional Conflicts:** Mark all PC members affiliated with **Indian Institute of Technology Ropar** (and any summer internship host institutions for student authors within the past 2 years).
- [ ] **Advisor / Advisee Conflicts:** Declare PhD advisor/advisee relationships for the faculty advisor regardless of time elapsed.
- [ ] **Cross-Check Against SIGMOD 2027 Demo PC List in CMT:** Verify every declared conflict has an accurate reason category (*Institutional*, *Co-author*, *Advisor/Advisee*, *Personal*).
- [ ] **Lock COI Form before 23:59 AoE on January 12** and save a screenshot / confirmation email of both the Jan 11 submission receipt and the Jan 12 COI confirmation.

---

## 5. Course Submission Bonus Checklist (Separate from SIGMOD)

- [ ] Compile `paper/appendix_course.tex` separately on Overleaf (with `figures/fig_evoguard_drift.pdf` if desired) into `AcyCluDB_Course_Appendix.pdf`.
- [ ] Submit **both** `AcyCluDB_SIGMOD2027_Demo.pdf` (strictly 4 pages) and `AcyCluDB_Course_Appendix.pdf` (50-test checklist + 6 viva talking points + full workload tables) to your course portal.
