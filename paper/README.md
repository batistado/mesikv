# MESI-KV — *IEEE Transactions on Parallel and Distributed Systems* Manuscript Pipeline

Contains the 12-page two-column **IEEE Transactions on Parallel and Distributed Systems (`IEEEtran`, `10pt,journal,compsoc`)** manuscript, BibTeX bibliography, 5 vector PDF figures, static LaTeX & desk-rejection validator, compiled PDF (`main.pdf`), and one-click Overleaf/submission bundle (`mesikv_tpds_overleaf.zip`).

## Quick Commands

### 1. Regenerate All 5 Figures from Verified Telemetry
```bash
python3 ../scripts/generate_paper_figures.py
```

### 2. Run Static LaTeX, Citation, Cross-Reference, Abstract & Page-Budget Validator
```bash
python3 validate_latex.py
```

### 3. Compile PDF
* **Overleaf (1-click):** Upload `mesikv_tpds_overleaf.zip` directly as a new project on Overleaf (`pdfLaTeX` compiler, main document `main.tex`).
* **TeX Live / MacTeX:**
  ```bash
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
  ```

---

## IEEE Transactions on Parallel and Distributed Systems (TPDS) Submission Checklist

### Format & Desk-Rejection Compliance (`main.pdf`)
* **Document Class:** `\documentclass[10pt,journal,compsoc]{IEEEtran}` (`IEEEtran.cls` v1.8b).
* **Page Limit:** **12 pages** (exactly within TPDS's 12-page regular-paper free limit, inclusive of references, Appendix A proofs, disclosures, and author biographies).
* **Abstract:** Single paragraph, **187 words** (`<= 200` words strictly), zero inline math, zero citations, zero footnotes.
* **Mandatory Disclosures:** Author ORCID (`0009-0009-9058-5375`), `IEEEkeywords`, Data and Code Availability (GitHub + 3 Hugging Face Hub repos), Acknowledgments and Competing Interests, and 5 `IEEEbiographynophoto` biographies.

### Author Roster

| Order | Name | Email | Affiliation | Role / ORCID |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Mohammed Kamran Syed | `mohammedkamran.syed@ieee.org` | IEEE Independent Researcher, Mountain House, CA, USA | Corresponding & Submitting Author; ORCID: `0009-0009-9058-5375` |
| 2 | Anudeep Rentala | `anudeep.rentala@ieee.org` | IEEE Independent Researcher, Fremont, CA, USA | Co-Author |
| 3 | Somesh Rahul | `someshrahul@ieee.org` | IEEE Independent Researcher, Fremont, CA, USA | Co-Author |
| 4 | Raghuram Malpe Pai | `raghuram.pai@ieee.org` | IEEE Independent Researcher, Sunnyvale, CA, USA | Co-Author |
| 5 | Krishna Suman Dara | `krishna-suman.dara@ieee.org` | IEEE Independent Researcher, Sunnyvale, CA, USA | Co-Author |

### Recommended IEEE Taxonomy Keywords
* Cache coherence, directory protocols, disaggregated KV-cache serving, large language model agents, rotary position embedding, attention taint analysis, distributed systems.
