# MESI-KV — *IEEE Access* Manuscript Pipeline

Contains the 12-page two-column **IEEE Access (`\documentclass{ieeeaccess}`)** manuscript, BibTeX bibliography, 5 vector PDF figures, IEEE Access template class/font/logo assets, static LaTeX & desk-rejection validator, compiled PDF (`main.pdf`), and one-click Overleaf/submission bundle (`mesikv_access_overleaf.zip`).

## Quick Commands

### 1. Regenerate All 5 Figures from Verified Telemetry
```bash
python3 ../scripts/generate_paper_figures.py
```

### 2. Run Static LaTeX, Citation, Cross-Reference, Abstract & IEEE Access Validator
```bash
python3 validate_latex.py
```

### 3. Compile PDF
* **Overleaf (1-click):** Upload `mesikv_access_overleaf.zip` directly as a new project on Overleaf (`pdfLaTeX` compiler, main document `main.tex`).
* **TeX Live / MacTeX:**
  ```bash
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```

---

## IEEE Access Submission Checklist

### Format & Desk-Rejection Compliance (`main.pdf`)
* **Document Class:** `\documentclass{ieeeaccess}` (`ieeeaccess.cls` + `spotcolor.sty` + IEEE Access logos and Formata/GiovanniStd/Times font assets).
* **Page Count:** **12 pages** (well under IEEE Access's `< 20` page recommended length, inclusive of references and Appendix A proofs).
* **Abstract:** Single paragraph, **198 words** (within IEEE Access's `150–250` word requirement), zero inline math, zero citations, zero footnotes.
* **Keywords:** Alphabetical `\begin{keywords}` block (`Attention taint analysis, cache coherence, directory protocols, disaggregated KV-cache serving, large language model agents, rotary position embedding.`).
* **Mandatory Disclosures & End Formatting:** Author ORCID (`0009-0009-9058-5375`), Data and Code Availability (GitHub + 3 Hugging Face Hub repos), Acknowledgments and Competing Interests, and `\EOD` with all end author biography blocks stripped.
