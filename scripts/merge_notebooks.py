"""Merge the section notebooks into final_project.ipynb (run from the project root)."""
import nbformat

PARTS = ["01_data_tfidf", "02_naive_bayes", "03_svd_lr", "04_pca_lr", "05_final_comparison"]

final = nbformat.v4.new_notebook()
appendix = []
for part in PARTS:
    nb = nbformat.read(f"notebooks/{part}.ipynb", as_version=4)
    cells = nb.cells
    final.metadata = nb.metadata
    if part == "02_naive_bayes":  # keep the helper-source appendix for the very end
        start = next(i for i, c in enumerate(cells) if c.source.startswith("## Appendix"))
        cells, appendix = cells[:start], cells[start:]
    final.cells.extend(cells)
final.cells.extend(appendix)
nbformat.write(final, "final_project.ipynb")
print("Wrote final_project.ipynb with", len(final.cells), "cells")
