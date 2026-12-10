# Final report

`main.pdf` is the final CVPR-format report: eight pages of main text, followed by references
and a one-column reproducibility appendix. The report source is `main.tex`; compile it from
this directory with `tectonic main.tex` or upload the folder to Overleaf with `main.tex` as
the main file.

The appendix links each major table, figure, and result to its source in the repository.
The report's central comparison and limitations are summarized in the abstract and conclusion.
In particular, CLIP settings were selected using pilot metrics on two categories that also
appear in the full grid; the resulting encoder comparison is therefore not fully independent.

The PDF's six-case heatmap figure compares DINOv2 and CLIP on identical images. The
supplementary `figures/five_case_method_comparison.png` adds the template baseline on five
candle examples. DINOv2 and CLIP maps in that panel were rebuilt from cached features and
checked against their archived image scores. Maps are independently contrast-scaled for
display, so their colors are not comparable as absolute scores.
