# Sources and licence

These files were derived from public Perturb-seq data for the INF8245AE course competition (Polytechnique Montréal, Fall 2026). The derived data are distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/), the most restrictive licence among the sources. Use them for this course only.

Processing: cells were pooled per knocked-down gene and cell line. Expression was normalised to counts per 10,000 (CP10K). Responses are log(1 + CP10K) differences from the control cells of the same line, centred by the line's average response over the released entries. Only knocked-down genes and measured genes shared by all sources are kept.

| Lines | Source | Licence |
|---|---|---|
| K562, RPE1 | Replogle, J. M. et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* 185, 2559–2575 (2022). Data: figshare+ 20029387. | CC BY 4.0 |
| Jurkat, HepG2 | Nadig, A. et al. Transcriptome-wide analysis of differential expression in perturbation atlases. *Nature Genetics* (2025). Data: GEO GSE264667. | Public GEO deposit |
| HCT116, HEK293T | X-Atlas/Orion, Xaira Therapeutics (2025). Preprint: bioRxiv, doi:10.1101/2025.06.11.659105. | CC BY-NC-SA 4.0 |

The derived files are not endorsed by the original authors.
