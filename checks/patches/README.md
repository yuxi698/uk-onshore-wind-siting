# Cell score and connected land in Figure 5

From the repository root run `python checks/patches/patches.py` with NumPy, pandas and SciPy installed. Elsewhere pass `--root PATH` pointing to the directory containing both `inputs.zip` and `reference.zip`. The script uses the archived UK land mask, the seven scoring layers and the upper triangle of the stage 03 comparison matrix. It restores the lower triangle by exact reciprocation before calculating the column-normalised row means.

## Why area overstates the number of sites

This sensitivity test asks what would happen if **each cell** needed a score of 3.5. The actual portfolio uses a mean score of at least 3.0 across each footprint. The two rules screen different objects.

The UK has 4,697 one-kilometre cells at or above 3.5. Ignoring their locations, this is enough land for 46 projects of 100 cells each. Edge contacts give 1,259 patches. For a patch with area A in square kilometres, disjoint projects of 100 cells cannot number more than floor(A / 100). Summing across patches gives four. Allowing diagonal contact instead gives an upper bound of seven.

To test whether the four projects fit the geometry, enumerate land grid centres containing at least 100 high-scoring cell centres within 10 km. Of 961 such centres, 228 contain an edge-connected set of the required size. They all fall into the four patches large enough to host a project. Within each patch, select the centre maximising the largest connected component inside its disc, breaking ties in row then column order. Their minimum separation is 53 km. A connected set of at least 100 cells contains a connected subset of exactly 100 cells by growing along edges until reaching the target. The upper bound of four is therefore attainable under the area, connectivity, radius and spacing rules alone.

The counts impose no turbine layout, grid access, profitability, jurisdiction or other downstream conditions. They describe geometric capacity under this alternative score floor. They do not estimate deliverable wind capacity. All grid coordinates in the output are cell centres in British National Grid metres (EPSG:27700).

## Results

- `bounds.csv` shows UK areas, component sizes and upper bounds under different cell floors. Corner contact gives a relaxed upper bound whose attainability is untested.
- `patches.csv` lists the four large patches, one representative centre in each, and the nearest initial C centre as a geographic reference. The overlap column counts shared cells with the final N footprints.
- `centres.csv` lists all qualifying centres with the size of the relevant connected component inside their 10 km disc. Surrounding land can belong to other components.
- `cells.csv` lists the centres of all cells in the four large patches at the 3.5 threshold.

Input sources and licences follow SOURCES.md in the repository. Codex assisted with test design, implementation and verification.
