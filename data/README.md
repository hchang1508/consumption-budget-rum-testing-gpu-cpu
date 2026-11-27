# data/

The input data of the scripts in [`../analysis/`](../analysis/). Files are stored byte for byte as received
(`.gitattributes`: `data/** -text`). The tests' reference data are not here but in
[`../tests/fixtures/`](../tests/fixtures/).

## ks_fes/: the KS data (UK Family Expenditure Survey, 1975-1999)

Kitamura and Stoye's (2018) application data, as Smeulders, Cherchye and De Rock (2021) distribute it in their
replication repository, <https://github.com/BSmeulders/RandomUtilitywithCG>, folder `C++ Source/input`, commit
`919ba91` (2020-06-16). The 150 files (3, 4 and 5 composite goods; per year one price file and one household file)
are copied unchanged; their sha256 sums match that commit. SCD's folder also holds `DKSQ*` files, a second data set
their code can read; those are not copied.

| file | content |
|---|---|
| `<K>goods-p<YY>.csv` | year 19YY: the K prices divided by the year's median total expenditure, separated by spaces |
| `<K>goods-q<YY>.csv` | year 19YY: the first line is N, the number of households; then one line per household with its K budget shares, its total expenditure and its income, separated by commas |

There are 26,341 households over the 25 years, from 715 (1997) to 1,509 (1975). A household's bundle on its year's
normalized budget is shares / prices, and its patch is read off which other years' budgets it lies below
(`Instance.from_shares`). KS's estimator of the patch probabilities also uses total expenditure and income
(`analysis/scd_bootstrap.py`).

Run the scripts from `analysis/` with `INPUT=../data/ks_fes`.

**Terms.** SCD's repository has no licence file, and the FES microdata behind these files are distributed by the
UK Data Service under its end-user licence. The copy is kept for this private repository; check the terms before
making the repository public.
