# Third-Party Notices — nirs4all-r

`nirs4all-r` (the R package `nirs4all`) is distributed under `CeCILL-2.1 OR AGPL-3.0-or-later`
(R: `CeCILL-2.1 | AGPL (>= 3)`), plus an optional commercial license; see
[`LICENSING.md`](LICENSING.md).

The package is pure R (`NeedsCompilation: no`) and vendors no source from outside the nirs4all
ecosystem. Its tests carry one training request and the shared node battery of `nirs4all-core`, licensed
`CECILL-2.1 OR AGPL-3.0-or-later`. The license texts ship under `inst/LICENSES/`.

The packages below are declared in `DESCRIPTION` and installed separately from CRAN or
R-universe; each keeps its own license. The fields are those of the `DESCRIPTION` of the installed
packages on 2026-12-26 (bit64 4.6.0.1, digest 0.6.39, glmnet 4.1.10, hardhat 1.4.4, jsonlite 2.0.0, mixOmics 6.26.0,
mlr3 1.8.0, parsnip 1.7.0, pls 2.8.5, processx 3.8.6, prospectr 0.2.8, ranger 0.18.0, recipes 1.3.1,
rpart 4.1.24, testthat 3.3.2, torch 0.17.0, xgboost 3.2.1.1).

| Package | Role | License (R `DESCRIPTION`) |
|---|---|---|
| `digest` | Imports | GPL (>= 2) |
| `jsonlite` | Imports | MIT + file LICENSE |
| `stats`, `tools`, `utils` | Imports (base R) | Part of R: GPL-2 \| GPL-3 |
| `n4m`, `nirs4allformats`, `nirs4allio` | Suggests (nirs4all ecosystem) | Project license `CECILL-2.1 OR AGPL-3.0-or-later` |
| `bit64` | Suggests | GPL-2 \| GPL-3 |
| `glmnet` | Suggests | GPL-2 |
| `hardhat` | Suggests | MIT + file LICENSE |
| `mixOmics` | Suggests | GPL (>= 2) |
| `mlr3` | Suggests | LGPL-3 |
| `parsnip` | Suggests | MIT + file LICENSE |
| `pls` | Suggests | GPL-2 |
| `processx` | Suggests | MIT + file LICENSE |
| `prospectr` | Suggests | MIT + file LICENSE |
| `ranger` | Suggests | GPL-3 |
| `recipes` | Suggests | MIT + file LICENSE |
| `rpart` | Suggests | GPL-2 \| GPL-3 |
| `testthat` | Suggests | MIT + file LICENSE |
| `torch` | Suggests | MIT + file LICENSE |
| `xgboost` | Suggests | Apache License (== 2.0) \| file LICENSE |

## Why the dual license is allowed

- A dependency's license governs that dependency and works that combine it; it does not restrict
  the license `nirs4all-r` grants on its own code. No dependency declares terms that forbid
  offering `CECILL-2.1 OR AGPL-3.0-or-later` for this package.
- The `AGPL-3.0-or-later` alternative is the license the package already had, so the dual grant
  removes no option a user had before.
- Combining is a separate question that each distributor of a combined work must check: the
  permissive dependencies and the GPL-3/LGPL-3/GPL (>= 2) ones can be combined under AGPL-3.0
  (GPL-3.0 and AGPL-3.0 section 13). CeCILL-2.1 article 5.3.4 lets CeCILL code be distributed
  with code under any version of the GNU GPL (2 or later) or GNU AGPL (3 or later) under that
  GNU license, which covers the optional GPL-2-only `glmnet` and `pls`. It does not make GPL-2-only code
  compatible with AGPL-3.0, GPL-3.0-only `ranger` or Apache-2.0 `xgboost` inside one combined
  work, and the optional commercial license of this package cannot waive any dependency's
  obligations.
