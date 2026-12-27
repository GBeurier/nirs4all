# 0. Choose the tools for your language

**Your goal:** install the package of your language, and know which recipes it runs. To begin at once, go to {doc}`start`.

| Language | Package | How to use it |
|---|---|---|
| Python | `nirs4all` on PyPI | `import nirs4all` |
| R | `nirs4all` on R-universe | `library(nirs4all)` |
| JavaScript, in Node.js or a web page | `nirs4all` on npm | `import { run } from 'nirs4all'` |
| Octave, MATLAB | the zip file of the [nirs4all-core releases](https://github.com/GBeurier/nirs4all-core/releases) | add its folder `nirs4all` to the path |
| Rust | `nirs4all` on crates.io | the crate, and the program `nirs4all-core-archive` |
| Command line | in the Python package `nirs4all`, or the program `nirs4all-core-archive` | `nirs4all help` |

They are bindings of one engine, **Nirs4all Core**. Core reads the data and the recipe, makes the folds, chooses the best candidate, computes the scores and writes the files. So the same recipe and data give the same numbers in each language. {doc}`languages` lists the functions, and the [table of functions by language](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SDK_API_PARITY.md) gives their limits.

## Which recipes run in which language?

The name of a step says what runs it:

| Name in a recipe | What runs it | Languages |
|---|---|---|
| `n4m:models.pls.pls_regression` | Methods, the library of nirs4all | All |
| `kfold`, `group_kfold` and the other words of `split` | Core | All |
| `sklearn.linear_model.Ridge`, or an object | A Python library | Python |
| `ranger::ranger`, or a controller | A package or a function of R | R |
| `r:ranger::ranger`, `python:sklearn.linear_model.Ridge` | A program of that language, which Core starts | All, except a web page: {doc}`/user_guide/pipelines/other_languages` |

Core refuses a recipe that it cannot run, and says why. A `.n4a` file of `n4m` steps needs nothing else. The file of a model of scikit-learn or of R also needs that library.

(native-runtime-setup)=
## The two files of Core and Methods

The Python package `nirs4all` 1.11 brings Core 0.11 and Methods 1.11: you have nothing to configure.

R, Octave and Node.js need two files of these series, and an environment variable for each:

- `NIRS4ALL_CORE_CLI`: the program `nirs4all-core-archive`;
- `N4M_LIBRARY_PATH`: the library `libn4m`, which the Python package `nirs4all-methods` holds.

```bash
cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive
pip install 'nirs4all-methods>=1.11,<1.12'

export NIRS4ALL_CORE_CLI="$(command -v nirs4all-core-archive)"
export N4M_LIBRARY_PATH="$(python -c 'import n4m; print(n4m.library_path())')"
```

A web page needs neither: it uses Core and Methods compiled to WebAssembly. {doc}`languages` shows how.

**Checkpoint:** name the package that you will call. Continue to {doc}`start`.
