# Package names

Install and import `nirs4all` in Python. Its dependencies include the compiled wheel `nirs4all-core`.

| Target | Distribution / external name | Import / module name |
| --- | --- | --- |
| Python | `nirs4all` | `nirs4all` |
| Rust | `nirs4all` | `nirs4all` |
| JavaScript/WASM | `nirs4all` | `nirs4all` |
| R | `nirs4all` | `library(nirs4all)` |
| MATLAB/Octave | `nirs4all` | `+nirs4all` namespace |

For Rust, JavaScript/WASM, R, and MATLAB/Octave, `nirs4all` is the package or
namespace name. It does not imply that every upstream domain has an executable
runtime binding in that host language; unavailable domains remain aggregate
metadata until their owning upstream publishes the corresponding binding.

A `.n4a` file holds a model or other artifacts. The command `n4a-datasets` belongs to `nirs4all-datasets`.
