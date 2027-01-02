# `.n4a` versions

`.n4a` is the exchange file of the ecosystem: recipes, fitted models, datasets, predictions,
scores and where they come from. There is one container,
[`nirs4all.n4a.container.v1`](contracts/n4a-container-v1/README.md), with the members of each
owner and the links between them. [Models in `.n4a` files](n4a_native_actions.md) describes how
to write, read and train a model again.

| Content | Owner |
| --- | --- |
| The recipe, the folds, the scores and the predictions | DAG-ML |
| The fitted state of a method | Methods, or the host program of the operator |
| The dataset | IO, with the sample names of DAG-ML-Data |
| The container, its list of members and its links | Core |

## Rules

1. A reader looks at the format and its version first. It refuses what it does not know and
   names it, and it never tries another reader.
2. There is one version of each format. A release reads the files of its own series. Train the
   model again, or keep the release that wrote the file.
3. The container, the recipe language, the results, the fitted states and the ABI each have
   their own version. The version of a package replaces none of them.
4. Reading changes no file. An update writes a new container, with a new digest.
5. Each member has a safe relative path, a size and a SHA-256. The bytes of a state are never
   written again through another serializer.
6. To read a file, to predict with its model and to train it again are separate operations. Each
   one can be refused: for example, the scores of a Python model are readable in R, but R cannot
   predict with it.

The size of the content and the number of members have no limit. Only the memory budget that a
program gives, the memory of the computer and the limits of ZIP64 bound an operation.

The keys of the free `metadata` and `diagnostics` maps are not checked. A writer must put there
nothing that changes a number.
