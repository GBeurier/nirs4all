# DAG-ML reads a DSL recipe: the client only writes the list as JSON.
test_that("a DSL recipe keeps its names, its order, one-element lists and empty choices", {
  recipe <- list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(
    list(`_or_` = list(list(class = "n4m:preprocessing.scatter.snv"), NULL)),
    list(model = list(class = "n4m:models.regularized.ridge", params = list(alpha = 0.1)))))
  expect_identical(nirs4all:::.nirs4all_pipeline_recipe_json(recipe), paste0(
    '{"schema":"dag-ml.pipeline-dsl.v1","dsl":[{"_or_":[{"class":"n4m:preprocessing.scatter.snv"},null]},',
    '{"model":{"class":"n4m:models.regularized.ridge","params":{"alpha":0.10000000000000001}}}]}'))
})

test_that("a list refuses an integer that R rounds, and text keeps it", {
  write <- nirs4all:::.nirs4all_pipeline_recipe_json
  dsl <- function(seed) list(schema = "dag-ml.pipeline-dsl.v1", generation = list(seed = seed),
    dsl = list(list(model = list(class = "n4m:models.regularized.ridge", params = list(alpha = 1e300)))))
  steps <- function(seed) list(steps = list(list(method_id = "models.regularized.ridge", role = "regressor",
    params = list(seed = seed))), candidates = list(list()))
  for (recipe in list(dsl, steps)) {
    for (seed in c(9007199254740993, -2^53, 1e16))
      expect_error(write(recipe(seed)), "integer of 2^53 or more, which R rounds; give the recipe as JSON text",
                   fixed = TRUE)
    expect_match(write(recipe(2^53 - 1)), "9007199254740991", fixed = TRUE)
  }
  text <- '{"schema":"dag-ml.pipeline-dsl.v1","generation":{"seed":9007199254740993},"dsl":[]}'
  expect_identical(write(text), text)
})
