# DAG-ML reads a DSL recipe: the client only writes the list as JSON.
test_that("a DSL recipe keeps its names, its order, one-element lists and empty choices", {
  recipe <- list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(
    list(`_or_` = list(list(class = "n4m:preprocessing.scatter.snv"), NULL)),
    list(model = list(class = "n4m:models.regularized.ridge", params = list(alpha = 0.1)))))
  expect_identical(nirs4all:::.nirs4all_pipeline_recipe_json(recipe), paste0(
    '{"schema":"dag-ml.pipeline-dsl.v1","dsl":[{"_or_":[{"class":"n4m:preprocessing.scatter.snv"},null]},',
    '{"model":{"class":"n4m:models.regularized.ridge","params":{"alpha":0.10000000000000001}}}]}'))
})
