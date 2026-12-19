# Historical repetition inputs

These synthetic E04 and E05 files are byte copies of the SDK examples
at 9e6575076535e764618d4bda899e1b9a8b0f9dfa. The generator assigned
repetition labels to unrelated spectra and shuffled rows across train and
test. Some identifiers therefore occur in both partitions. The original
scores are useful only to detect changes in the historical Python executor.

Keep the unchanged numerical baselines paired with these files in
`test_parity_baseline.py`. The current public API must reject the shared
identifiers. The live comparisons use the disjoint datasets in
`examples/sample_datasets`.
