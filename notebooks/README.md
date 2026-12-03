# Exploratory notebook

`EDA.ipynb` is a historical exploratory experiment, not the authoritative evaluation. Its earlier preprocessing and resampling experiments may leak information across splits. Do not quote its model scores as final results. Use the reproducible `src.train` and `src.finalize` workflows, which fit preprocessing inside cross-validation and reserve a separate threshold-validation partition. The static dataset supports recorded State classification, not a verified future forecast.
