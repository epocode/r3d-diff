# Residual Bank Risk Audit

This is a lightweight audit. It does not train a new backbone or diffusion model.

## Split Residual Stats

| Candidate | Split | MSE | MAE | Residual abs mean | Residual std |
| --- | --- | ---: | ---: | ---: | ---: |
| insample | train | 0.267287 | 0.357003 | 0.357003 | 0.516972 |
| insample | val | 0.486566 | 0.468531 | 0.468531 | 0.697499 |
| insample | test | 0.330884 | 0.368625 | 0.368625 | 0.575214 |
| oof | train | 0.301391 | 0.374546 | 0.374546 | 0.548987 |
| oof | val | 0.486566 | 0.468531 | 0.468531 | 0.697499 |
| oof | test | 0.330884 | 0.368625 | 0.368625 | 0.575214 |

## Retrieval Audit

| Candidate | Query | Base MSE | Naive MSE | Similarity MSE | Oracle Best MSE | Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| insample | val | 0.466412 | 0.690909 | 0.691318 | 0.697361 | 0.403445 |
| insample | test | 0.326715 | 0.572336 | 0.572719 | 0.593031 | -0.115545 |
| oof | val | 0.466412 | 0.721383 | 0.721840 | 0.727000 | 0.433117 |
| oof | test | 0.326715 | 0.622349 | 0.622737 | 0.643169 | -0.125386 |
