# Evidence Coverage Review

| Manuscript claim | Evidence | Status |
| --- | --- | --- |
| Four best CRPS_SUM values | R3D-Diff is the minimum completed value in every CRPS_SUM column | Supported |
| Three second-best marginal CRPS values | R3D-Diff is second on ETTm1, Weather, and Traffic | Supported |
| Eight point improvements over PatchTST | R3D-Diff MSE and MAE are lower on all four paired rows | Supported |
| Reliability is risk-motivated | Scalar excess-risk identity plus explicitly assumption-dependent proxy | Supported with boundary |
| Full-joint recovery | CRPS_SUM evaluates only the channel-sum projection | Prohibited |
| Traffic RATD-A result | Both cells remain TBD | Pending; no claim allowed |
| Single-seed limitation | User explicitly excludes this framing because repeated full campaigns are infeasible | Omit from manuscript and submission blockers |

The revised narrative may state exact ranks and paired improvements. It must not
turn the ETTm1 diagnostic into a universal result, treat the implemented
reliability proxy as calibrated posterior trust, or claim recovery of the full
joint distribution.
