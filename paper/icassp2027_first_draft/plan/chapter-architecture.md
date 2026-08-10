# Chapter Architecture

| Chapter | Logical job | Evidence dependency | Owner |
| --- | --- | --- | --- |
| Introduction | Motivate unreliable residual retrieval and state contributions | Literature map; OOF harm diagnostic | `intro-agent` |
| Method | Define retrieval, reliability, shrinkage, and conditional DDPM | `r3ddiff_compact_cache.py`, `train_r3ddiff_standard.py`, `train_r3ddiff_v0.py` | `method-agent` |
| Experiments | State protocol and interpret eligible rows without overclaiming | Frozen results and table schema | `experiments-agent` |
| Abstract/Conclusion | Compress the integrated story and limitations | All three chapters | controller |

The three major chapters have disjoint files and fresh owners. The controller integrates tables, references, disclosures, template notes, and the final short sections.
