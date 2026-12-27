# Supplementary code

One command runs everything and stops at the first failure (about 15 seconds to one minute):

    pip install -r requirements.txt
    sh run_all.sh                  # ends with "ALL CHECKS PASSED"

Tested with Python 3.13 and gcc 13.3.

| File | Purpose |
|---|---|
| `architectures.py` | adjacency matrices built from the definitions |
| `spectra.py` | closed-form adjacency spectra |
| `verify.py` | all checks in Table S2, and the values in Tables 2, 3 and S3 |
| `independent_check.py` | second check of Theorems 8-11, Corollary 9, Proposition S2 (uses none of the other files) |
| `depth4_proof.py` | computer algebra for the proof of Theorem 9 (Section S5) |
| `enumerate.c` | search for graphs with equal spectra (Section S7); exports all pairs found |
| `confirm_pairs.py` | exact confirmation of the exported pairs (Section S7) |
| `pruning.py` | experiment in Section S3 (Table S1) |
| `pairs8.txt`, `pairs9.txt` | the 234 pairs of depth 8 and the pair of depth 9 |
| `*_output.txt` | output of the last run |

Every Python script exits with a nonzero status if a check fails.
