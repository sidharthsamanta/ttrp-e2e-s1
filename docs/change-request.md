# R1 change and verification

[Pull request #1](https://github.com/sidharthsamanta/ttrp-e2e-s1/pull/1) into main explains the user-facing change, its purpose, and how it was tested. The additional reflection is in [R1.md](reflections/R1.md).

Adds GET /top so the sales team can retrieve the highest published probabilities without changing the batch output or POST /score. Results use customer ID to break ties and accept a count from 1 through 100. Regression tests cover ordering and invalid counts. The TTRP Actions workflow checks the existing scoring contract.
