# Calibration drift across diagnosis eras in breast cancer death risk models

Code, protocol implementation, and result files for a temporal-validation study of a censoring-aware
federated residual network on the SEER 17-registry Research Data.

**Data are not included.** The SEER data are licensed under a SEER data-use agreement and must be requested
from the US National Cancer Institute (https://seer.cancer.gov). Scripts expect the November 2025 SEER*Stat
extract described in `code/analysis/`.

## Layout
- `code/protocol/`: pairwise-masking secure aggregation with dropout recovery (Python, `cryptography`, `numpy`).
  Run the tests with `bash run_all_protocol_tests.sh`.
- `code/analysis/`: training, temporal validation, calibration, seed sweeps, and diagnostics (Python, PyTorch, `lifelines`).
- `code/paper/`: LaTeX source and built PDF of the manuscript.
- `results/json/`: summary result files (no patient-level data).
- `docs/`: cryptographic self-review and security notes.

## Reproducing the protocol tests (no SEER data needed)
```bash
cd code/protocol
pip install numpy cryptography
bash run_all_protocol_tests.sh
```

## Security status
The protocol is verified against its honest-but-curious threat model. It has **not** been independently
reviewed by a cryptographer. Known open issues are listed in `SECURITY.md`.

## Licence
TO BE CHOSEN BY THE AUTHOR (for example MIT for code; results under CC BY 4.0).
