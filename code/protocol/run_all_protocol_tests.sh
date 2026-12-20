#!/usr/bin/env bash
# Runs every protocol test. Stops at the first failure.
# Part A needs only numpy and cryptography. Part B needs torch and the federated code (run on the Mac).
set -euo pipefail
cd "$(dirname "$0")"
echo "== Part A: cryptographic and privacy tests (numpy, cryptography) =="
python3 test_secure_agg.py
python3 test_key_exchange.py
python3 test_end_to_end_protocol.py
python3 test_dp_accountant.py
python3 test_privacy_feasibility.py
python3 test_final_protocol.py
python3 test_dropout_recovery.py
echo
echo "== Part B: integration with the federated loop (torch) =="
python3 test_integration_secure.py
echo
echo "All protocol tests passed."
