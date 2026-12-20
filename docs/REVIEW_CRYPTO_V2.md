# Cryptographic review of the secure-aggregation protocol (v2)

Reviewer role: internal review acting as an independent cryptographer. This is not a substitute for an
external reviewer with a cryptography background. Scope: key_exchange.py, dropout_recovery.py,
secure_agg.py, final_protocol.py, and the test and attack scripts. Method: code reading, and execution of
attacks against the code (execution_review.py, crypto_review_pack.py, demo_share_key_leak.py, reuse test).

## Summary
The protocol is sound for the honest-but-curious server model in the paper, and the defects found in
this review are fixed in the current code, except the integrity and forward-secrecy items below.

## Findings

### Fixed in this review
F1 (HIGH, fixed). Self-mask reuse across rounds. The self-mask seed b_i was generated once per
   Participant, so reusing a Participant in a later round reused PRG(b_i). The server could subtract two
   uploads from the same hospital and recover the difference of the two updates. Reproduced: the seed was
   identical in rounds 1 and 2. Fix: a fresh 256-bit b_i each round, stored per round for unmasking.
   Current code: the seeds differ across rounds.

F2 (HIGH, fixed earlier). Share-encryption keys derived from ephemeral keys. A server that reconstructs
   dropped hospitals' ephemeral keys can decrypt the shares sent to them and recover a survivor's
   ephemeral key, self-mask seed and pair seeds, when K >= 2t. Fix: static X25519 share key pairs,
   signed in every round message. Current code: the attack fails (demo: NO LEAK; execution review: no
   leak for K = 4, 6, 8, 16 at every dropout count).

F3 (MEDIUM, fixed). 63-bit seeds. The pair seeds and self-mask seeds were 63 bits, which is short for a
   one-time-pad-style mask key. Fix: 256-bit pair seeds (HKDF output length 32), 256-bit self-mask seeds,
   and the PRG key derived from the full 32-byte seed. The server-side reconstruction of a dropped pair
   seed was updated to the same derivation, so the masks cancel.

F4 (MEDIUM, fixed earlier). Unbounded updates wrap silently in int64. Fix: encode() rejects coordinates
   above 10^6 and non-finite values before masking.

### Open
O1 (HIGH for an active adversary; out of the stated threat model). Unverifiable shares. A survivor that
   submits a wrong share changes the result by an arbitrary amount, with no error (reproduced: error
   5.1 x 10^11). Fix: verifiable secret sharing (Feldman commitments to the polynomial coefficients, or
   Pedersen), so each share is checked against a public commitment before use. This changes the share
   format and needs its own tests.

O2 (HIGH for an active adversary). Survivor-set equivocation. Each hospital checks only its own unmask
   request (one response per round). An active server can present different survivor sets to different
   hospitals. Fix: the server broadcasts the signed survivor list once, and each hospital verifies that
   the list it received matches the list the other hospitals receive (an echo round), before answering.

O3 (MEDIUM). No forward secrecy for share ciphertexts. Compromise of a static share key exposes that
   hospital's earlier share ciphertexts (reproduced: 3 of 3). Fix: a fresh ephemeral X25519 pair per round
   for share encryption, signed with the identity key, never secret-shared.

O4 (MEDIUM, operational). Collusion bound. The protocol cannot enforce the collusion bound. For a round
   to keep at least two honest survivors under any allowed dropout, the number of colluding hospitals
   must satisfy c <= t - 2. With K = 4 and t = 3, c <= 1. The paper now states this bound. Deployments
   should choose t >= c + 2 and check it at setup.

O5 (LOW). Mask derivation shares one label. Pair masks and self-masks both expand their seeds with the
   same HKDF label ("securefed-mask"). This is safe because the seeds are independent 256-bit values, but
   distinct labels would make the separation explicit and avoid an argument about it.

O6 (LOW). Shamir arithmetic in Python integers is not constant-time, so reconstruction timing can depend
   on secret values. The threat model does not include a timing-observing adversary; a reviewer should
   decide whether that matters for the deployment.

O7 (LOW). No post-quantum protection. X25519 and ChaCha20-Poly1305 are classical. Share ciphertexts
   recorded now could be decrypted later by an adversary with a large quantum computer. The exposure is
   limited to the dropout-recovery shares.

O8 (OPERATIONAL). Identity keys are registered out of band and their authenticity is assumed. Fingerprint
   verification or a PKI is required in practice.

O9 (INFORMATIONAL). The sum over survivors is revealed by design, and dropout identities are visible to
   the server. An abort also reveals how many hospitals responded.

## Tests run in this review (on the current code)
- Part A (seven files): all pass.
- Attack demonstration: NO LEAK.
- Execution review: no leak at any K or dropout count tested; signature substitution, ciphertext tampering,
  replay and second-request refusal all rejected.
- Crypto review pack: five checks pass; the lying-survivor finding (O1) remains.
- Reuse test: self-masks differ across rounds.

Not run here: Part B (integration with the federated loop) needs torch. The seed change affects the
mask path, so Part B must be run on the Mac before the change is accepted.

## Questions for an external reviewer
Q1. Is the static share key plus per-round signed messages design acceptable, or is per-round share
    encryption (O3) required?
Q2. Which verifiable secret sharing scheme (O1) is appropriate for Shamir over GF(2^521 - 1)?
Q3. Is an echo round sufficient for survivor-set consistency (O2), given the number of hospitals?
Q4. Is the collusion bound (O4) acceptable as a deployment rule?
