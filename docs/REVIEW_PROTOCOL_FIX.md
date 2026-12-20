# Review of the share-encryption fix (pre-review, self-review)

Scope: key_exchange.py (Hospital.__init__, new_round, pair_shared, share_shared) and dropout_recovery.py
(prepare, read_share, unmask). Verified by reading the code and by running: Part A tests (all seven
files pass), the integration test (Part B), demo_share_key_leak.py (attack blocked).

## What changed
Share encryption now uses a static X25519 share pair per hospital, instead of the ephemeral pair. The
static public key is included in the round message and covered by the identity signature. Mask seeds
still come from the ephemeral keys.

## Checked and found sound
1. The static private key is used only in share_shared. It is never sent, never Shamir-shared, and
   never reconstructed by the server.
2. Only the ephemeral private key (sk) and the self-mask seed (b) are Shamir-shared.
3. Each message key is HKDF-SHA256(static DH secret, info = "share|" || round || sender || receiver).
   The info string includes the round, sender and receiver, so each key is used for one message only.
4. Nonces are 12 bytes (round, sender, receiver), unique per message. Nonce reuse across messages
   cannot occur, since keys are unique per message.
5. The peer's round message is verified by its Ed25519 signature before any key is derived from it.
   The signature covers hid, round, eph_pub and share_pub. Forged and replayed messages are rejected
   (tests 3 and 4 in test_key_exchange.py).
6. The self-share entry sent[i][i] stays with the hospital. unmask uses it only when the server asks
   for a self-share of that hospital, which is the same one-response rule as for other survivors.
7. The one-response rule is enforced by each hospital (_unmask_state), not by the server.
8. ChaCha20-Poly1305 authenticates each share. A share sent to one hospital cannot be decrypted by
   another (test 6, test_dropout_recovery.py).
9. The attack in demo_share_key_leak.py fails at decryption (K = 16, t = 3, three dropouts).

## Residual risks (not closed by this fix)
R1. No forward secrecy for shares. The static share key is long-lived. If a hospital's static
    private key is later compromised, the share ciphertexts it received in past rounds can be decrypted.
    Mitigation options: per-round share keys agreed through a second ephemeral exchange, or key rotation.
R2. Survivor-set equivocation by an active server. Each hospital checks only its own requests. A
    malicious server can give different hospitals different survivor sets. The threat model in the
    paper is honest-but-curious, so this is outside the claim, but it should be stated plainly.
R3. Key registration is out of band. The identity public keys must be authentic when registered.
    This is an operational assumption, not checked by the code.
R4. Side channels: the implementation uses Python integers for Shamir arithmetic and is not
    constant-time (already stated in the paper).
R5. The fix has not been reviewed by a cryptographer, and no formal proof exists.

## Questions for the cryptographic reviewer
Q1. Is the share-key derivation (static DH, HKDF with round/sender/receiver info) appropriate, given R1?
Q2. Should share keys be per round, and what is the cheapest correct way to add forward secrecy?
Q3. Is the one-response rule sufficient against an honest-but-curious server, and what is needed against an active one (R2)?
Q4. Is the mod 2^64 int64 masking with PRG output over the full int64 domain correct for uniform hiding
    and exact cancellation (secure_agg.py)?
Q5. Are the Shamir field size (2^521 - 1) and the 63-bit seed space appropriate?

## Result of this review
No new leak found in the changed code. The demonstrated attack is blocked. The residual risks above
must be stated in the paper and reviewed by a cryptographer before the security claim is made.
