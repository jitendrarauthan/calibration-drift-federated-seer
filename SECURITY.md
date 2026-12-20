# Security policy and known open issues

The secure-aggregation protocol (`code/protocol/`) is designed for an honest-but-curious server and a
collusion bound of at most t-2 hospitals.

## Open issues (not independently reviewed)
1. **Unverifiable shares.** A survivor that submits a wrong share corrupts the aggregate silently.
   Planned fix: Feldman or Pedersen commitments on the Shamir polynomials.
2. **Survivor-set equivocation.** A malicious server can show different survivor sets to different hospitals.
   Planned fix: signed survivor-list broadcast with an echo round.
3. **No forward secrecy for share keys.** A later compromise of a static share key exposes earlier share ciphertexts.
   Planned fix: per-round signed ephemeral share keys.

## Reporting
Report suspected vulnerabilities by opening a private security advisory on the repository, or by email to the author.
