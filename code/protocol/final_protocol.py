"""
Final protocol for the study (privacy setting: secure aggregation, no added noise).

Components
  * Registration: each hospital's Ed25519 identity public key is registered once, out of band.
  * Per round: authenticated ephemeral X25519 exchange (key_exchange.py) gives every pair a seed.
  * Aggregation: pairwise masking (secure_agg.py). The server learns only the sum over reporting hospitals.
  * Minimum participation: at least K_MIN = 3 hospitals must report. With two, a participant
    could infer the other's update exactly from the sum, so the round is aborted.

Privacy claims (exact wording used in the paper)
  * The server learns only the sum over the reporting hospitals, not any individual update
    (cryptographic claim under the stated assumptions: honest-but-curious server, no collusion that
    removes all honest masks, and a registered identity key per hospital).
  * Each hospital learns the sum over all reporting hospitals, which is inherent to FedAvg.
  * No differential-privacy budget is claimed. At four hospitals, Gaussian noise large enough for a
    useful budget overwhelms the signal (see privacy_feasibility.py).

Not implemented: dropout recovery. A round in which a registered hospital fails to report is aborted,
not completed.
"""
import numpy as np
from key_exchange import Hospital, run_round
from secure_agg import encode, decode, masked_update, aggregate, SCALE

K_MIN = 3


class RoundAborted(Exception):
    pass


class SecureRound:
    def __init__(self, hospitals):
        self.hospitals = hospitals          # list of Hospital objects, ordered by hid
        self.K = len(hospitals)

    def run(self, round_no, updates, reporting):
        """
        updates:   dict hid -> numpy vector (the hospital's clipped, weighted update)
        reporting: set of hids that report this round
        Returns the decoded sum over reporting hospitals.
        """
        if len(reporting) < K_MIN:
            raise RoundAborted(f"only {len(reporting)} hospitals reported; at least {K_MIN} required")
        if reporting != set(range(self.K)):
            # Without dropout recovery, the masks of missing hospitals cannot cancel.
            raise RoundAborted("a registered hospital did not report; dropout recovery is not implemented")
        seeds = run_round(self.hospitals, round_no)
        masked = [masked_update(i, encode(updates[i]), seeds, self.K) for i in range(self.K)]
        total = aggregate(masked)
        return decode(total)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    hosp = [Hospital(i) for i in range(4)]
    proto = SecureRound(hosp)
    ups = {i: rng.normal(0, 0.3, 6113) for i in range(4)}
    out = proto.run(1, ups, reporting={0, 1, 2, 3})
    print("max error vs plain sum:", float(np.max(np.abs(out - sum(ups.values())))))
