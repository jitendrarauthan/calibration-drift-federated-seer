"""
Per-round cost of the final protocol: key exchange, share distribution, masking, unmasking.
Measures wall-clock time for K hospitals (4 and 16) with D = 6,369 parameters, averaged over repeats.
Writes results/protocol_cost.json (relative to this folder's parent). Run on the Mac for Apple M4 numbers.
"""
import json, platform, time, os
import numpy as np
from key_exchange import Hospital
from dropout_recovery import Participant, masked_upload, server_aggregate
from secure_agg import encode

D, REPEATS = 6369, 5

def one_round(K, t, round_no, rng):
    hosp = [Hospital(i) for i in range(K)]
    updates = {i: rng.normal(0, 0.3, D) for i in range(K)}
    timings = {}
    t0 = time.perf_counter()
    msgs = {h.hid: h.new_round(round_no) for h in hosp}
    ids = {h.hid: h.identity_pub for h in hosp}
    timings["key_advertise"] = time.perf_counter() - t0

    parts = [Participant(h) for h in hosp]
    t0 = time.perf_counter()
    sent = {i: parts[i].prepare(round_no, msgs, ids, K, t) for i in range(K)}
    timings["share_distribution"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    seeds = {}
    for a in hosp:
        for b in hosp:
            if a.hid < b.hid:
                seeds[(a.hid, b.hid)] = a.pair_seed(msgs[b.hid], round_no, a.hid, ids[b.hid])
    timings["pair_seeds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    uploads = {i: masked_upload(parts[i], encode(updates[i]), round_no, seeds, K) for i in range(K)}
    timings["masking"] = time.perf_counter() - t0

    responses = {j: parts[j].unmask(round_no, set(range(K)), set(), msgs, ids, sent) for j in range(K)}
    t0 = time.perf_counter()
    server_aggregate(uploads, set(), K, t,
                     lambda d: [(j + 1, responses[j]["key"][d]) for j in range(K)],
                     lambda i: [(j + 1, responses[j]["self"][i]) for j in range(K)],
                     msgs, ids, round_no)
    timings["server_unmask_and_sum"] = time.perf_counter() - t0
    return timings

results = {"machine": platform.machine() + " " + platform.platform(), "D": D, "repeats": REPEATS, "by_K": {}}
for K in [4, 16]:
    t = 3 if K == 4 else 9
    runs = [one_round(K, t, 1 + r, np.random.default_rng(r)) for r in range(REPEATS)]
    summary = {k: {"mean_s": float(np.mean([r[k] for r in runs])), "sd_s": float(np.std([r[k] for r in runs], ddof=1))} for k in runs[0]}
    summary["total_mean_s"] = float(np.mean([sum(r.values()) for r in runs]))
    results["by_K"][str(K)] = summary
    print(K, {k: round(v["mean_s"], 4) if isinstance(v, dict) else round(v, 4) for k, v in summary.items()}, flush=True)

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "protocol_cost.json"), "w") as f:
    json.dump(results, f, indent=2)
print("wrote results/protocol_cost.json")
