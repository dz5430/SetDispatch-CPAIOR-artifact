"""
Build the 3/4/5-machine UNRELATED product catalogs for the cost-objective PMS.

Design rules (deliberate, not random):
  1. NESTED. Column k of the m-machine catalog is identical for every m >= k,
     and columns 1-2 reproduce products_2m_unrelated.csv byte for byte. So the
     2/3/4/5-machine families differ only by ADDING machines, never by
     re-drawing the job population -- cross-m comparisons are clean.
  2. M1 is the legacy "old machine" column [7,2,5,5,9,11,5,7,4,6], shared with
     every products_*m_identical.csv, so S1/S2 stay comparable.
  3. BALANCED UNRELATEDNESS. In the 5-machine catalog each machine is the
     unique fastest option on exactly 2 of the 10 products, so no machine
     dominates and the assignment decision has real content at every m.
  4. Reversals are preserved: the per-product argmin moves with the product,
     which is exactly the "unrelated" (R) structure, not Q-like uniform speedup.
"""
import pandas as pd

# product:            0   1   2   3   4   5   6   7   8   9
M = {
    1: [7,  2,  5,  5,  9, 11,  5,  7,  4,  6],   # legacy old machine
    2: [5,  2,  4,  7,  7,  6,  5,  6,  3,  7],   # legacy products_2m_unrelated
    3: [8,  3,  6,  6,  6,  5,  6,  7,  5,  8],
    4: [7,  2,  3,  7,  8,  8,  5,  5,  4,  7],
    5: [6,  1,  5,  6,  9,  7,  4,  6,  5,  7],
}

for m in (3, 4, 5):
    df = pd.DataFrame({"product_id": range(10)})
    for k in range(1, m + 1):
        df[f"processing_time_{k}"] = M[k]
    df.to_csv(f"products_{m}m_unrelated.csv", index=False)
    print(f"wrote products_{m}m_unrelated.csv")

# ---- verification ----
import numpy as np
print("\nchecks")
base = pd.read_csv("products_2m_unrelated.csv")
for m in (3, 4, 5):
    df = pd.read_csv(f"products_{m}m_unrelated.csv")
    cols = [f"processing_time_{k}" for k in range(1, m + 1)]
    assert (df[cols[:2]].to_numpy() == base[["processing_time_1",
            "processing_time_2"]].to_numpy()).all(), "2m nesting broken"
    P = df[cols].to_numpy()
    mn = P.min(axis=1)
    winners = [tuple(np.where(P[i] == mn[i])[0] + 1) for i in range(10)]
    uniq = [w[0] for w in winners if len(w) == 1]
    print(f"  m={m}: col means {[round(P[:,k].mean(),2) for k in range(m)]}"
          f"  mean(min_j p) {mn.mean():.2f}  mean(mean_j p) {P.mean():.3f}"
          f"  unique-best count per machine "
          f"{[uniq.count(k+1) for k in range(m)]}  ties {sum(len(w)>1 for w in winners)}"
          f"  max spread {max(P[i].max()/P[i].min() for i in range(10)):.1f}x")
