import pickle

import numpy as np
import pandas as pd
from fastcore.script import call_parse


def ceiling(df, min_n, prior):
    """Bounds of the inter-participant noise ceiling in McFadden's R2, pooled over responses.

    Lower bound: each response is predicted from the responses of the other participants to the same triplet, with a symmetric
    Dirichlet(`prior`) prior over the three choices. Upper bound: each response is predicted from all responses to the triplet,
    its own included. The two bounds follow the RSA noise ceiling of Nili et al. 2014 (https://doi.org/10.1371/journal.pcbi.1003553).

    Args:
        df (pd.DataFrame): one row per response, with columns participant, triplet (unordered) and chosen.
        min_n (int): minimum number of participants per triplet.
        prior (float): pseudo-count per choice for the lower bound.

    Returns:
        dict: number of triplets and of responses, lower and upper bound.
    """
    df = df.drop_duplicates(["participant", "triplet"])   # a repeat of the same participant is not an inter-participant response
    g = df.groupby(["triplet", "chosen"]).size().reset_index(name="c"); g["k"] = g.groupby("triplet").cumcount()
    c = g.pivot(index="triplet", columns="k", values="c").reindex(columns=[0, 1, 2]).fillna(0).values   # (triplet, 3) responses per chosen item
    c = c[c.sum(1) >= min_n]; n = c.sum(1, keepdims=True)
    r2 = lambda p: 1 + (c * np.log(np.where(c > 0, p, 1))).sum() / (n.sum() * np.log(3))
    return {"triplets": len(c), "responses": int(n.sum()), "lower": r2((c - 1 + prior) / (n - 1 + 3 * prior)), "upper": r2(c / n)}

@call_parse
def main(
    min_things: int = 10,  # THINGS: minimum number of participants per triplet, which selects the triplets that the dataset repeats
    min_levels: int = 2,   # Levels: minimum number of participants per triplet
    prior: float = 1.,     # Dirichlet pseudo-count per choice for the lower bound
):
    "Inter-participant noise ceiling of the THINGS and Levels odd-one-out data, written to data/evals/o1o_noise_ceiling.csv"
    t = pd.read_csv("data/external/THINGS_triplets.csv", sep="\t", usecols=["subject_id", "image1", "image2", "image3", "choice"])
    im = t[["image1", "image2", "image3"]].values.astype(np.int64)
    s = np.sort(im, 1)
    t = pd.DataFrame({"participant": t.subject_id, "triplet": s[:, 0] * 10**8 + s[:, 1] * 10**4 + s[:, 2], "chosen": im[np.arange(len(t)), t.choice.values - 1]})
    rows = [{"dataset": "things", "subset": "all", **ceiling(t, min_things, prior)}]

    with open("data/external/levels.pkl", "rb") as f: levels = pickle.load(f)
    l = pd.DataFrame([(pid, tuple(sorted([x["image1Path"], x["image2Path"], x["image3Path"]])), x["selected_image"], x["triplet_type"])
                      for pid, trials in levels.items() for x in trials if x.get("exp_trial_type") == "exp_trial"],
                     columns=["participant", "triplet", "chosen", "subset"])
    rows += [{"dataset": "levels", "subset": tt, **ceiling(l[l.subset == tt], min_levels, prior)} for tt in ["within_class", "between_class", "class_border"]]

    pd.DataFrame(rows).to_csv("data/evals/o1o_noise_ceiling.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
