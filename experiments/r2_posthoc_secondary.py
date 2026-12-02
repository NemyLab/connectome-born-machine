"""Post hoc (not in the plan): on the data with the global signal kept, the prespecified Boltzmann-learning
settings (tuned on the pilot data without global signal) did not converge. Refit from a pseudo-likelihood
start with a lower rate, more iterations and more Gibbs sweeps per step."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd
from r2_common import *

tr = targets(data.TRAIN, False); te = targets(data.TEST, False)
m, C = tr["mean"], tr["corr"]; X = tr["spins"].reshape(-1, n)
rng = np.random.default_rng(0); t0 = time.time()
h0, J0 = bl.fit_ising_pl(X, steps=2000, seed=0)
h, J, _ = bl.fit_ising_boltzmann(m, C, init=(h0, J0), iters=3000, chains=4000, sweeps=5, lr=0.005, verbose=True)
st = X[rng.choice(len(X), 20000, replace=False)].astype(np.int8)
st = bl.sample_ising(h, J, st, n_sweeps=1000, seed=2); out = [st.copy()]
for k in range(19):
    st = bl.sample_ising(h, J, st, n_sweeps=20, seed=3 + k); out.append(st.copy())
pred = from_samples(np.concatenate(out))
r = dict(family="classical", model="Ising, all pairs (post hoc refit)", **{f"test_{k}": v for k, v in score(*pred, te).items()},
         train_pair_rmse=rmse(pred[1][iu], C[iu]), seconds=round(time.time() - t0))
print(r); pd.DataFrame([r]).to_csv(ROOT / "results/round2/secondary_posthoc.csv", index=False)
