import warnings; warnings.filterwarnings("ignore")
import numpy as np
from model_ensemble_apostila import UncertaintyClassifier, get_training_data

def H(p): return -np.sum(p*np.log(p+1e-12), axis=-1)

X, y = get_training_data()
clf = UncertaintyClassifier(n_models=5, entropy_threshold=0.45)
clf.fit(X, y)

cenarios = {
    "1 - Cliente Padrão (in-distribution)": [[0.1, 0.2]],
    "2 - Cliente Fronteira (aleatória)":    [[0.5, 0.25]],
    "3 - Cliente Anômalo (OOD / epistêmica)": [[8.5, -6.0]],
}
for nome, x in cenarios.items():
    x = np.array(x)
    ps = np.array([m.predict_proba(x) for m in clf.models])   # (M,1,2)
    mp = ps.mean(0)[0]
    total = H(mp)                      # entropia total
    aleat = H(ps[:, 0, :]).mean()      # média das entropias (aleatória)
    epist = total - aleat              # BALD (epistêmica)
    var = np.mean(np.var(ps[:, 0, :], axis=0))
    r = clf.predict_with_uncertainty(x)
    print(nome)
    print("  probs por modelo (classe 1):", np.round(ps[:,0,1],2))
    print(f"  média [{mp[0]:.2f},{mp[1]:.2f}] | H total={total:.4f} | aleatória={aleat:.4f} | BALD={epist:.4f} | variância={var:.4f}")
    print("  ação:", "REVISÃO HUMANA" if r['abstain'][0] else "AUTOMÁTICA")
