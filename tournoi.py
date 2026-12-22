"""Tournoi de 100 robots de trading. SIMULATION : aucun courtier, aucun ordre réel.

    python tournoi.py donnees     télécharge les cours, scelle ceux du test final
    python tournoi.py recherche   entraînement (réglages) + validation (champion désigné)
    python tournoi.py final       ouvre le test final, UNE seule fois
    python tournoi.py tableau     fabrique tableau_de_bord.html
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # on parallélise par robot, pas dans numpy
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pandas as pd

from robots import ETF, ROBOTS, tirages

ICI = Path(__file__).parent
DONNEES, SORTIE = ICI / "donnees", ICI / "resultats"
PERIODES = {"entrainement": ("2007-01-01", "2015-12-31"),
            "validation": ("2016-01-01", "2020-12-31"),
            "test": ("2021-01-01", "2026-12-18")}
FIN_RECHERCHE = PERIODES["validation"][1]

# Coûts par euro échangé, dans chaque sens (hypothèses prudentes pour un particulier)
COMMISSION = 0.0001                                   # 1 point de base
DEMI_ECART = np.array([0.5, 0.5, 1, 1, 1.5, 1, 1, 1, 1, 1] + [1.5] * 6) / 1e4
GLISSEMENT = 0.05                                     # 5 % de la volatilité quotidienne récente
EMPRUNT = 0.005 / 252                                 # location des titres vendus à découvert
NB_SINGES, NB_BOOT, BLOC = 2000, 2000, 10


# ---------- données ----------
def telecharger():
    import requests
    cours = {}
    for s in ETF + ["^VIX", "^IRX"]:
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{s}", timeout=30,
                         headers={"User-Agent": "Mozilla/5.0"},
                         params={"period1": 1104537600, "period2": 1797811200, "interval": "1d"})
        r.raise_for_status()
        x = r.json()["chart"]["result"][0]
        jours = pd.to_datetime(x["timestamp"], unit="s", utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d")
        ind = x["indicators"]
        v = ind["adjclose"][0]["adjclose"] if "adjclose" in ind else ind["quote"][0]["close"]
        cours[s] = pd.Series(v, jours).groupby(level=0).last()
    t = pd.DataFrame(cours).sort_index()
    t = t[t["SPY"].notna()]
    t[["^VIX", "^IRX"]] = t[["^VIX", "^IRX"]].ffill()
    t = t.loc[:PERIODES["test"][1]]
    if t.isna().any().any():
        raise SystemExit(f"Cours manquants :\n{t.isna().sum()[lambda s: s > 0]}")
    DONNEES.mkdir(exist_ok=True)
    t.loc[:FIN_RECHERCHE].to_csv(DONNEES / "recherche.csv", index_label="date")
    t.loc[FIN_RECHERCHE:].to_csv(DONNEES / "test_scelle.csv", index_label="date")
    print(len(t), "jours,", t.index[0], "->", t.index[-1])


def preparer(t):
    C = t[ETF]
    rf = (t["^IRX"].clip(lower=0) / 100 / 252).shift().bfill()   # taux de la veille
    return SimpleNamespace(C=C, R=C.pct_change().fillna(0.0), vix=t["^VIX"], rf=rf)


def charger(avec_test=False):
    lire = lambda n: pd.read_csv(DONNEES / n, index_col="date", parse_dates=True)
    t = lire("recherche.csv")
    return preparer(pd.concat([t, lire("test_scelle.csv")]) if avec_test else t)


# ---------- moteur ----------
def simuler(cibles, d, periode):
    """cibles : (jours, robots, ETF). Décision à la clôture t, exécution à la clôture t+1,
    premier gain en t+2. Rend rendements nets, coûts (jours, robots), poids moyens, contributions."""
    idx = d.C.index
    a, b = idx.searchsorted(pd.Timestamp(periode[0])), idx.searchsorted(pd.Timestamp(periode[1]), "right")
    R, rf = d.R.to_numpy(), d.rf.to_numpy()
    glis = GLISSEMENT * d.R.rolling(21).std().bfill().to_numpy()
    nb = cibles.shape[1]
    h = np.zeros((nb, len(ETF)))
    net, cout = np.zeros((b - a, nb)), np.zeros((b - a, nb))
    expo, contrib = np.zeros_like(h), np.zeros_like(h)

    # Départ : chaque robot reprend sa dernière décision connue, exécutée à la clôture a-1.
    vise = np.zeros_like(h)
    for k in range(nb):
        ok = np.flatnonzero(~np.isnan(cibles[:a - 1, k, 0]))
        if len(ok):
            vise[k] = cibles[ok[-1], k]
    dette = np.abs(vise) @ (COMMISSION + DEMI_ECART + glis[a - 2])
    h = vise
    for i, t in enumerate(range(a, b)):
        gain = h * R[t]
        expo += h
        contrib += gain
        r = gain.sum(1) + (1 - h.sum(1)) * rf[t] - np.clip(-h, 0, None).sum(1) * EMPRUNT
        h = h * (1 + R[t]) / (1 + r)[:, None]
        cible = cibles[t - 1]
        agir = ~np.isnan(cible[:, 0])
        nouveau = np.where(agir[:, None], cible, h)
        c = np.abs(nouveau - h) @ (COMMISSION + DEMI_ECART + glis[t - 1])   # vol connue la veille
        h = nouveau
        total = c + (dette if i == 0 else 0)
        cout[i], net[i] = total, (1 + r) * (1 - total) - 1
    return SimpleNamespace(net=net, cout=cout, expo=expo / (b - a), contrib=contrib,
                           dates=idx[a:b], rf=rf[a:b])


def sharpe(net, rf):
    x = net - rf[:, None]
    s = x.std(0, ddof=1)
    return np.where(s > 1e-9, x.mean(0) / np.where(s > 1e-9, s, 1) * 252 ** 0.5, 0.0)


def mesurer(s):
    """Rendement annuel, Sharpe, perte maximale, stabilité, puis classement par rang moyen."""
    v = np.vstack([np.ones(s.net.shape[1]), np.cumprod(1 + s.net, 0)])
    cash = np.concatenate([[1], np.cumprod(1 + s.rf)])[:, None]
    ex = np.log(v / cash)
    m = pd.DataFrame({
        "rendement": v[-1] ** (252 / len(s.net)) - 1,
        "sharpe": sharpe(s.net, s.rf),
        "perte_max": (v / np.maximum.accumulate(v) - 1).min(0),
        "stabilite": (ex[126:] - ex[:-126] > 0).mean(0),     # part des semestres battant le cash
        "cout_an": s.cout.mean(0) * 252})
    m["score"] = m[["rendement", "sharpe", "perte_max", "stabilite"]].rank(ascending=False).mean(axis=1)
    m["rang"] = m.sort_values(["score", "sharpe"], ascending=[True, False]).assign(r=range(1, len(m) + 1)).r
    return m


def singes(d, periode):
    """2000 robots aléatoires, mêmes règles et mêmes coûts que la famille Hasard."""
    T, morceaux = len(d.C), []
    for g in range(0, NB_SINGES, 250):
        w = np.stack([tirages(T, 10_000 + g + i) for i in range(250)], axis=1)
        morceaux.append(simuler(w, d, periode).net)
    return np.concatenate(morceaux, axis=1)


# ---------- statistiques contre la chance ----------
def bootstrap(net, repere, rf, graine=0):
    """Bootstrap stationnaire (blocs de 10 jours en moyenne) des écarts de Sharpe au repère.
    p : chaque robot jugé seul. p_corrige : comparé au MEILLEUR écart de tous les robots
    sous l'hypothèse nulle (White / Romano-Wolf), ce qui corrige le biais de sélection."""
    rng = np.random.default_rng(graine)
    X = np.column_stack([net, repere]) - rf[:, None]
    T = len(X)
    ecart = lambda Z: (lambda s: s[:-1] - s[-1])(Z.mean(0) / np.maximum(Z.std(0, ddof=1), 1e-9) * 252 ** 0.5)
    obs = ecart(X)
    nul = np.empty((NB_BOOT, len(obs)))
    for b in range(NB_BOOT):
        saut = rng.random(T) < 1 / BLOC
        saut[0] = True
        debut = np.flatnonzero(saut)
        bloc = np.cumsum(saut) - 1
        i = (rng.integers(0, T, len(debut))[bloc] + np.arange(T) - debut[bloc]) % T
        nul[b] = ecart(X[i]) - obs
    se = np.maximum(nul.std(0), 1e-3)                 # studentisé : les robots n'ont pas la même précision
    maxi = (nul / se).max(1)
    p = (1 + (nul >= obs).sum(0)) / (NB_BOOT + 1)
    pc = (1 + (maxi[:, None] >= obs / se).sum(0)) / (NB_BOOT + 1)
    return obs, p, pc


def sharpe_deflate(x, essais, var_sharpe):
    """Bailey & López de Prado : probabilité que le vrai Sharpe dépasse celui que le
    meilleur de `essais` robots nuls aurait obtenu par chance. x : rendements - cash."""
    nd, g = NormalDist(), 0.5772156649
    sr = x.mean() / x.std(ddof=1)
    seuil = var_sharpe ** 0.5 * ((1 - g) * nd.inv_cdf(1 - 1 / essais) + g * nd.inv_cdf(1 - 1 / (essais * np.e)))
    z = (x - x.mean()) / x.std()
    den = 1 - (z ** 3).mean() * sr + ((z ** 4).mean() - 1) / 4 * sr ** 2
    return nd.cdf((sr - seuil) * ((len(x) - 1) / den) ** 0.5), seuil * 252 ** 0.5


def juger(s, meute, spy):
    """Tout ce qui compare les 100 robots au hasard et au marché, sur une période."""
    moyenne = meute.mean(1)                           # portefeuille du « singe moyen »
    sh, shm = sharpe(s.net, s.rf), sharpe(meute, s.rf)
    ec, p, pc = bootstrap(s.net, moyenne, s.rf)
    _, ps, pcs = bootstrap(s.net, spy, s.rf, 1)
    t = pd.DataFrame({"ecart_singe": ec, "p_singe": p, "p_singe_corrige": pc,
                      "p_spy": ps, "p_spy_corrige": pcs,
                      "centile_singes": [(shm < x).mean() for x in sh]})
    rng = np.random.default_rng(3)
    maxi = rng.choice(shm, (5000, 100)).max(1)
    x = spy - s.rf
    t["beta"] = [np.cov(s.net[:, k] - s.rf, x)[0, 1] / x.var(ddof=1) for k in range(s.net.shape[1])]
    infos = {"sharpe_singes": np.round(shm, 3).tolist(), "sharpe_singe_moyen": float(sharpe(moyenne[:, None], s.rf)[0]),
             "max_de_100_singes": [float(np.quantile(maxi, q)) for q in (0.05, 0.5, 0.95)],
             "p_meilleur_vs_max_singes": float((maxi >= sh.max()).mean())}
    return t, infos


# ---------- étapes ----------
charger_une_fois = lru_cache(charger)


def decider(k, i, avec_test=False):
    """Décisions du robot k avec son i-ème réglage (exécuté dans un processus à part)."""
    _, _, f, grille = ROBOTS[k]
    return f(charger_une_fois(avec_test), grille[i]).to_numpy(float)


def en_parallele(fonction, *arguments):
    with ProcessPoolExecutor(6) as e:
        return list(e.map(fonction, *arguments))


def tenseur(reglages, avec_test=False):
    return np.stack(en_parallele(decider, range(len(ROBOTS)), reglages, [avec_test] * len(ROBOTS)), axis=1)


def empreinte():
    x = b"".join((ICI / f).read_bytes().replace(b"\r\n", b"\n") for f in ("robots.py", "tournoi.py"))
    return hashlib.sha256(x + (DONNEES / "recherche.csv").read_bytes()).hexdigest()


def courbes(s, meute):
    """Capital hebdomadaire pour le tableau de bord."""
    cap = lambda n: np.vstack([np.ones(n.shape[1]), np.cumprod(1 + n, 0)])
    i = np.unique(np.r_[0:len(s.net) + 1:5, len(s.net)])
    veille = s.dates[0] - pd.offsets.BDay(1)
    return {"dates": [str((veille if k == 0 else s.dates[k - 1]).date()) for k in i],
            "capital": np.round(cap(s.net)[i].T, 4).tolist(),
            "bande": np.round(np.quantile(cap(meute)[i], [0.05, 0.5, 0.95], axis=1), 4).tolist()}


def evaluer(d, cibles, nom):
    s = simuler(cibles, d, PERIODES[nom])
    m = mesurer(s)
    meute = singes(d, PERIODES[nom])
    k = [r[0] for r in ROBOTS].index("Garder SPY (actions USA)")
    t, infos = juger(s, meute, s.net[:, k])
    m = pd.concat([m, t], axis=1)
    m.insert(0, "famille", [r[1] for r in ROBOTS])
    m.insert(0, "robot", [r[0] for r in ROBOTS])
    m["exposition"] = np.abs(s.expo).sum(1)
    m["poids"] = [{e: round(float(w), 3) for e, w in zip(ETF, l) if abs(w) > 0.005} for l in s.expo]
    m["contrib"] = [{e: round(float(w), 3) for e, w in zip(ETF, l) if abs(w) > 0.005} for l in s.contrib]
    return s, m, {"periode": PERIODES[nom], "robots": m.to_dict("records"), "stats": infos, "courbes": courbes(s, meute)}


def recherche():
    d = charger()
    assert d.C.index[-1] <= pd.Timestamp(FIN_RECHERCHE)
    choix, essais, sharpes_val = [], 0, []
    paires = [(k, i) for k, r in enumerate(ROBOTS) for i in range(len(r[3]))]
    toutes = dict(zip(paires, en_parallele(decider, *zip(*paires))))
    for k, (_, _, _, grille) in enumerate(ROBOTS):
        w = np.stack([toutes[k, i] for i in range(len(grille))], axis=1)
        e = simuler(w, d, PERIODES["entrainement"])
        choix.append(int(np.argmax(sharpe(e.net, e.rf))))   # réglage choisi sur l'entraînement seul
        v = simuler(w, d, PERIODES["validation"])
        sharpes_val += sharpe(v.net, v.rf).tolist()
        essais += len(grille)
    cibles = np.stack([toutes[k, i] for k, i in enumerate(choix)], axis=1)
    SORTIE.mkdir(exist_ok=True)
    res = {}
    for nom in ("entrainement", "validation"):
        s, m, res[nom] = evaluer(d, cibles, nom)
    champion = int(m["rang"].argmin())
    dsr, seuil = sharpe_deflate(s.net[:, champion] - s.rf, essais, np.var(sharpes_val) / 252)
    res["selection"] = {"reglages": choix, "reglages_lisibles": [str(r[3][i]) for r, i in zip(ROBOTS, choix)],
                        "champion": champion, "essais": essais, "sharpe_deflate": dsr, "sharpe_seuil_chance": seuil,
                        "empreinte": empreinte()}
    (SORTIE / "recherche.json").write_text(json.dumps(res), encoding="utf-8")
    np.save(SORTIE / "cibles_recherche.npy", cibles)
    print(m.sort_values("rang").head(12)[["robot", "famille", "rendement", "sharpe", "perte_max", "stabilite", "p_singe", "p_singe_corrige"]].round(3).to_string())
    print("essais", essais, "| champion", ROBOTS[champion][0], "| Sharpe déflaté", round(dsr, 3), "| seuil", round(seuil, 2))


def final():
    but = SORTIE / "final.json"
    if but.exists():
        raise SystemExit("REFUSÉ : le test final a déjà été utilisé. Le rejouer après avoir changé quelque chose le rendrait invalide.")
    sel = json.loads((SORTIE / "recherche.json").read_text(encoding="utf-8"))["selection"]
    if sel["empreinte"] != empreinte():
        raise SystemExit("REFUSÉ : le code ou les données ont changé depuis la recherche. Relancez « recherche ».")
    d = charger(avec_test=True)
    cibles = tenseur(sel["reglages"], avec_test=True)
    avant = np.load(SORTIE / "cibles_recherche.npy")
    # Ajouter le futur ne doit changer AUCUNE décision passée.
    if not np.allclose(cibles[:len(avant)], avant, equal_nan=True, atol=1e-9):
        raise SystemExit("REFUSÉ : un robot a changé une décision passée en voyant le futur.")
    _, m, res = evaluer(d, cibles, "test")
    but.write_text(json.dumps(res), encoding="utf-8")
    print(m.sort_values("rang").head(12)[["robot", "famille", "rendement", "sharpe", "perte_max", "stabilite", "p_singe", "p_singe_corrige"]].round(3).to_string())


def tableau():
    r = json.loads((SORTIE / "recherche.json").read_text(encoding="utf-8"))
    r["test"] = json.loads((SORTIE / "final.json").read_text(encoding="utf-8"))
    page = (ICI / "modele_tableau.html").read_text(encoding="utf-8")
    (ICI / "tableau_de_bord.html").write_text(page.replace("/*DONNEES*/null", json.dumps(r, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    etapes = {"donnees": telecharger, "recherche": recherche, "final": final, "tableau": tableau}
    if len(sys.argv) != 2 or sys.argv[1] not in etapes:
        raise SystemExit(__doc__)
    etapes[sys.argv[1]]()
