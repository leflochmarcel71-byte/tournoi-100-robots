"""Les 100 robots : 10 familles de 10.

Un robot = (nom, famille, fonction, grille de réglages). fonction(d, reglage) rend un
DataFrame dates x ETF de poids visés, décidés à la CLÔTURE du jour, avec les données
connues ce jour-là. Une ligne NaN veut dire « ne rien faire ». Jamais de levier :
la somme des |poids| reste <= 1. Le reste dort en cash rémunéré.
"""
import numpy as np
import pandas as pd

ETF = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "GLD",
       "XLE", "XLF", "XLK", "XLV", "XLP", "XLU"]
N = len(ETF)
SECTEURS = ["XLE", "XLF", "XLK", "XLV", "XLP", "XLU"]


# ---------- outils ----------
def poids(d, **colonnes):
    w = pd.DataFrame(0.0, d.C.index, ETF)
    for k, v in colonnes.items():
        w[k] = v
    return w.astype(float)


def si_change(w):
    """Ne traite que les jours où la cible change."""
    return w.where((w != w.shift()).any(axis=1))


def hebdo(w):
    return w.where(pd.Series(np.arange(len(w)) % 5 == 0, w.index))


def mensuel(w, tous=1):
    """Premier jour de bourse du mois (détecté avec le passé seulement)."""
    m = pd.Series(w.index.year * 12 + w.index.month, w.index)
    return w.where((m != m.shift()) & (m % tous == 0))


def etat(entree, sortie):
    s = pd.DataFrame(np.nan, entree.index, entree.columns)
    return s.mask(sortie, 0.0).mask(entree, 1.0).ffill().fillna(0.0)


def meilleurs(score, k, seuil=None):
    """Poids 1/k sur les k meilleurs scores (et au-dessus du seuil s'il existe)."""
    w = (score.rank(axis=1, ascending=False, method="first") <= k).astype(float) / k
    if seuil is not None:
        w = w.where(score.gt(seuil, axis=0), 0.0)
    return w.reindex(columns=ETF, fill_value=0.0)


def rsi(C, n):
    x = C.diff()
    h = x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    b = (-x).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * h / (h + b)


def zscore(x, n):
    return (x - x.rolling(n).mean()) / x.rolling(n).std()


def vol(d, n):
    return d.R.rolling(n).std() * 252 ** 0.5


def sur(d, w, actifs):
    """Transforme des états 0/1 en poids égaux sur les actifs choisis."""
    return si_change((w[actifs] / len(actifs)).reindex(columns=ETF, fill_value=0.0))


# ---------- 1. tendance ----------
def t_moyenne(actifs):
    return lambda d, n: sur(d, (d.C > d.C.rolling(n).mean()).astype(float), actifs)


def t_croise(actifs):
    return lambda d, p: sur(d, (d.C.rolling(p[0]).mean() > d.C.rolling(p[1]).mean()).astype(float), actifs)


def t_cassure(actifs):
    return lambda d, n: sur(d, etat(d.C >= d.C.rolling(n).max(), d.C <= d.C.rolling(n // 2).min()), actifs)


def t_macd(d, p):
    m = d.C.ewm(span=p[0], adjust=False).mean() - d.C.ewm(span=p[1], adjust=False).mean()
    return sur(d, (m > m.ewm(span=p[2], adjust=False).mean()).astype(float), ["SPY"])


def t_pente(d, n):
    e = d.C.ewm(span=n, adjust=False).mean()
    return sur(d, (e > e.shift(10)).astype(float), ETF)


def t_refuge(d, n):
    s = (d.C.SPY > d.C.SPY.rolling(n).mean()).astype(float)
    return si_change(poids(d, SPY=s, TLT=1 - s))


# ---------- 2. retour à la moyenne ----------
def r_rsi(actifs, filtre=False):
    def f(d, seuil):
        r = rsi(d.C, 2)
        achat = r < seuil
        if filtre:
            achat &= d.C > d.C.rolling(200).mean()
        return sur(d, etat(achat, r > 60), actifs)
    return f


def r_bandes(actifs):
    def f(d, n):
        z = zscore(d.C, n)
        return sur(d, etat(z < -2, z > 0), actifs)
    return f


def r_baisses(d, n):
    return sur(d, etat((d.R < 0).rolling(n).sum() == n, d.R > 0), ["SPY"])


def r_perdants(actifs, k):
    return lambda d, n: hebdo(meilleurs(-d.C[actifs].pct_change(n), k))


# ---------- 3. momentum ----------
def m_top(actifs, k):
    return lambda d, n: mensuel(meilleurs(d.C[actifs].pct_change(n), k))


def m_double(d, n):
    g = d.C[["SPY", "EFA"]].pct_change(n)
    w = meilleurs(g, 1, (1 + d.rf).rolling(n).apply(np.prod, raw=True) - 1)
    w["IEF"] = 1 - w.sum(axis=1)
    return mensuel(w)


def m_saut(d, n):
    return mensuel(meilleurs(d.C.shift(21) / d.C.shift(n) - 1, 3))


def m_absolu(d, n):
    return mensuel((d.C.pct_change(n) > 0) / N)


def m_ajuste(d, n):
    return mensuel(meilleurs(d.C.pct_change(n) / vol(d, n), 3))


def m_accelere(d, k):
    return mensuel(meilleurs(sum(d.C.pct_change(n) for n in (21, 63, 126)), k, 0 * d.rf))


# ---------- 4. volatilité ----------
def v_cible(actifs):
    def f(d, cible):
        v = d.R[actifs].mean(axis=1).rolling(21).std() * 252 ** 0.5
        x = (cible / v).clip(upper=1).fillna(0) / len(actifs)
        return hebdo(poids(d, **{a: x for a in actifs}))
    return f


def v_calmes(d, k):
    return mensuel(meilleurs(-vol(d, 63), k))


def v_secteurs(d, n):
    return mensuel(meilleurs(-vol(d, n)[SECTEURS], 2))


def v_vix_bas(d, s):
    return si_change(poids(d, SPY=(d.vix < s).astype(float)))


def v_vix_baisse(d, n):
    return si_change(poids(d, SPY=(d.vix < d.vix.rolling(n).mean()).astype(float)))


def v_regime(d, p):
    v = d.R.SPY
    return si_change(poids(d, SPY=(v.rolling(p[0]).std() < v.rolling(p[1]).std()).astype(float)))


def v_panique(d, s):
    e = etat((d.vix > s * d.vix.rolling(63).mean()).to_frame("SPY"), (d.vix < d.vix.rolling(63).mean()).to_frame("SPY"))
    return si_change(poids(d, SPY=e.SPY))


def v_refuge(d, s):
    x = (d.vix < s).astype(float)
    return si_change(poids(d, SPY=x, IEF=1 - x))


# ---------- 5. paires (achat de l'un, vente de l'autre) ----------
def p_paire(a, b):
    def f(d, n):
        z = zscore(np.log(d.C[a] / d.C[b]), n).to_frame("z")
        pos = (etat(z < -2, z > 0) - etat(z > 2, z < 0)).z
        return si_change(poids(d, **{a: pos / 2, b: -pos / 2}))
    return f


# ---------- 6. saisonnalité (calendrier civil, connu d'avance) ----------
def jour_vise(d):
    """Un ordre décidé en t est exécuté en t+1 et rapporte en t+2 : on vise cette date."""
    return pd.Series(d.C.index + pd.offsets.BDay(2), d.C.index)


def rang_mois(j):
    """(n-ième jour ouvré du mois, jours ouvrés restants)"""
    m = j.dt.to_period("M")
    deb, fin = m.dt.start_time.values.astype("datetime64[D]"), (m + 1).dt.start_time.values.astype("datetime64[D]")
    x = j.values.astype("datetime64[D]")
    return np.busday_count(deb, x) + 1, np.busday_count(x, fin)


def s_mois(mois, refuge=None):
    def f(d, _):
        x = jour_vise(d).dt.month.isin(mois).astype(float)
        w = poids(d, SPY=x)
        if refuge:
            w[refuge] = 1 - x
        return si_change(w)
    return f


def s_fin_mois(d, p):
    n, reste = rang_mois(jour_vise(d))
    return si_change(poids(d, SPY=((n <= p[1]) | (reste <= p[0])).astype(float)))


def s_milieu(d, p):
    n, _ = rang_mois(jour_vise(d))
    return si_change(poids(d, SPY=((n >= p[0]) & (n <= p[1])).astype(float)))


def s_sans_jour(d, jour):
    return si_change(poids(d, SPY=(jour_vise(d).dt.dayofweek != jour).astype(float)))


def s_jours_appris(d, k):
    """Garde les k jours de semaine les meilleurs jusqu'ici."""
    j, moy = d.C.index.dayofweek, {}
    for i in range(5):
        x = d.R.SPY.where(j == i)
        moy[i] = x.expanding(20).mean()
    r = pd.DataFrame(moy).rank(axis=1, ascending=False)
    choisi = r.to_numpy()[np.arange(len(r)), jour_vise(d).dt.dayofweek.to_numpy()] <= k
    return si_change(poids(d, SPY=choisi.astype(float)))


def s_meme_mois(d, k):
    """Les k ETF les meilleurs, les années passées, pendant le mois visé."""
    mois_vise = jour_vise(d).dt.month
    score = pd.DataFrame(np.nan, d.C.index, ETF)
    for m in range(1, 13):
        moy = d.R.where(d.C.index.to_series().dt.month == m).expanding(15).mean()
        score = score.mask(mois_vise == m, moy)
    return si_change(meilleurs(score, k)).where(score.notna().all(axis=1))


def s_trimestre(d, n):
    j = jour_vise(d)
    _, reste = rang_mois(j)
    return si_change(poids(d, SPY=(~((j.dt.month % 3 == 0) & (reste <= n))).astype(float)))


# ---------- 7. apprentissage automatique (numpy pur) ----------
def variables(d):
    C = d.C
    f = [C.pct_change(n) for n in (1, 5, 21, 63, 126)]
    f += [vol(d, 21), rsi(C, 14) / 100, C / C.rolling(200).mean() - 1, zscore(C, 20)]
    f += [pd.DataFrame({e: d.vix / 100 for e in ETF})]
    return np.stack([x.to_numpy() for x in f], axis=2)


def apprenti(modele, fenetre=None):
    """Chaque semaine : prévoir le rendement à 5 jours, garder les 3 meilleurs s'il est > 0.
    Réentraîné une fois par an, uniquement sur des résultats déjà connus."""
    def f(d, reglage):
        X, C, T = variables(d), d.C.to_numpy(), len(d.C)
        y = np.full((T, N), np.nan)
        y[:-6] = C[6:] / C[1:-5] - 1          # exécution en t+1, sortie en t+6
        dates = np.arange(200, T, 5)
        w, predire = np.full((T, N), np.nan), None
        for i, t in enumerate(dates):
            if i >= 40 and (i - 40) % 52 == 0:
                s = dates[dates + 6 <= t]     # embargo : étiquette entièrement passée
                s = s[-fenetre:] if fenetre else s
                A, b = X[s].reshape(-1, X.shape[2]), y[s].ravel()
                mu, sd = A.mean(0), A.std(0) + 1e-9
                g = modele((A - mu) / sd, b, reglage)
                predire = lambda Z, g=g, mu=mu, sd=sd: g(np.clip((Z - mu) / sd, -5, 5))
            if predire:
                p = predire(X[t])
                w[t] = 0
                top = np.argsort(-p, kind="stable")[:3]
                w[t, top[p[top] > 0]] = 1 / 3
        return pd.DataFrame(w, d.C.index, ETF)
    return f


def ridge(A, b, lam):
    m = b.mean()
    c = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (b - m))
    return lambda Z: Z @ c + m


def logistique(A, b, lam):
    c, m = np.zeros(A.shape[1]), 0.0
    for _ in range(200):
        e = 1 / (1 + np.exp(-(A @ c + m))) - (b > 0)
        c -= 0.5 * (A.T @ e / len(b) + lam * c)
        m -= 0.5 * e.mean()
    return lambda Z: Z @ c + m


def voisins(A, b, k):
    carre = (A ** 2).sum(1)

    def g(Z):
        dist = carre - 2 * Z @ A.T            # distance au carré, à une constante près par ligne
        return b[np.argpartition(dist, k, axis=1)[:, :k]].mean(1)
    return g


def bayes(A, b, lissage):
    c = b > 0
    m1, m0, s1, s0 = A[c].mean(0), A[~c].mean(0), A[c].var(0) + lissage, A[~c].var(0) + lissage
    return lambda Z: (((Z - m0) ** 2 / s0 - (Z - m1) ** 2 / s1 + np.log(s0 / s1)).sum(1) / 2
                      + np.log(c.mean() / (1 - c.mean())))


def arbre(A, b, prof, rng=None):
    """Arbre de régression ; coupures testées aux déciles."""
    if prof == 0 or len(b) < 200:
        m = b.mean()
        return lambda Z: np.full(len(Z), m)
    cols = range(A.shape[1]) if rng is None else rng.choice(A.shape[1], 4, replace=False)
    mieux = (-1, 0, 0.0)
    for j in cols:
        for q in np.quantile(A[:, j], np.arange(0.1, 1, 0.1)):
            g = A[:, j] <= q
            n = g.sum()
            if 50 < n < len(b) - 50:
                gain = n * (len(b) - n) * (b[g].mean() - b[~g].mean()) ** 2
                if gain > mieux[0]:
                    mieux = (gain, j, q)
    if mieux[0] < 0:
        return arbre(A, b, 0)
    _, j, q = mieux
    g = A[:, j] <= q
    ga, dr = arbre(A[g], b[g], prof - 1, rng), arbre(A[~g], b[~g], prof - 1, rng)
    return lambda Z: np.where(Z[:, j] <= q, ga(Z), dr(Z))


def boosting(A, b, n):
    arbres, reste = [], b.copy()
    for _ in range(n):
        h = arbre(A, reste, 1)
        reste = reste - 0.1 * h(A)
        arbres.append(h)
    return lambda Z: 0.1 * sum(h(Z) for h in arbres)


def foret(A, b, prof):
    rng = np.random.default_rng(0)
    arbres = []
    for _ in range(20):
        i = rng.integers(0, len(b), len(b))
        arbres.append(arbre(A[i], b[i], prof, rng))
    return lambda Z: sum(h(Z) for h in arbres) / 20


def fourier(A, b, lam):
    rng = np.random.default_rng(1)
    P, ph = rng.normal(0, 0.3, (A.shape[1], 100)), rng.uniform(0, 2 * np.pi, 100)
    g = ridge(np.cos(A @ P + ph), b, lam)
    return lambda Z: g(np.cos(Z @ P + ph))


def neurones(A, b, h):
    rng = np.random.default_rng(2)
    W, v = rng.normal(0, 0.3, (A.shape[1], h)), np.zeros(h)
    m, s = b.mean(), b.std()
    y = (b - m) / s
    for _ in range(300):
        H = np.tanh(A @ W)
        e = H @ v - y
        gv, gW = H.T @ e / len(y), A.T @ ((e[:, None] * v) * (1 - H ** 2)) / len(y)
        v, W = v - 0.1 * (gv + 0.01 * v), W - 0.1 * (gW + 0.01 * W)
    return lambda Z: np.tanh(Z @ W) @ v * s + m


def acp(A, b, k):
    V = np.linalg.eigh(A.T @ A)[1][:, -k:]
    g = ridge(A @ V, b, 1.0)
    return lambda Z: g(Z @ V)


def vote(A, b, k):
    gs = [ridge(A, b, 100), voisins(A, b, k), boosting(A, b, 20)]
    return lambda Z: sum(g(Z) for g in gs) / 3


# ---------- 8. allocation ----------
def a_fixe(**w):
    return lambda d, tous: mensuel(poids(d, **w), tous)


def a_inverse(puissance):
    def f(d, n):
        x = vol(d, n) ** -puissance
        return mensuel(x.div(x.sum(axis=1), axis=0))
    return f


def a_optimise(calcul):
    """Optimisation mensuelle sur covariance passée, rétrécie de 30 % vers la diagonale."""
    def f(d, n):
        R = d.R.to_numpy()
        w = mensuel(poids(d))
        for t in np.flatnonzero(w.notna().all(axis=1)):
            if t > n:
                r = R[t - n + 1:t + 1]
                S = np.cov(r.T)
                S = 0.7 * S + 0.3 * np.diag(np.diag(S))
                w.iloc[t] = calcul(S, r.mean(0))
        return w
    return f


def _projete(S, v):
    """x >= 0, somme 1, proportionnel à S^-1 v en retirant les poids négatifs."""
    x, ok = np.zeros(N), np.ones(N, bool)
    while ok.any():
        s = np.linalg.solve(S[np.ix_(ok, ok)], v[ok])
        if (s >= 0).all():
            x[ok] = s
            break
        ok[np.flatnonzero(ok)[s < 0]] = False
    return x / x.sum() if x.sum() > 0 else x


def min_variance(S, mu):
    return _projete(S, np.ones(N))


def max_diversification(S, mu):
    return _projete(S, np.sqrt(np.diag(S)))


def max_sharpe(S, mu):
    return _projete(S, np.maximum(mu, 0))


def parite_risque(S, mu):
    v = np.diag(S)
    x = 1 / np.sqrt(v)
    for _ in range(50):                       # descente cyclique : converge même si corrélations < 0
        for i in range(N):
            a = S[i] @ x - v[i] * x[i]
            x[i] = (-a + np.sqrt(a * a + 4 * v[i] / N)) / (2 * v[i])
    return x / x.sum()


# ---------- 9. hasard ----------
def tirages(T, graine):
    """Tous les 21 jours : 1 à 5 ETF au hasard, exposition de 50 à 100 %."""
    rng = np.random.default_rng(graine)
    w = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(0, T, 21):
        u = rng.random(N + 2)                 # nombre fixe de tirages par décision
        k = 1 + int(u[0] * 5)
        w[t] = 0
        w[t, np.argsort(u[2:])[:k]] = (0.5 + 0.5 * u[1]) / k
    return w


def hasard(graine):
    return lambda d, _: pd.DataFrame(tirages(len(d.C), graine), d.C.index, ETF).astype(float)


# ---------- 10. achat-conservation ----------
def garder(**w):
    """Achète une fois, ne touche plus à rien (le moteur achète au début de chaque période)."""
    def f(d, _):
        x = poids(d, **w)
        x.iloc[1:] = np.nan
        return x
    return f


SMA, UN = [100, 150, 200], [None]
M = [63, 126, 252]
EGAL = {e: 1 / N for e in ETF}

FAMILLES = {
    "Tendance": [
        ("SPY au-dessus de sa moyenne", t_moyenne(["SPY"]), SMA),
        ("QQQ au-dessus de sa moyenne", t_moyenne(["QQQ"]), SMA),
        ("16 ETF au-dessus de leur moyenne", t_moyenne(ETF), SMA),
        ("Croisement de moyennes SPY", t_croise(["SPY"]), [(20, 100), (50, 200), (20, 200)]),
        ("Croisement de moyennes 16 ETF", t_croise(ETF), [(20, 100), (50, 200), (20, 200)]),
        ("Cassure de plus haut SPY", t_cassure(["SPY"]), [20, 55, 100]),
        ("Cassure de plus haut 16 ETF", t_cassure(ETF), [20, 55, 100]),
        ("MACD SPY", t_macd, [(12, 26, 9), (20, 50, 10), (50, 100, 20)]),
        ("Pente de moyenne 16 ETF", t_pente, [50, 100, 200]),
        ("SPY ou obligations longues", t_refuge, SMA)],
    "Retour à la moyenne": [
        ("RSI 2 jours SPY", r_rsi(["SPY"]), [5, 10, 20]),
        ("RSI 2 jours QQQ", r_rsi(["QQQ"]), [5, 10, 20]),
        ("RSI 2 jours 16 ETF", r_rsi(ETF), [5, 10, 20]),
        ("RSI 2 jours SPY, filtre tendance", r_rsi(["SPY"], True), [5, 10, 20]),
        ("Bandes de Bollinger SPY", r_bandes(["SPY"]), [10, 20, 50]),
        ("Bandes de Bollinger 16 ETF", r_bandes(ETF), [10, 20, 50]),
        ("Après plusieurs baisses SPY", r_baisses, [2, 3, 4]),
        ("3 plus gros perdants", r_perdants(ETF, 3), [5, 10, 21]),
        ("5 plus gros perdants", r_perdants(ETF, 5), [5, 10, 21]),
        ("2 secteurs perdants", r_perdants(SECTEURS, 2), [5, 10, 21])],
    "Momentum": [
        ("Le meilleur ETF", m_top(ETF, 1), M),
        ("Les 3 meilleurs ETF", m_top(ETF, 3), M),
        ("Les 5 meilleurs ETF", m_top(ETF, 5), M),
        ("Le meilleur secteur", m_top(SECTEURS, 1), M),
        ("Les 2 meilleurs secteurs", m_top(SECTEURS, 2), M),
        ("Double momentum USA / monde", m_double, M),
        ("3 meilleurs sans le dernier mois", m_saut, [126, 189, 252]),
        ("Momentum absolu 16 ETF", m_absolu, M),
        ("Momentum ajusté du risque", m_ajuste, M),
        ("Momentum accéléré", m_accelere, [1, 3, 5])],
    "Volatilité": [
        ("Volatilité cible SPY", v_cible(["SPY"]), [0.08, 0.12, 0.16]),
        ("Volatilité cible QQQ", v_cible(["QQQ"]), [0.08, 0.12, 0.16]),
        ("Volatilité cible 16 ETF", v_cible(ETF), [0.06, 0.08, 0.12]),
        ("ETF les plus calmes", v_calmes, [3, 5, 8]),
        ("2 secteurs les plus calmes", v_secteurs, [21, 63, 126]),
        ("SPY si VIX bas", v_vix_bas, [18, 22, 28]),
        ("SPY si VIX en baisse", v_vix_baisse, [10, 21, 63]),
        ("SPY si marché qui se calme", v_regime, [(10, 63), (21, 63), (21, 126)]),
        ("Achat de panique", v_panique, [1.2, 1.4, 1.6]),
        ("SPY ou obligations selon VIX", v_refuge, [18, 22, 28])],
    "Paires": [(f"{a} contre {b}", p_paire(a, b), [20, 60, 120]) for a, b in [
        ("SPY", "QQQ"), ("SPY", "IWM"), ("SPY", "EFA"), ("EFA", "EEM"), ("TLT", "IEF"),
        ("LQD", "IEF"), ("XLP", "XLU"), ("XLV", "XLP"), ("XLF", "VNQ"), ("QQQ", "XLK")]],
    "Saisonnalité": [
        ("Vendre en mai", s_mois([11, 12, 1, 2, 3, 4]), UN),
        ("Vendre en mai, obligations l'été", s_mois([11, 12, 1, 2, 3, 4], "IEF"), UN),
        ("Tournant du mois", s_fin_mois, [(1, 3), (3, 3), (4, 5)]),
        ("Milieu du mois", s_milieu, [(8, 14), (9, 13), (6, 16)]),
        ("Sans septembre", s_mois([m for m in range(1, 13) if m != 9]), UN),
        ("Rallye de fin d'année", s_mois([10, 11, 12]), UN),
        ("Un jour de semaine évité", s_sans_jour, [0, 2, 4]),
        ("Jours de semaine appris", s_jours_appris, [2, 3, 4]),
        ("Meilleurs ETF du même mois", s_meme_mois, [1, 3, 5]),
        ("Évite la fin de trimestre", s_trimestre, [3, 5, 8])],
    "Apprentissage": [
        ("Régression ridge", apprenti(ridge), [1, 100, 10000]),
        ("Ridge sur 3 ans glissants", apprenti(ridge, 150), [1, 100, 10000]),
        ("Régression logistique", apprenti(logistique), [0.0, 0.01, 0.1]),
        ("Plus proches voisins", apprenti(voisins), [25, 100, 400]),
        ("Bayes naïf", apprenti(bayes), [0.0, 0.1, 1.0]),
        ("Boosting d'arbres", apprenti(boosting), [10, 30, 60]),
        ("Forêt aléatoire", apprenti(foret), [2, 3, 4]),
        ("Noyau de Fourier", apprenti(fourier), [1, 100, 1000]),
        ("Réseau de neurones", apprenti(neurones), [4, 8, 16]),
        ("ACP puis régression", apprenti(acp), [2, 4, 6])],
    "Allocation": [
        ("Équipondéré rééquilibré", a_fixe(**EGAL), [1, 3, 12]),
        ("60/40 rééquilibré", a_fixe(SPY=0.6, IEF=0.4), [1, 3, 12]),
        ("Portefeuille permanent", a_fixe(SPY=0.25, TLT=0.25, GLD=0.25), [1, 3, 12]),
        ("Toutes saisons", a_fixe(SPY=0.30, TLT=0.40, IEF=0.15, GLD=0.15), [1, 3, 12]),
        ("Inverse de la volatilité", a_inverse(1), [63, 126, 252]),
        ("Inverse de la variance", a_inverse(2), [63, 126, 252]),
        ("Variance minimale", a_optimise(min_variance), [63, 126, 252]),
        ("Parité de risque", a_optimise(parite_risque), [63, 126, 252]),
        ("Diversification maximale", a_optimise(max_diversification), [63, 126, 252]),
        ("Sharpe maximal passé", a_optimise(max_sharpe), [63, 126, 252])],
    "Hasard": [(f"Singe n° {i}", hasard(i), UN) for i in range(1, 11)],
    "Achat-conservation": [
        (n, garder(**w), UN) for n, w in [
            ("Garder SPY (actions USA)", {"SPY": 1}), ("Garder QQQ (Nasdaq)", {"QQQ": 1}),
            ("Garder IWM (petites USA)", {"IWM": 1}), ("Garder EFA (pays développés)", {"EFA": 1}),
            ("Garder EEM (émergents)", {"EEM": 1}), ("Garder VNQ (immobilier)", {"VNQ": 1}),
            ("Garder TLT (obligations longues)", {"TLT": 1}), ("Garder GLD (or)", {"GLD": 1}),
            ("Garder les 16 ETF", EGAL), ("Garder 60/40", {"SPY": 0.6, "IEF": 0.4})]],
}

ROBOTS = [(nom, fam, f, grille) for fam, liste in FAMILLES.items() for nom, f, grille in liste]
