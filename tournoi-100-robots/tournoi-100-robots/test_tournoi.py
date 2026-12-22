"""python -m unittest -v test_tournoi     (n'ouvre jamais les données du test final)"""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import tournoi as t
from robots import ETF, ROBOTS, poids


def marche(R, rf=0.0):
    """Petit marché artificiel à partir de rendements."""
    i = pd.bdate_range("2020-01-01", periods=len(R))
    R = pd.DataFrame(R, i, ETF)
    return SimpleNamespace(C=100 * (1 + R).cumprod(), R=R, vix=pd.Series(20.0, i), rf=pd.Series(rf, i))


def decisions_changees(f, g, d_complet, d_coupe):
    n = len(d_coupe.C)
    a, b = f(d_complet, g).to_numpy(float)[:n], f(d_coupe, g).to_numpy(float)
    return not np.allclose(a, b, equal_nan=True, atol=1e-9)


def coupes():
    brut = pd.read_csv(t.DONNEES / "recherche.csv", index_col="date", parse_dates=True)
    return [t.preparer(brut.iloc[:n]) for n in (1507, 2911)]


def voit_le_futur(k, i):
    nom, _, f, grille = ROBOTS[k]
    d = t.charger()
    return [f"{nom} {grille[i]}" for c in coupes() if decisions_changees(f, grille[i], d, c)]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = t.charger()

    def test_100_robots_10_familles(self):
        fam = pd.Series([r[1] for r in ROBOTS]).value_counts()
        self.assertEqual((len(ROBOTS), len(fam), set(fam)), (100, 10, {10}))
        self.assertEqual(len({r[0] for r in ROBOTS}), 100)

    def test_recherche_ne_contient_pas_le_test(self):
        self.assertLess(self.d.C.index[-1], pd.Timestamp(t.PERIODES["test"][0]))

    def test_aucun_robot_ne_voit_le_futur(self):
        """Tous les robots, tous les réglages : couper le futur ne change aucune décision."""
        paires = [(k, i) for k, r in enumerate(ROBOTS) for i in range(len(r[3]))]
        self.assertEqual(sum(t.en_parallele(voit_le_futur, *zip(*paires)), []), [])

    def test_le_detecteur_attrape_un_tricheur(self):
        tricheur = lambda d, _: poids(d, SPY=(d.R.SPY.shift(-2) > 0).astype(float))
        self.assertTrue(decisions_changees(tricheur, None, self.d, coupes()[0]))

    def test_pas_de_levier_et_robots_actifs(self):
        w = np.abs(t.tenseur([0] * 100))
        for k, r in enumerate(ROBOTS):
            self.assertLessEqual(np.nanmax(w[:, k].sum(axis=1)), 1 + 1e-9, r[0])
            self.assertGreater(np.nansum(w[:, k]), 0, r[0])

    def test_delai_d_execution(self):
        """Décision en t : le gain de t+1 est manqué, celui de t+2 est pris."""
        R = np.zeros((40, 16))
        R[31, 0], R[32, 0] = 0.10, 0.03
        d = marche(R)
        w = poids(d)
        w.iloc[30:, 0] = 1.0
        s = t.simuler(w.to_numpy()[:, None], d, ("2020-02-03", "2020-12-31"))
        self.assertAlmostEqual((1 + s.net[:, 0]).prod(), 1.03, delta=0.002)

    def test_couts_a_la_main(self):
        """Marché plat : un aller-retour SPY coûte 2 x (commission + demi-écart)."""
        d = marche(np.zeros((40, 16)))
        w = poids(d)
        w.iloc[28:33, 0] = 1.0
        s = t.simuler(w.to_numpy()[:, None], d, ("2020-02-03", "2020-12-31"))
        self.assertAlmostEqual(s.cout.sum(), 2 * (0.0001 + 0.00005), places=12)
        self.assertAlmostEqual((1 + s.net[:, 0]).prod(), (1 - 0.00015) ** 2, places=12)

    def test_glissement_augmente_avec_la_volatilite(self):
        rng = np.random.default_rng(0)
        R = rng.normal(0, 0.01, (60, 16))
        c = []
        for k in (1, 3):
            d = marche(R * k)
            w = poids(d)
            w.iloc[40:, 0] = 1.0
            c.append(t.simuler(w.to_numpy()[:, None], d, ("2020-02-15", "2020-12-31")).cout.sum())
        self.assertGreater(c[1], 2 * c[0])

    def test_achat_conservation_suit_l_etf(self):
        k = [r[0] for r in ROBOTS].index("Garder SPY (actions USA)")
        w = ROBOTS[k][2](self.d, None).to_numpy()[:, None]
        s = t.simuler(w, self.d, t.PERIODES["validation"])
        vrai = (1 + self.d.R.SPY.loc["2016":"2020"]).prod()
        self.assertAlmostEqual((1 + s.net[:, 0]).prod() / vrai, 1, delta=0.001)

    def test_vente_a_decouvert_gagne_quand_ca_baisse(self):
        R = np.zeros((40, 16))
        R[35, 0] = -0.10
        d = marche(R)
        s = t.simuler(poids(d, SPY=-0.5).to_numpy()[:, None], d, ("2020-02-03", "2020-12-31"))
        self.assertAlmostEqual((1 + s.net[:, 0]).prod(), 1.05, delta=0.001)

    def test_correction_de_la_chance(self):
        """100 robots nuls : on en « trouve » naïvement, plus après correction.
        Un robot vraiment doué reste détecté."""
        rng = np.random.default_rng(5)
        T = 1500
        rep, rf = rng.normal(0.0003, 0.01, T), np.zeros(T)
        nuls = rng.normal(0.0003, 0.01, (T, 100))
        _, p, pc = t.bootstrap(nuls, rep, rf)
        self.assertGreater(pc.min(), 0.05)
        nuls[:, 0] = rng.normal(0.0025, 0.01, T)
        _, _, pc = t.bootstrap(nuls, rep, rf)
        self.assertLess(pc[0], 0.05)

    def test_sharpe_deflate_baisse_avec_le_nombre_d_essais(self):
        x = np.random.default_rng(1).normal(0.0006, 0.01, 1250)
        self.assertGreater(t.sharpe_deflate(x, 2, 0.0004)[0], t.sharpe_deflate(x, 300, 0.0004)[0])

    def test_perte_maximale(self):
        s = SimpleNamespace(net=np.array([[0.1], [-0.5], [0.2]] + [[0.0]] * 130), rf=np.zeros(133), cout=np.zeros((133, 1)))
        self.assertAlmostEqual(t.mesurer(s).perte_max[0], -0.5)


if __name__ == "__main__":
    unittest.main()
