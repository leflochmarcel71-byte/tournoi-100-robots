# Tournoi des 100 robots : rapport

Simulation uniquement, aucun ordre réel. Ce rapport décrit le passé, ce n'est pas un conseil d'investissement.

## Réponse courte

- **Qui gagne ?** « Les 3 meilleurs ETF » (famille momentum) : 16,1 % par an de 2021 à 2026, contre 13,4 % pour qui garde simplement SPY, le fonds des 500 grandes entreprises américaines.
- **Pourquoi ?** Il a suivi ce qui montait déjà : énergie en 2022, puis technologie, or et banques.
- **Est-ce mieux que le hasard ?** Ce n'est pas prouvé. Avec 100 robots en course, un écart comme le sien apparaît dans 93 % des cas même si aucun n'a de talent.
- **Le plus instructif :** le champion choisi avant le test final est passé de la 1re à la 79e place.

## Résultats du test final (janvier 2021 à 18 décembre 2026)

| Rang | Robot | Famille | Rendement/an | Sharpe | Pire chute | Stabilité |
|---:|---|---|---:|---:|---:|---:|
| 1 | Les 3 meilleurs ETF | Momentum | 16,1 % | 0,77 | -14,3 % | 81 % |
| 2 | Momentum ajusté du risque | Momentum | 15,9 % | 0,77 | -14,3 % | 82 % |
| 3 | Bandes de Bollinger SPY | Retour à la moyenne | 9,3 % | 0,69 | -7,7 % | 75 % |
| 4 | XLP contre XLU | Paires | 7,4 % | 0,76 | -6,5 % | 78 % |
| 5 | **Singe n° 6** | **Hasard** | 10,2 % | 0,63 | -13,0 % | 80 % |
| 24 | Garder SPY | Achat-conservation | 13,4 % | 0,63 | -24,5 % | 75 % |
| 79 | SPY si VIX en baisse (champion désigné) | Volatilité | 4,6 % | 0,17 | -20,8 % | 61 % |

Le Sharpe mesure le gain au-dessus du cash rapporté aux secousses subies. Le rang est la moyenne des rangs sur les quatre critères, à poids égal. La stabilité est la part des semestres glissants qui battent le cash.

Un robot qui tire ses fonds au sort finit 5e. Seuls 8 robots sur 100 rapportent plus que SPY, et 15 ont un meilleur Sharpe.

## Pourquoi « Les 3 meilleurs ETF » gagne

Chaque mois, il achète les 3 fonds qui ont le plus monté sur un an. Quatre fonds font environ 80 % de ses gains : technologie (XLK), énergie (XLE), or (GLD) et Nasdaq (QQQ).

Tout se joue surtout sur deux années : environ +14 % en 2022, quand SPY perdait 19 %, et environ +32 % en 2025, contre 18 % pour SPY. En 2021, 2023 et 2024, il a fait **moins bien** que SPY. C'est donc un pari qui a bien collé à cette période, pas une supériorité régulière. Il n'était d'ailleurs que 83e en validation.

## Pourquoi le champion s'effondre

« SPY si VIX en baisse » achète les actions quand l'indice de peur recule. En validation, son Sharpe était de 1,49. Mais on avait essayé 252 réglages : le meilleur de 252 essais sans talent atteindrait déjà environ 1,17. Le Sharpe « déflaté », qui en tient compte, donnait 74,5 % de confiance, sous le seuil habituel de 95 %. L'alerte était donc visible avant le test.

Au test final, son Sharpe tombe à 0,17, moins bien que 73 % des singes.

## Est-ce mieux que le hasard ?

Quatre vérifications :

1. **Le champion, seul test fixé à l'avance.** Probabilité que son écart avec le singe moyen vienne du hasard : 77 %. Aucun talent visible.
2. **Le vainqueur, corrigé pour 100 robots.** 8 % s'il était seul, 93 % une fois corrigé. Non concluant.
3. **Le meilleur contre le meilleur.** Le plus haut Sharpe des 100 robots est 0,88. En tirant 100 singes au hasard, le meilleur obtient 0,94 en médiane.
4. **La persistance.** La corrélation entre les rangs de validation et de test est de -0,05. Être bien classé avant n'a rien prédit. Les 10 premiers de la validation finissent en moyenne 49e ou 50e.

Contre SPY, aucun robot n'a un Sharpe significativement meilleur, même sans correction.

**Une exception à bien lire.** « Équipondéré rééquilibré » passe le seuil corrigé contre le singe moyen (0,05 %). Mais la moyenne de 2 000 singes ressemble presque à ce portefeuille, avec environ 1,1 % de frais par an en plus. Leur écart est petit mais très régulier. Il montre surtout que payer moins de frais aide, pas que ce robot devine l'avenir.

**« Pas prouvé » ne veut pas dire « impossible ».** Six ans, c'est court : un petit avantage réel pourrait passer inaperçu.

## Par famille

| Famille | Rang moyen | Rendement/an | Sharpe | Frais/an |
|---|---:|---:|---:|---:|
| Momentum | 23 | 13,8 % | 0,62 | 0,5 % |
| Retour à la moyenne | 32 | 7,1 % | 0,42 | 1,9 % |
| Tendance | 49 | 7,4 % | 0,42 | 0,5 % |
| Volatilité | 50 | 7,2 % | 0,33 | 0,7 % |
| Allocation | 56 | 5,9 % | 0,26 | 0,1 % |
| Saisonnalité | 56 | 7,0 % | 0,31 | 2,0 % |
| **Hasard** | **57** | **6,3 %** | **0,30** | **1,2 %** |
| Achat-conservation | 58 | 7,4 % | 0,30 | 0,0 % |
| Paires | 61 | 3,4 % | -0,01 | 0,7 % |
| Apprentissage automatique | 64 | 6,8 % | 0,28 | 5,4 % |

L'apprentissage automatique finit dernier, derrière le hasard. Il change souvent d'avis, et les frais lui coûtent 5,4 % par an.

## Règles du jeu

- **Données :** cours quotidiens Yahoo Finance de 16 fonds américains, dividendes inclus, plus le VIX et le taux court américain. 2005-2006 sert seulement à initialiser les calculs.
- **Entraînement (2007-2015) :** chaque robot choisit son réglage parmi 3 au plus.
- **Validation (2016-2020) :** classement et désignation du champion.
- **Test final (2021-2026) :** gardé dans un fichier séparé et ouvert une fois. Le programme refuse de le rejouer, et refuse aussi si le code a changé après la validation.
- **Pas de futur :** une décision prise à la clôture du jour J est exécutée à la clôture de J+1. Les robots apprenants se réentraînent chaque année, uniquement sur des résultats déjà connus.
- **Coûts, à chaque achat ou vente :** commission 0,01 %, demi-écart achat-vente de 0,005 à 0,015 %, glissement égal à 5 % de la volatilité quotidienne. S'y ajoute 0,5 % par an sur les ventes à découvert. Aucun levier.

## Ce qui a été testé

13 tests passent. Les principaux :

- couper le futur ne change aucune décision, pour les 100 robots et leurs 252 réglages, à deux dates différentes ;
- un robot tricheur ajouté exprès est bien démasqué ;
- frais, délai d'exécution et vente à découvert correspondent à des calculs faits à la main ;
- la correction statistique rejette 100 faux talents et retrouve un vrai talent ajouté exprès.

## Limites

- **J'ai choisi les 16 fonds et les stratégies en connaissant déjà une partie de la période de test.** Le programme est aveugle au futur, pas celui qui l'a conçu. Cela avantage plutôt les robots, et la conclusion reste négative malgré ça.
- Les 16 fonds existent encore aujourd'hui : ceux qui ont disparu n'y sont pas.
- Les coûts sont des hypothèses, pas des relevés réels. Impôts et taux de change euro-dollar sont ignorés.
- Les tests supposent que les rendements passés se rééchantillonnent par blocs d'environ 10 jours, ce qui est une approximation.
- Le test final est maintenant « brûlé ». Pour juger un robot modifié, il faudra des données postérieures au 18 décembre 2026.

## Fichiers et commandes

- `tableau_de_bord.html` : à ouvrir d'un double-clic, marche sans connexion
- `robots.py` : les 100 robots
- `tournoi.py` : moteur, coûts, statistiques
- `test_tournoi.py` : les tests, à lancer avec `python -m unittest test_tournoi` (environ 1 min 20)
- `modele_tableau.html` : modèle de la page, `python tournoi.py tableau` la refabrique
- `resultats/` : résultats complets
- `donnees/` : cours, créés par `python tournoi.py donnees`

Il faut Python avec numpy et pandas (et requests pour retélécharger les cours).
