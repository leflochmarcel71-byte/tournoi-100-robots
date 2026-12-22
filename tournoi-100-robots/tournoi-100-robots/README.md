# Tournoi de 100 robots de trading

100 robots, 10 familles de stratégies, de vrais cours, et une question : le gagnant est-il meilleur que le hasard ?

**Réponse : ce n'est pas prouvé.** Le vainqueur rapporte 16,1 % par an de 2021 à 2026, mais avec 100 robots en course, un écart comme le sien apparaît dans 93 % des cas sans aucun talent. Le champion choisi avant le test final est passé de la 1re à la 79e place.

Simulation uniquement, aucun ordre réel. Ce n'est pas un conseil d'investissement.

- [rapport.md](rapport.md) : résultats, méthode et limites
- `tableau_de_bord.html` : course animée, à télécharger puis ouvrir dans un navigateur

## Lancer

```
pip install -r requirements.txt
python tournoi.py donnees
python -m unittest test_tournoi
```

Les cours ne sont pas dans le dépôt : la première commande `tournoi.py` les télécharge depuis Yahoo Finance.

Le test final a déjà été utilisé, le programme refuse donc de le rejouer. Pour refaire tout le tournoi, supprimer le dossier `resultats`, puis :

```
python tournoi.py recherche
python tournoi.py final
python tournoi.py tableau
```

Yahoo peut corriger ses cours : les chiffres peuvent alors varier légèrement.
