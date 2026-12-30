# Projet de fin de module : chaîne complète de traitement de données

Conception, implémentation et évaluation d'une chaîne de traitement de données avec scikit-learn, du prétraitement à l'analyse critique des résultats, sur deux jeux de données réels.

**Auteur :** Yasser Rais · **EMSI**, année universitaire 2025-2026

| Partie | Jeu de données | Tâche | Modèle final | Résultat sur le jeu de test |
|---|---|---|---|---|
| I. Données tabulaires | Titanic (891 passagers) | Classification binaire | Forêt aléatoire optimisée | F1 = 0,732, AUC = 0,841 |
| II. Données textuelles | 20 Newsgroups (4 catégories, 3 867 documents) | Classification multiclasse | TF-IDF + LinearSVC optimisé | F1 macro = 0,888 |

## Contenu du dépôt

| Fichier | Description |
|---|---|
| [`projet_final.ipynb`](projet_final.ipynb) | Notebook complet : code, résultats et figures |
| [`rapport_final_Yasser-Rais.pdf`](rapport_final_Yasser-Rais.pdf) | Rapport final |
| [`rapport_final_Yasser-Rais.docx`](rapport_final_Yasser-Rais.docx) | Rapport final, version Word |

## Lancer le notebook

Le notebook a été exécuté avec Python 3.13. Une connexion Internet est nécessaire : les deux jeux de données sont téléchargés automatiquement.

```bash
git clone https://github.com/raisyasser7/Projet__Exploration.git
cd Projet__Exploration
pip install notebook numpy pandas scikit-learn matplotlib seaborn
jupyter notebook projet_final.ipynb
```

Exécuter ensuite toutes les cellules dans l'ordre. La graine aléatoire est fixée (`RANDOM_STATE = 42`) pour faciliter la reproduction des résultats.

## Méthode

**Partie I : Titanic**
- Imputation par la médiane (variables numériques) ou la modalité la plus fréquente (variables catégorielles).
- Encodage One-Hot pour `Sex` et `Embarked`, ordinal pour `Pclass`.
- Comparaison de la standardisation et de la discrétisation (`KBinsDiscretizer`).
- Comparaison de la régression logistique, de la forêt aléatoire et du gradient boosting.

**Partie II : 20 Newsgroups**
- Comparaison du comptage, du TF-IDF, des bigrammes et du hashing.
- Comparaison de `MultinomialNB` et de `LinearSVC`.
- Analyse des mots les plus discriminants et des documents mal classés.

Dans les deux parties, le prétraitement est intégré à un `Pipeline`, ajusté uniquement sur les données d'entraînement pour éviter les fuites de données. Les hyperparamètres sont choisis par `GridSearchCV` avec validation croisée stratifiée à 5 plis.

## Résultats

**Titanic (jeu de test)**

| Modèle | Accuracy | Précision | Rappel | F1 | AUC |
|---|---|---|---|---|---|
| Régression logistique | 0,805 | 0,793 | 0,667 | 0,724 | 0,844 |
| Forêt aléatoire optimisée | 0,816 | 0,833 | 0,652 | 0,732 | 0,841 |

**20 Newsgroups (jeu de test)**

| Pipeline | Accuracy | F1 macro |
|---|---|---|
| Comptage + MultinomialNB | 0,891 | 0,892 |
| TF-IDF + MultinomialNB | 0,893 | 0,893 |
| TF-IDF + LinearSVC | 0,888 | 0,887 |
| TF-IDF (uni + bigrammes) + LinearSVC | 0,877 | 0,877 |
| TF-IDF + LinearSVC optimisé | 0,888 | 0,888 |

**À retenir**
- Les modèles simples sont très proches des plus complexes : la régression logistique rivalise avec la forêt aléatoire sur Titanic.
- La discrétisation et les bigrammes n'améliorent pas les performances.
- Sur le texte, les pipelines sont au coude à coude. `LinearSVC` est retenu notamment parce que ses coefficients se lisent directement comme des poids de mots.

## Limites et pistes d'amélioration

- **Titanic :** jeu de petite taille, colonne `Cabin` écartée (77 % de valeurs manquantes). Piste : créer de nouvelles variables.
- **20 Newsgroups :** quatre catégories seulement, sans lemmatisation. Pistes : étendre aux 20 catégories, lemmatiser, réduire la dimension par SVD tronquée.
