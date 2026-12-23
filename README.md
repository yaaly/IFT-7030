# Transfert interlinguistique zero-shot de la reconnaissance des émotions vocales

Projet de session IFT-7030 (Université Laval) — Maé-li Moncion, Yasser Al Yahiaoui, Ibrahim Rabah Hadj-Arab.

## Résumé

Un modèle de reconnaissance des émotions entraîné **uniquement sur de l'anglais** reconnaît-il plus facilement les émotions dans les langues proches de l'anglais ?

- **Modèle :** WavLM Base+ (95 M de paramètres) ajusté finement pour classer 4 émotions : colère, joie, tristesse, neutre.
- **Entraînement :** CREMA-D et RAVDESS (anglais), séparés par locuteur.
- **Évaluation zero-shot :** 9 corpus de la collection [CAMEO](https://huggingface.co/datasets/amu-cai/CAMEO) en 8 langues (anglais, français, allemand, italien, espagnol, polonais, russe, bengali), sans aucune donnée de la langue cible.
- **Mesure :** exactitude non pondérée (UA, moyenne des rappels par classe ; hasard = 25 %).

**Principaux résultats**

- 85,1 % d'UA sur des locuteurs anglais jamais vus ; au-dessus du hasard dans toutes les langues, de 40,1 % (espagnol) à 77,6 % (allemand).
- La performance **ne suit pas** la proximité linguistique : un autre corpus anglais (eNTERFACE) n'obtient que 62,6 %. Les effets de corpus et de locuteur pèsent autant que la langue.
- Plus une langue est décalée par rapport à l'anglais dans l'espace de représentation du modèle, plus son UA est faible (Spearman ρ = −0,98, n = 8).
- La classe « neutre » se transfère mal, et la colère est souvent prédite comme joie. 12,7 % des clips neutres allemands sont classés « colère », une erreur que les indices acoustiques n'expliquent pas.

Le rapport complet est dans [`docs/rapport/Version finale/rapport.pdf`](docs/rapport/Version%20finale/rapport.pdf). La présentation se trouve dans [`docs/presentation/presentation.pptx`](docs/presentation/presentation.pptx).

## Contenu du dépôt

| Chemin | Rôle |
| --- | --- |
| `mlsp_emotions_V2.ipynb` | Notebook principal : chargement des données, ajustement fin de WavLM, évaluation par langue, analyse PCA / ISOMAP de l'espace de représentation. |
| `spectrogrammes_emotions.ipynb` | Analyse acoustique complémentaire : spectrogrammes mel, descripteurs prosodiques, similarité avec l'anglais, régression logistique de référence. |
| `results/` | Résultats CSV produits par les notebooks. |
| `docs/rapport/Version finale/` | Rapport final (LaTeX, figures, PDF). |
| `docs/presentation/` | Présentation du projet (PowerPoint). |
| `notebook_archive/` | Anciennes versions des notebooks. |
| `homework3/` | Devoir 3 du cours (indépendant du projet). |

## Exécution

### 1. Environnement

Un **GPU est fortement recommandé** pour `mlsp_emotions_V2.ipynb` (les expériences du rapport ont été faites sur un NVIDIA L4, p. ex. Google Colab). Le notebook spectrogrammes tourne sur CPU.

En local, avec un Python récent :

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch transformers datasets accelerate soundfile librosa scikit-learn scipy pandas matplotlib joblib jupyter
```

Sur Colab, la première cellule de chaque notebook installe les paquets manquants (`%pip install ...`) ; les avertissements de conflits de dépendances qu'affiche pip y sont sans conséquence.

Les données (`amu-cai/CAMEO`) et le modèle préentraîné sont téléchargés automatiquement depuis Hugging Face au premier lancement, puis mis en cache.

### 2. Notebook principal : `mlsp_emotions_V2.ipynb`

Exécuter toutes les cellules dans l'ordre depuis la racine du dépôt. Le notebook :

1. charge CREMA-D et RAVDESS (entraînement) et les corpus de test CAMEO ;
2. lance une recherche d'hyperparamètres (6 configurations, 5 époques chacune) — c'est l'étape la plus longue ;
3. garde le meilleur modèle selon l'UA de validation anglaise et l'enregistre dans `modeles/wavlm_base_plus_emotions/` (points de contrôle dans `checkpoints/`) ;
4. évalue chaque langue (UA, intervalles de confiance par bootstrap, matrices de confusion) ;
5. projette les représentations avec PCA et ISOMAP et calcule la silhouette et le décalage par langue.

Fichiers produits dans `results/` : `recherche_hyperparametres.csv`, `predictions_test.csv`, `metriques_par_corpus.csv`, `metriques_par_langue.csv`, `geometrie_par_langue.csv`.

### 3. Analyse acoustique : `spectrogrammes_emotions.ipynb`

À exécuter **après** le notebook principal : il lit `results/metriques_par_corpus.csv` pour comparer les indices acoustiques à l'UA de WavLM (sans ce fichier, cette comparaison est sautée).

Les descripteurs extraits sont mis en cache dans `results/spectro_descripteurs_200_500.csv` (et `.formes.npy`). Ce cache est déjà fourni dans le dépôt, donc l'extraction est sautée ; supprimez ces fichiers pour la relancer. Le notebook produit aussi `spectro_comparaison_ua.csv` et `spectro_neutre_colere.csv`.

## Déclaration d'utilisation de l'intelligence artificielle

L'intelligence artificielle a été utilisée comme outil d'assistance à la programmation tout au long du travail. Elle a notamment permis de faciliter l'écriture et la correction du code, de résoudre certaines erreurs et de mieux comprendre le fonctionnement des bibliothèques utilisées. Elle a également servi à la mise en forme de la présentation ainsi qu'à la rédaction de ce README.
