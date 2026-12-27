# Gradient Boosting — Yassir

> 27 runs enregistrés dans l'expérience MLflow commune [CardioAI-Experiment](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750) le 27/12/2026, à partir du commit `83aee63`.

## Objectif

Classer les observations historiques du dataset Cleveland (maladie présente ou absente). Usage expérimental uniquement, sans valeur de diagnostic.

## Protocole

- Données : `cleveland_train.csv`, 242 observations (131 négatives, 111 positives), 13 variables.
- Validation croisée stratifiée à 5 folds, `shuffle=True`, graine 42, via `training.py`.
- Le prétraitement est réajusté dans chaque fold, sans utiliser les lignes de validation.
- Les 61 observations du Test final n'ont pas été utilisées.
- Règle de sélection de départ : ROC-AUC moyenne, puis rappel moyen, puis simplicité. Le candidat final s'en écarte pour une raison médicale (voir Analyse).
- Paramètres fixes : `subsample=1.0`, `min_samples_split=2`, `random_state=42`.

## Plan d'essais

Grille complète de 27 configurations : 3 profondeurs (1, 2, 3) × 3 learning rates (0,05 ; 0,10 ; 0,20) × 3 nombres d'arbres (50, 100, 200).

GB01 à GB06 forment le premier plan. GB07 à GB27 complètent la grille ; cette extension a été décidée après avoir vu les six premiers résultats.

## Résultats de validation croisée (moyenne ± écart-type)

| ID | Arbres | Learning rate | Profondeur | ROC-AUC | Accuracy | Précision | Rappel | F1 | Spécificité | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GB07 | 50 | 0,05 | 1 | 0,8980 ± 0,0250 | 0,8346 ± 0,0234 | 0,8737 ± 0,0612 | 0,7561 ± 0,0633 | 0,8067 ± 0,0286 | 0,9003 ± 0,0579 | 27 |
| GB08 | 100 | 0,05 | 1 | 0,8958 ± 0,0259 | 0,8469 ± 0,0287 | 0,8777 ± 0,0651 | 0,7830 ± 0,0683 | 0,8234 ± 0,0347 | 0,9003 ± 0,0628 | 24 |
| GB09 | 50 | 0,10 | 1 | 0,8944 ± 0,0277 | 0,8511 ± 0,0280 | 0,8855 ± 0,0596 | 0,7830 ± 0,0683 | 0,8272 ± 0,0350 | 0,9080 ± 0,0578 | 24 |
| GB02 | 100 | 0,10 | 1 | 0,8906 ± 0,0238 | 0,8223 ± 0,0249 | 0,8217 ± 0,0221 | 0,7830 ± 0,0741 | 0,7997 ± 0,0383 | 0,8547 ± 0,0297 | 24 |
| GB04 | 200 | 0,05 | 1 | 0,8886 ± 0,0242 | 0,8222 ± 0,0219 | 0,8316 ± 0,0440 | 0,7739 ± 0,0660 | 0,7986 ± 0,0294 | 0,8621 ± 0,0529 | 25 |
| GB11 | 50 | 0,20 | 1 | 0,8885 ± 0,0224 | 0,8139 ± 0,0267 | 0,8133 ± 0,0356 | 0,7739 ± 0,0660 | 0,7910 ± 0,0362 | 0,8470 ± 0,0429 | 25 |
| GB10 | 200 | 0,10 | 1 | 0,8856 ± 0,0233 | 0,8099 ± 0,0418 | 0,7925 ± 0,0472 | 0,7921 ± 0,0562 | 0,7919 ± 0,0491 | 0,8248 ± 0,0370 | 23 |
| GB12 | 100 | 0,20 | 1 | 0,8825 ± 0,0251 | 0,8141 ± 0,0386 | 0,8001 ± 0,0446 | 0,7921 ± 0,0562 | 0,7955 ± 0,0461 | 0,8325 ± 0,0366 | 23 |
| GB14 | 50 | 0,05 | 2 | 0,8823 ± 0,0318 | 0,8304 ± 0,0310 | 0,8476 ± 0,0709 | 0,7830 ± 0,0845 | 0,8076 ± 0,0386 | 0,8695 ± 0,0795 | 24 |
| GB21 | 50 | 0,05 | 3 | 0,8773 ± 0,0293 | 0,7974 ± 0,0285 | 0,8100 ± 0,0581 | 0,7383 ± 0,0545 | 0,7694 ± 0,0312 | 0,8467 ± 0,0650 | 29 |
| GB16 | 50 | 0,10 | 2 | 0,8751 ± 0,0245 | 0,8056 ± 0,0388 | 0,7958 ± 0,0555 | 0,7830 ± 0,0845 | 0,7853 ± 0,0488 | 0,8239 ± 0,0721 | 24 |
| GB22 | 100 | 0,05 | 3 | 0,8747 ± 0,0297 | 0,7935 ± 0,0389 | 0,7708 ± 0,0397 | 0,7834 ± 0,0790 | 0,7749 ± 0,0508 | 0,8011 ± 0,0461 | 24 |
| GB15 | 100 | 0,05 | 2 | 0,8744 ± 0,0249 | 0,8016 ± 0,0282 | 0,7900 ± 0,0501 | 0,7830 ± 0,0845 | 0,7818 ± 0,0390 | 0,8162 ± 0,0714 | 24 |
| GB13 | 200 | 0,20 | 1 | 0,8710 ± 0,0318 | 0,7849 ± 0,0501 | 0,7701 ± 0,0578 | 0,7557 ± 0,0638 | 0,7624 ± 0,0582 | 0,8094 ± 0,0474 | 27 |
| GB23 | 50 | 0,10 | 3 | 0,8695 ± 0,0255 | 0,7728 ± 0,0176 | 0,7572 ± 0,0308 | 0,7474 ± 0,0627 | 0,7499 ± 0,0286 | 0,7934 ± 0,0475 | 28 |
| GB25 | 50 | 0,20 | 3 | 0,8612 ± 0,0195 | 0,7933 ± 0,0439 | 0,7860 ± 0,0480 | 0,7561 ± 0,0806 | 0,7686 ± 0,0548 | 0,8239 ± 0,0473 | 27 |
| GB03 | 100 | 0,10 | 2 | 0,8605 ± 0,0231 | 0,7851 ± 0,0282 | 0,7645 ± 0,0390 | 0,7743 ± 0,0823 | 0,7658 ± 0,0402 | 0,7932 ± 0,0537 | 25 |
| GB18 | 50 | 0,20 | 2 | 0,8598 ± 0,0268 | 0,7849 ± 0,0397 | 0,7697 ± 0,0574 | 0,7652 ± 0,0682 | 0,7648 ± 0,0446 | 0,8009 ± 0,0673 | 26 |
| GB05 | 200 | 0,05 | 2 | 0,8588 ± 0,0217 | 0,7809 ± 0,0392 | 0,7660 ± 0,0471 | 0,7561 ± 0,0806 | 0,7582 ± 0,0489 | 0,8009 ± 0,0525 | 27 |
| GB06 | 200 | 0,05 | 3 | 0,8581 ± 0,0193 | 0,7935 ± 0,0118 | 0,7664 ± 0,0166 | 0,7925 ± 0,0554 | 0,7777 ± 0,0239 | 0,7934 ± 0,0328 | 23 |
| GB01 | 100 | 0,10 | 3 | 0,8574 ± 0,0181 | 0,7975 ± 0,0239 | 0,7724 ± 0,0230 | 0,7925 ± 0,0624 | 0,7809 ± 0,0343 | 0,8011 ± 0,0306 | 23 |
| GB26 | 100 | 0,20 | 3 | 0,8539 ± 0,0217 | 0,7894 ± 0,0231 | 0,7660 ± 0,0281 | 0,7830 ± 0,0741 | 0,7718 ± 0,0331 | 0,7934 ± 0,0534 | 24 |
| GB24 | 200 | 0,10 | 3 | 0,8502 ± 0,0218 | 0,7935 ± 0,0118 | 0,7710 ± 0,0144 | 0,7834 ± 0,0542 | 0,7757 ± 0,0238 | 0,8011 ± 0,0306 | 24 |
| GB17 | 200 | 0,10 | 2 | 0,8462 ± 0,0308 | 0,7641 ± 0,0481 | 0,7512 ± 0,0566 | 0,7285 ± 0,0833 | 0,7376 ± 0,0577 | 0,7932 ± 0,0537 | 30 |
| GB19 | 100 | 0,20 | 2 | 0,8436 ± 0,0356 | 0,7599 ± 0,0518 | 0,7547 ± 0,0673 | 0,7107 ± 0,0645 | 0,7307 ± 0,0568 | 0,8009 ± 0,0627 | 32 |
| GB27 | 200 | 0,20 | 3 | 0,8403 ± 0,0211 | 0,7728 ± 0,0286 | 0,7528 ± 0,0388 | 0,7565 ± 0,0375 | 0,7536 ± 0,0259 | 0,7858 ± 0,0535 | 27 |
| GB20 | 200 | 0,20 | 2 | 0,8310 ± 0,0324 | 0,7310 ± 0,0605 | 0,7289 ± 0,0846 | 0,6747 ± 0,0568 | 0,6983 ± 0,0571 | 0,7778 ± 0,0933 | 36 |

FN : faux négatifs, sur les 111 cas positifs. Matrice globale de GB08 : 118 TN, 13 FP, 24 FN, 87 TP.

## Analyse

**Les arbres de profondeur 1 dominent.** Les huit premières configurations ont toutes une profondeur de 1.

| Profondeur | ROC-AUC moyenne à l'entraînement | ROC-AUC moyenne en validation |
|---:|---:|---:|
| 1 | 0,944 | 0,888 |
| 2 | 0,986 | 0,859 |
| 3 | 0,998 | 0,860 |

**Trop d'apprentissage dégrade le modèle.** À profondeur 1, la ROC-AUC passe de 0,898 (50 arbres, learning rate 0,05) à 0,871 (200 arbres, learning rate 0,20).

**Candidat retenu : GB08** (100 arbres, learning rate 0,05, profondeur 1).

| | GB07 | GB08 |
|---|---:|---:|
| ROC-AUC | 0,8980 ± 0,0250 | 0,8958 ± 0,0259 |
| Rappel | 0,7561 | 0,7830 |
| F1 | 0,8067 | 0,8234 |
| Faux négatifs (sur 111) | 27 | 24 |
| Faux positifs (sur 131) | 13 | 13 |

La règle de départ, fondée sur la ROC-AUC moyenne, désigne GB07. L'écart avec GB08 n'est que de 0,002, soit bien moins que l'écart-type entre folds. Dans un contexte médical, un malade non détecté est l'erreur la plus grave : GB08 en rate trois de moins, sans fausse alerte supplémentaire. Ce choix a été fait après examen des résultats, et l'écart de trois cas reste faible.

**Comparaison avec la régression logistique de Saad.** Sur les mêmes folds, elle obtient 0,9025 ± 0,0144 et 24 faux négatifs. Le Gradient Boosting ne fait pas mieux ici, mais l'écart est faible.

## Traçabilité MLflow

Chaque run contient les métriques par fold, les moyennes et écarts-types, six matrices de confusion, le fichier `dvc.lock` et le modèle signé. Les 27 runs ont été contrôlés et donnent les mêmes scores que les essais locaux. Tableau complet : `reports/gradient_boosting_yassir.csv`.

| ID | Run ID |
|---|---|
| GB07 | [d6477c12adb54764922963d750d41bdb](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/d6477c12adb54764922963d750d41bdb) |
| GB08 | [e8aa948076ac4330904b766ddb2598ba](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/e8aa948076ac4330904b766ddb2598ba) |
| GB09 | [6a3f6404312644a7beafb62c01a6240b](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/6a3f6404312644a7beafb62c01a6240b) |
| GB02 | [ed38bb3ce0864b58a5a211b166f09eed](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/ed38bb3ce0864b58a5a211b166f09eed) |
| GB04 | [eea6ebbc6002471c8275f45edbbe97f5](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/eea6ebbc6002471c8275f45edbbe97f5) |
| GB11 | [29dc2f6a01ba4496b58530de5e3c1a23](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/29dc2f6a01ba4496b58530de5e3c1a23) |
| GB10 | [c21a8e41fede43e5a0d1657f05484d88](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/c21a8e41fede43e5a0d1657f05484d88) |
| GB12 | [fed217d6d608418f97c3af43a080d8e3](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/fed217d6d608418f97c3af43a080d8e3) |
| GB14 | [9ef7e2f44af54d6b92de38011170a5cb](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/9ef7e2f44af54d6b92de38011170a5cb) |
| GB21 | [ad06e6c03bc246d9acb482624774c8ad](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/ad06e6c03bc246d9acb482624774c8ad) |
| GB16 | [22b7d581a42e40118611f1672c4fc480](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/22b7d581a42e40118611f1672c4fc480) |
| GB22 | [92e1e5f3292747abb3a1eb42c68f8b20](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/92e1e5f3292747abb3a1eb42c68f8b20) |
| GB15 | [2013b5a7d17343cfaef60928dac24edb](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/2013b5a7d17343cfaef60928dac24edb) |
| GB13 | [be5d5c2e105f4733a67f7a960412c8bd](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/be5d5c2e105f4733a67f7a960412c8bd) |
| GB23 | [8b6c7632428a4a8489b68741847593df](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/8b6c7632428a4a8489b68741847593df) |
| GB25 | [81f3e9378ec74c34a5fdbbc7b427abc6](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/81f3e9378ec74c34a5fdbbc7b427abc6) |
| GB03 | [fbf0dfcc19cf4c58a9e6612226dbe4a3](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/fbf0dfcc19cf4c58a9e6612226dbe4a3) |
| GB18 | [fd15a5e6e59b42c68a8f8af127052809](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/fd15a5e6e59b42c68a8f8af127052809) |
| GB05 | [c941541ad1414906bc8700ef891cc554](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/c941541ad1414906bc8700ef891cc554) |
| GB06 | [0ada3c4f349945058e9da4761f888420](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/0ada3c4f349945058e9da4761f888420) |
| GB01 | [291d44b501474e7a95a0c62a6d6494fb](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/291d44b501474e7a95a0c62a6d6494fb) |
| GB26 | [024fade454b542909662a499cc1da38c](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/024fade454b542909662a499cc1da38c) |
| GB24 | [aa74ea15964d407889ac93c12524e4d6](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/aa74ea15964d407889ac93c12524e4d6) |
| GB17 | [9aa201218e9a432f9bb00b7e02624ca8](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/9aa201218e9a432f9bb00b7e02624ca8) |
| GB19 | [fa0c0cc595c1425793a1d1db3d2bcbb2](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/fa0c0cc595c1425793a1d1db3d2bcbb2) |
| GB27 | [e70423411c5842caa589711651499a2b](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/e70423411c5842caa589711651499a2b) |
| GB20 | [67607aa5a410425c938008a5a8e70e3d](https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750/runs/67607aa5a410425c938008a5a8e70e3d) |

## Limites

- 242 observations seulement : les scores varient sensiblement d'un fold à l'autre.
- GB08 a été choisi parmi 27 configurations d'après ces mêmes scores : ils sont légèrement optimistes.
- GB08 rate encore 24 malades sur 111 (environ 22 %) : il ne peut pas servir au diagnostic.
- GB08 utilise le plus petit learning rate de la grille : des valeurs inférieures n'ont pas été testées.
- Le nombre d'essais diffère entre membres (27 ici, 28 pour KNN). Tester plus de configurations augmente les chances d'un bon score dû au hasard ; à garder en tête pour la comparaison finale.
- Le choix du modèle final revient au groupe.

## Reproduire

```powershell
python -m backend.app.ml.algorithms.gradient_boosting --list
python -m backend.app.ml.algorithms.gradient_boosting --config GB08
python -m backend.app.ml.algorithms.gradient_boosting --all
python -m pytest tests/test_gradient_boosting.py
```

Un run n'est lancé que si le code est commité. Les configurations déjà présentes dans MLflow sont ignorées.
