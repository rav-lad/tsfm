# Décision après 06b — expérience 07

## Point de départ

Conserver N3-long. Les scores GIFT du témoin sont 0,786812 et 0,793039. Les scores weekly-long sont 0,791733 et 0,789186. L'effet change de signe entre seeds. Le succès synthétique ciblé (T de 0,9238 et 0,9208) a diminué au post-entraînement long. Le post-entraînement utilise train_long.yaml dans les deux bras. Un oubli partiel est plausible ; il ne suffit pas à expliquer l'absence de transfert. L'analyse 05 estime que combler entièrement les quatre écarts 5T medium/long ne ramènerait l'agrégat qu'à environ 0,775. Clore cette piste pour cette campagne. L'objectif reste 0,704905349.

## Hypothèse et décision avant dépense

Tester la **distillation d'un ensemble de prévisions synthétiques dans un seul N3**. Deux réseaux entraînés indépendamment peuvent faire des erreurs différentes sur une même série. Leur moyenne fournit un signal continu de niveau et de forme, potentiellement exploitable sur plusieurs familles. Le premier résultat recherché est la mesure de cet avantage, avant tout entraînement. Ne supposer ni sa présence ni son ampleur.

### 07a — mesurer le plafond pratique, sans entraînement

Utiliser les deux checkpoints n3ctrl_long de 06b dont les SHA sont consignés. Sur les 12 suites holdout_v2 et un nouveau tirage indépendant des mêmes familles, sauvegarder les 9 quantiles par fenêtre et seed, à contexte 2048, symétrisation identique pour tous. Calculer la moyenne arithmétique des prévisions correspondantes avant de scorer. Ne jamais choisir le meilleur enseignant à partir du futur. Comparer l'ensemble à chaque enseignant et à leur performance moyenne. Fournir médianes et moyennes par suite, perte quantile, couverture, intervalles bootstrap appariés par épisode ; ventiler par horizon. Réutiliser les prédictions pour tout recalcul.

Fixer les seuils avant exécution : lancer 07b si l'ensemble gagne au moins 2 % sur l'agrégat des MASE médianes face à la moyenne des deux enseignants, bat chacun des enseignants sur cet agrégat sur les deux tirages et garde les rapports random_walk et short_context <= 1,02 face à la moyenne des enseignants. Ces seuils servent à arbitrer le calcul. L'ensemble dépasse le budget de déploiement ; aucun résultat de l'ensemble ne compte comme victoire du modèle livré.

### 07b — transmettre le signal au modèle déployable

Initialiser un étudiant N3 de 4,25 M depuis n3ctrl_long s0. Deux bras avec mêmes poids de départ, flux synthétique neuf, LR, nombre de pas, contexte et ressources documentées. A : perte quantile supervisée ordinaire. B : même perte, plus imitation de la moyenne des neuf quantiles des enseignants figés. Pour garder l'échelle comparable, commencer avec 75 % perte supervisée et 25 % erreur absolue moyenne d'imitation en espace normalisé, après conversion des prévisions brutes dans l'espace du même étudiant. Vérifier avant le run le rapport des deux composantes et des normes de gradients sur des batches synthétiques ; si les échelles divergent d'un ordre de grandeur, calibrer une seule constante sur le flux d'entraînement et la figer. Aucun gradient vers les enseignants. Respecter les masques, vérifier l'ordre des quantiles et l'absence de cible future en entrée.

Pilote : 100 000 épisodes par bras, init depuis les mêmes poids, batch 64, LR maximal 1e-4, warmup de 100 pas, même schedule. Rapporter les épisodes et les pas réellement consommés. Si la médiane agrégée gagne >= 1 % contre A et que le gain existe aussi contre le checkpoint initial, confirmer sur l'autre seed et un flux neuf. Si les deux seeds confirment, comparer les finalistes sur les 97 configurations. Un seul réseau à l'inférence. Rapporter la fraction du gain enseignant récupérée ; ne pas extrapoler ce gain jusqu'à 0,705.

### Si 07a échoue

Arrêter la distillation. Exploiter les prédictions sauvegardées pour séparer, par suite et par horizon, le désaccord des deux réseaux et leur erreur commune. Identifier les deux capacités dont l'erreur commune reste élevée face à une baseline simple sur les deux tirages. Livrer ce diagnostic avant de financer une autre recette. Aucun nouveau balayage du mélange weekly.

## Livrable de Claude Code

Travailler sur research/seasonal-anchor à partir de e995ee8 et de cette directive. Exécuter les calculs sur Nebius. Sous tsfm/reports/research/07_distillation/ déposer manifest.json (hash des poids, jeux, seeds, commit, seuils), checks.json, synthetic.csv, rapport des coûts et verdict.md. Chaque résultat doit identifier son bras et sa seed. Pour un finaliste, joindre les 97 lignes, le SHA du checkpoint étudiant, le nombre de paramètres et le verdict exact. Mettre à jour les findings. Ne lancer 07b qu'après le verdict chiffré de 07a.
