# Battre Timestral-5M avec un entraînement entièrement synthétique

## Contrat expérimental

La cible est la MASE relative de Timestral-5M, **0,704905349** dans les références versionnées. Le critère exact est la comparaison en pleine précision sur les mêmes 97 clés avec scripts/gift_verdict.py. Le point de départ N3-long est à 0,792075 et 0,787368 selon la seed. Il faut réduire la MASE d'environ 10,7 % par rapport à la meilleure seed. Aucun gain de cette taille n'a été démontré dans la branche.

Le modèle livré doit rester sous 6 000 000 de paramètres, embeddings et têtes compris. Toute donnée d'entraînement, de post-entraînement et de sélection de checkpoint doit être synthétique. Garder GIFT pour les évaluations de candidats figés. Une ligne du classement correspond à un checkpoint identifiable. Rapporter séparément les seeds, la moyenne entre seeds et toute variante d'inférence.

## Première décision : récupérer ce qui a déjà été appris

Inventorier les résultats effectivement disponibles des essais p8, p32, anchor, gate, causal et dense. Vérifier les poids, la configuration et les rapports avant de marquer un essai terminé. Comparer ces essais à **N3 avant post-entraînement long** (environ 0,796). Le contrôle N3-long sert aux variantes qui partent de ses poids. Le pilote profond de 5,576 M au pas 256 est légèrement derrière son témoin de même budget sur les suites synthétiques. Finir la paire au pas 1024 si ses checkpoints existent et mesurer les deux bras de la même façon. Écarter la profondeur seule si elle ne fournit aucun avantage reproductible. Lire tsfm/reports/seasonal_anchor.md pour les corrections saisonnières déjà testées.

## Expérience prioritaire : apprendre à prévoir depuis plusieurs origines

**Hypothèse.** Une série synthétique fournit de nombreuses transitions observables. La recette actuelle supervise surtout le futur à une seule coupure. Une supervision à plusieurs origines pourrait améliorer l'extraction de la dynamique locale à budget de données constant. Le run dense existant prédit un patch suivant ; le test proposé porte sur plusieurs distances de prévision.

1. Comparer trois bras sur train_v6 : N3 bidirectionnel, N3 causal, puis le même causal avec perte auxiliaire multi-horizon. Si les runs causal ou dense existent, les réutiliser quand seeds, budget et métriques correspondent. Si le causal perd nettement sur les deux seeds, passer à l'expérience suivante.
2. Pour l'auxiliaire, sélectionner deux origines dans le passé et prédire des blocs de 16 valeurs à des décalages de 1, 4 et 16 patches quand ils existent. Utiliser une tête partagée conditionnée par le décalage. Garder la perte quantile principale et commencer avec un coefficient auxiliaire fixé à 0,10. Moyenner d'abord sur les cibles valides de chaque série. Mesurer le surcoût.
3. **Check critique** : modifier toutes les observations après une origine auxiliaire et vérifier que les prédictions issues de cette origine restent identiques. Tester aussi les statistiques de normalisation, y compris le scaler avant l'encodeur ; un masque causal seul ne suffit pas. Au besoin, construire des préfixes réellement tronqués et normalisés indépendamment. Si les préfixes sont réencodés, utiliser aussi ce mécanisme pour le témoin à une origine et rapporter le coût.
4. Signal attendu : gain conjoint sur les suites AR et horizon court, maintien de la performance en horizon long. Un gain de perte auxiliaire sans gain de prévision ne justifie pas un passage sur GIFT.

## Deuxième expérience : apprendre deux résolutions dans un seul encodeur

**Hypothèse.** Le modèle peut avoir besoin à la fois du détail récent et de plusieurs répétitions d'un cycle ancien. Le mélange de deux prévisions calculées à deux résolutions a déjà été testé ; ici les deux échelles interagissent **avant** la prédiction.

- Garder les patches natifs de 16 sur les 512 derniers pas. Pour le passé antérieur, agréger par blocs de quatre, avec masque d'observation et fraction observée, puis encoder en tokens couvrant 64 pas natifs. Ancrer les deux grilles à la coupure. Donner aux tokens une indication d'échelle et des positions exprimées dans la même unité de temps. Garder les mêmes requêtes futures et la même tête N3.
- Comparer au modèle mono-résolution recevant exactement le même historique et le même post-entraînement synthétique long. Si le budget de paramètres diffère sensiblement, ajouter un témoin mono-résolution de taille comparable. Mesurer mémoire, durée et longueur effectivement observée.
- Tests préalables : histoire de moins de 512 pas, frontière 511/512/513, bloc entièrement manquant, padding à gauche et prévision avec une seule observation. Vérifier que le passé récent n'est ni omis ni compté deux fois.
- Signal attendu : progrès sur long_context et multi_seasonal, sans recul systématique sur short_context ou random_walk. Une victoire limitée aux historiques plus longs que ceux fournis au témoin ne démontre pas l'effet de l'architecture.

## Troisième expérience : changer le prior synthétique de persistance du niveau

Les ajouts G10–G13 et les ruptures de phase n'ont pas établi de gain. Tester un mécanisme différent : **la durée d'un changement de niveau**. Générer des séries appariées ayant le même préfixe et un choc récent ; dans un bras le niveau revient progressivement, dans l'autre il persiste. Avant toute information discriminante, le mélange des deux futurs exprime une incertitude réelle. Après quelques observations, le modèle doit adapter sa médiane.

Conserver les probabilités des familles train_v6. Modifier seulement une fraction prédéfinie (premier essai : 20 %) des épisodes regime_sde. Utiliser un témoin avec le même flux, la même dépense et sans cette intervention. Réserver des durées de retour et amplitudes inédites à la validation. Mesurer l'erreur par âge du choc, la couverture 10–90 % et la MASE sur séries sans choc. Le signal recherché est une meilleure adaptation après les premières observations discriminantes, sans biais sur les marches aléatoires. Combiner deux changements uniquement après des gains séparés ; comparer ensuite le composé au meilleur composant.

## Portes de décision

Règles de travail proposées pour cette campagne ; les fixer dans le manifeste avant le premier résultat de chaque expérience.

- Pilote apparié sur une seed ; mêmes épisodes, mêmes pas d'optimisation, même réglage d'inférence, coût calcul mesuré. Commencer avec 12288 épisodes pour un transfert depuis N3 ; pour une architecture entraînée de zéro, comparer les courbes à budget égal et utiliser la recette N3 de 4 M d'épisodes pour la confirmation. Un court transfert négatif ne tranche pas sur une architecture de zéro.
- Mesurer les 12 suites. Rapporter moyenne et médiane de MASE par suite, WQL ou perte quantile si disponible, couverture et nombre de cibles. Pour la sélection, utiliser la moyenne géométrique des 12 rapports de MASE médiane candidat/témoin. Examiner aussi les différences appariées et leur intervalle bootstrap à 95 % en rééchantillonnant les épisodes au sein de chaque suite.
- Lancer une seconde seed si le pilote présente un gain global d'au moins 1 % ou un gain d'au moins 3 % sur les capacités ciblées avec un agrégat au moins stable. Investir dans un finaliste si le gain global se retrouve sur les deux seeds. Si les écarts restent ambigus, les déclarer incertains.
- Figer commit, poids et mode d'inférence avant GIFT. Réglage de référence : contexte 2048, requêtes full-horizon, symétrisation activée. Recalculer le score sur les 97 configurations avec scripts/eval_gift.py puis scripts/gift_verdict.py. Comparer aussi les horizons et la WQL. Une amélioration sur le score propre de N3 est un jalon ; le succès demandé exige de passer sous la référence exacte. Vérifier le checkpoint gagnant avec l'évaluateur officiel avant toute revendication publique.

## Livraison attendue de Claude Code

Dans tsfm/reports/research/<experience>/ déposer :

| Fichier | Contenu vérifiable |
|---|---|
| manifest.json | Hypothèse, variable changée, bras témoin, seed modèle et générateur, commit, config, hash des poids initiaux et finaux, paramètres, budget prévu/réel, temps GPU, mode d'inférence |
| checks.json | Pour chaque contrôle : nom, valeur attendue, valeur observée, statut pass/fail et fichier de preuve. Inclure absence de fuite, provenance synthétique, nombre de paramètres, masques et valeurs finies |
| synthetic.csv | Une ligne par bras, seed et suite : nombre d'épisodes, MASE médiane et moyenne, couverture et métrique quantile. Conserver les erreurs par épisode pour le calcul apparié |
| gift.csv | Pour chaque finaliste et seed, les 97 lignes au schéma produit par eval_gift.py ; sous-dossier par seed si nécessaire |
| verdict.md | Hypothèse, résultat chiffré face au témoin, incertitude, régressions, décision retenir/rejeter/inconclusif, prochaine expérience. Lier le checkpoint récupérable et son SHA-256 |

Un essai interrompu est marqué incomplet avec le dernier checkpoint récupérable. Les 6 lignes du run multirésolution interrompu restent un résultat partiel. Ne jamais remplir les lignes manquantes à partir d'un autre modèle. Mettre à jour la roadmap et les findings à chaque décision ; conserver les résultats négatifs pour éviter de refaire les mêmes essais.
