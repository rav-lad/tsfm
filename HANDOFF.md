# Reprise du travail (état au 2026-11-27, 14:35 UTC)

Note pour reprendre depuis une autre machine. La mémoire de Claude Code reste sur le PC fixe :
tout ce qu'il faut savoir est ici.

## En cours : 13 runs sur deux VMs Nebius

Tous les runs partent de zéro avec la recette N3 : train_v6, 4M épisodes, puis GIFT `_fh`,
holdout_v2 et le probe RW. Référence de comparaison : **N3 = 0.796 / 0.796** (2 seeds, écart
0.001). Les post-entraînés longs (0.790) ne sont pas comparables.

| VM | runs, dans l'ordre | fin prévue |
|---|---|---|
| `tsfm-arch-a` | p8, p8_s1, gate_s1, anchor, anchor_s1, dense25 | ≈ 19:00 UTC |
| `tsfm-arch-b` | p32, p32_s1, gate, causal, causal_s1, dense10, dense05 | ≈ 18:30 UTC |

- Noms des runs : `jepa_e0_n3_<variante>[_s1]`. Presets dans `tsfm/src/tsfm/models/__init__.py`.
- Code : commits `ce76c22` (P8, P32, Gate) et `17f8053` (causal, dense, anchor_mix).
- **Arrêt :** chaque VM s'éteint seule (`sudo shutdown`) à la fin de `~/tsfm/runs/queue.sh`.
  Un arrêt de secours est programmé à **22:30 UTC** sur les deux VMs. Une VM arrêtée ne coûte
  plus que son disque.
- Si une VM est préemptée (arrêtée avant la fin) : la redémarrer, puis relancer les lignes
  manquantes de `~/tsfm/runs_queue.txt`. `run_jepa.sh` reprend depuis `last.pt`.

## Récupérer les résultats

Pour ça, il faut le CLI Nebius (profil `Arno`, projet `project-e00pbvb8pr00b3txjz8efq`) et une
clé SSH autorisée sur les VMs. Aujourd'hui, seule la clé WSL du PC fixe l'est (utilisateur
`arnov`). Depuis un autre PC, il faut donc ajouter sa clé publique dans
`~/.ssh/authorized_keys` des VMs, ou bien récupérer les résultats depuis le PC fixe.

1. `nebius compute instance list` : les deux VMs doivent être `STOPPED`.
2. Les démarrer (`nebius compute instance start --id ...`). L'IP publique change à chaque
   démarrage : la relire avec `instance get`.
3. Vérifier `~/tsfm/runs/queue.log` : une ligne `end ... rc=0` par run, puis `queue done`.
4. Copier avec rsync, de la VM vers `tsfm/` en local :
   - `tsfm/runs/approach1/jepa_e0_n3_{p8,p32,gate,anchor,causal,dense}*`
   - `tsfm/reports/gift_eval/approach1/`
   - `tsfm/reports/suites/`
5. Supprimer les VMs (`nebius compute instance delete --id ...`, les disques partent avec).
6. Consigner les résultats dans `tsfm/reports/EXPERIMENTS.md`, avec une nouvelle section et les
   lignes 9 / 11.1 / 11.3 / 11.4 du tableau de couverture. Les scores sont :
   - GIFT : ligne `**jepa...**` de `reports/gift_eval/approach1/<run>_best_sym_fh.md` ;
   - WQL relatif : moyenne géométrique de WQL / WQL de `benchmarks/gift_eval/reference/Seasonal_Naive.csv` ;
   - v2 : ligne `aggregate` de `reports/suites/<run>.md`.

## Règles de décision (fixées avant les résultats)

- Une variante est retenue seulement si **les 2 seeds** battent N3. Le bruit de seed peut
  monter à 0.012 quand la recette change (G12).
- **DHF (§9.2) :** ne le coder que si `causal` seul coûte peu ou rien face à N3. DHF repose sur
  l'encodeur causal, et il faudra une normalisation par préfixe, sans fuite.
- **Dense :** seed 1 seulement pour le meilleur des poids 0.05 / 0.10 / 0.25.
- Agrégat v2 : la suite `long_context` est très bruitée sur les modèles sans post-entraînement
  long (1.45 à 2.82 selon la seed). Lire l'agrégat avec prudence.

## Consignes de travail

- **Rien de lourd en local** : entraînements, smoke tests, évals et même `pytest` tournent sur
  une VM Nebius. En local, on se limite à éditer le code et à utiliser git.
- Ne pas lancer de job GPU payant sans l'accord explicite de l'utilisateur.
- Une variable à la fois, 2 seeds, tout consigner dans `EXPERIMENTS.md`. Le plan est dans
  `roadmap.md` (§14 = file de priorité).
- VMs : L40S preemptible, `gpu-l40s-d` / `1gpu-48vcpu-288gb`, image `ubuntu24.04-cuda13.0`,
  `uv venv --python 3.13` puis `uv pip install -e . pytest`, `scripts/eval_gift.py --download`,
  `WORKERS=44`. La capacité L40S est parfois épuisée (NotEnoughResources).

## Pistes restantes après ce lot

- 8.3 : audit des patches partiels (éval seule, pas d'entraînement).
- 9.2 : DHF, selon le résultat de `causal`.
- 11.2 : multi-résolution, seulement si P8 et P32 ont des forces complémentaires.
- 11.5 : 19 / 21 quantiles.
- 14 : E0_Final, qui combine les variantes validées et le post-entraînement long.
- 8.2 (ratio contexte / horizon) : pas lancé. Contexte et horizon sont déjà tirés indépendamment,
  donc les quatre combinaisons sont couvertes. Un tirage par ratio serait une nouvelle hypothèse.
