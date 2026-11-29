# TSFM — journal de toutes les expériences

État au 2026-11-29. Toutes les expériences suivent l'approche 1 : données synthétiques générées
à la volée, aucune donnée réelle à l'entraînement. Les runs sont dans `runs/approach1/` (non
versionnés) et les rapports dans `reports/gift_eval/approach1/` et `reports/suites/` (versionnés).

> **Nettoyage du dépôt (2026-11-29).** Le code ne garde que le modèle E0 et ses variantes
> encore en test. Le code des expériences rejetées a été retiré : modèles V0 / V1 / V2, JEPA E1,
> générateurs G10 à G13, augmentations TiRex, pondérations de perte, AMP, configs
> `train_v0` … `train_v5`, `train_v7`, `train_v1_aug`, `train_h1`, `train_g9` … `train_g13`,
> et les scripts de lancement de `approaches/`. Ce journal y renvoie encore : tout ce code est
> dans le tag git **`pre-cleanup`** (`git checkout pre-cleanup`). `configs/train_v6.yaml` hérite
> maintenant directement de `data_v1.yaml`, avec une config effective identique. Le lanceur
> `run_jepa.sh` est devenu `scripts/run_experiment.sh`.

**Métrique principale :** GIFT-Eval, rel. MASE = moyenne géométrique sur les 97 configs de
MASE / MASE de Seasonal Naive (plus bas = meilleur, < 1 bat Seasonal Naive). On donne aussi
short / medium / long et la rel. WQL (CRPS, recalculée par `scripts/analyze_gift.py --summary`).
Les scores `_sym` utilisent le *symmetric averaging* à l'inférence (on prévoit x et −x, puis
on moyenne). C'est le défaut depuis le 2026-11-13.

**Références officielles :** Seasonal Naive 1.000 · Naive 1.270 · chronos_bolt_small 0.822 ·
Timestral-5M 0.705 · Timestral-28M 0.678.

**Probe d'ancrage du niveau** (`scripts/probe_anchoring.py`) : sur des random walks
synthétiques, MAE à 1 pas / MAE naive (1.0 = parfait, car le naive est optimal). On le donne
aux contextes 128 / 512 / 1024.

---

## 0. Tableau récapitulatif

| run | modèle | params | données | épisodes | GIFT all | short | med | long | WQL | RW probe (128/512/1024) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| v0 | V0 (point) | 5.17M | train_v0 | 0.5M | 1.103 | 0.987 | 1.237 | 1.312 | 0.894 | — |
| v1 | V1 (quantiles) | 6.64M | train_v0 | 0.5M | 1.096 | 0.977 | 1.252 | 1.295 | 0.746 | — |
| v1_long | V1 | 6.64M | train_v1 | 4M | 1.011 (sym 0.963) | 0.874 | 1.068 | 1.117 | 0.682 (sym 0.677) | 1.09 / 1.13 / 1.18 |
| v1_gpu_8h | V1, bf16 | 6.64M | train_v1 | 30M | 0.966 (sym 0.927) | 0.836 | 1.032 | 1.092 | 0.660 (sym 0.651) | ~1.29 (L=1024) |
| abl_harmonic | V1 + loss 1/h | 6.64M | train_v1 | 4M | 0.971 | 0.852 | 1.125 | 1.182 | 0.688 | 1.06 |
| abl_naive_scale | V1 + poids naive-scale | 6.64M | train_v1 | 4M | 1.029 | 0.933 | 1.146 | 1.193 | 0.732 | — |
| abl_aug | V1 + augmentations TiRex | 6.64M | train_v1_aug | 4M | 1.023 | 0.912 | 1.176 | 1.203 | 0.736 | — |
| v2_3h | V2 (future tokens) | 5.26M | train_v2 | 10M | 1.009 | 0.999 | 1.014 | 1.031 | 0.698 | 2.42 |
| jepa_e0 | E0 (pas de JEPA) | 4.25M | train_v2 | 4M | 0.895 | 0.863 | 0.925 | 0.955 | 0.632 | 1.14 / 1.06 / 1.06 |
| jepa_e1 | E1 (+JEPA) | 4.28M | train_v2 | 4M | 0.911 | 0.866 | 0.953 | 0.994 | 0.640 | 1.09 / 1.08 / 1.10 |
| jepa_e0_30m | E0 | 4.25M | train_v2 | 30M | 0.891 | 0.861 | 0.909 | 0.953 | 0.619 | 1.17 / 1.04 / 1.05 |
| jepa_e0_v3b | E0 | 4.25M | train_v3 | 4M | 0.892 | 0.856 | 0.931 | 0.954 | 0.615 | 1.13 / 1.05 / 1.07 |
| jepa_e0_v4 | E0 | 4.25M | train_v4 (supprimée) | 4M | 0.914 | 0.897 | 0.919 | 0.952 | 0.640 | 2.17 / 1.67 / 1.65 |
| jepa_e0_v5 | E0 | 4.25M | train_v5 | 4M | 0.891 | 0.884 | 0.878 | 0.923 | 0.624 | 1.98 / 1.41 / 1.32 |
| **jepa_e0_v6** | **E0** | **4.25M** | **train_v6** | **4M** | **0.865** | **0.846** | **0.874** | **0.908** | **0.603** | 1.19 / 1.07 / 1.08 |
| jepa_e0_v7 | E0 | 4.25M | train_v7 | 4M | 0.894 | 0.875 | 0.903 | 0.938 | 0.627 | 1.25 / 1.07 / 1.12 |
| jepa_e0_v7b | E0 + loss 1/√h | 4.25M | train_v6 | 4M | 0.879 | 0.859 | 0.889 | 0.922 | 0.613 | 1.61 / 1.45 / 1.33 |
| jepa_e0_v6 `_fh` (3 seeds) | E0, inférence full-horizon | 4.25M | train_v6 | 4M | 0.855 ± 0.014 | 0.822 | 0.885 | 0.918 | 0.598 | 1.02 / 1.01 / 1.04 |
| jepa_e0_n1 `_fh` (2 seeds) | E0 + MAD/asinh | 4.25M | train_v6 | 4M | 0.820 | 0.782 | 0.860 | 0.885 | 0.565 | 1.02 / 1.02 / 1.04 |
| jepa_e0_n2 `_fh` (2 seeds) | E0 + mean/std | 4.25M | train_v6 | 4M | 0.819 | 0.789 | 0.838 | 0.883 | 0.574 | 1.02 / 1.03 / 1.05 |
| jepa_e0_n3 `_fh` (2 seeds) | E0 + mean/std + asinh | 4.25M | train_v6 | 4M | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 1.03 / 1.03 / 1.05 |
| jepa_e0_n4 `_fh` | E0 + dernière valeur/\|Δx\| | 4.25M | train_v6 | 4M | 0.936 | 0.899 | 0.978 | 0.995 | 0.640 | 1.03 / 1.02 / 1.03 |
| **jepa_e0_n3_long `_fh` (2 seeds)** | **N3 + post-entraînement long** | **4.25M** | **train_v6 → train_long** | **4M + 1M** | **0.790** | **0.765** | **0.807** | **0.842** | **0.552** | — |

v0 et v1 sont en non-sym. Pour v1_long et v1_gpu_8h, la colonne « all » donne les deux, et les
colonnes short/med/long sont en sym. À partir des ablations, tous les scores sont en sym.
Le meilleur résultat actuel est **jepa_e0_n3_long : 0.790 sur 2 seeds** (0.792 / 0.787, contexte
2048), soit N3 (mean/std + asinh, 0.796) post-entraîné 1M épisodes sur des contextes jusqu'à 8192
(voir Phase 5). Références précédentes : N3 à 0.796, v6 à 0.855 ± 0.014 sur 3 seeds (Phase 0).

---

## 1. Socle commun

### 1.1 Données synthétiques (communes à toutes les versions)

Générées à la volée par les workers du DataLoader, avec des espaces de seeds disjoints pour
train / val_id / val_ood / test_syn.

**Familles de générateurs :**

| id | famille | contenu |
|---|---|---|
| G1 | `trend_seasonal` | tendance + saisonnalités classiques (style ForecastPFN), 0 à 3 harmoniques, damping |
| G2 | `complex_periodic` | formes d'onde : sine, square, sawtooth, triangle, asymmetric_cycle, pulse_train, multi_period (chirp en holdout), modulation de fréquence |
| G3 | `gaussian_process` | GP à noyaux composés (KernelSynth) : RBF, Matérn, Periodic, RQ, Linear, White, au plus 4 noyaux ; Cholesky exacte jusqu'à 512 points, Random Fourier Features (384) au-delà |
| G4 | `autoregressive` | AR/ARMA stables (PACF + Levinson-Durbin), random walks, mean reversion, bruit blanc ; φ(AR1) ∈ [−0.95, 0.95] |
| G5 | `regime_sde` | SDE à changements de régime (OU, drift, stochastic vol type Heston, jump diffusion, GBM) |
| G6 | `events_counts` | intermittent demand, count process, spikes, level shifts, promotions (bursts en holdout) |
| G7 | `composite` | compositions non linéaires : additive, modulée, hétéroscédastique, trend_noise, time_warp |
| G8 | `calendar_seasonal` | (à partir de v3) cycles calendaires imbriqués (5T : jour 288 / semaine 2016, H : 24 / 168, D : 7 / 365.25, 10S : P = 360) avec profils non sinusoïdaux (solar, business, two_peaks, pulse, trapezoid) |

**Autres éléments du pipeline :**
- Augmentations : avec probabilité 0.45, au plus 3 opérations parmi sign_flip, noise,
  outliers, scale et offset. Scale et offset sont en fait sans effet, car la normalisation les
  annule.
- Données manquantes : 70 % de séries complètes, 20 % avec trous épars, 10 % avec trous en
  blocs.
- Normalisation : médiane/MAD calculée sur l'historique visible uniquement.

**Holdouts** (`configs/holdout_v1.yaml`, suites de validation figées) :
- val_id : 5000 séries.
- val_ood_noise : bruit extrême.
- val_ood_period : bande P/L ∈ [0.10, 0.14], exclue de l'entraînement jusqu'à v2.
- val_ood_horizon : horizon 384.
- val_short_context : contextes de 32 à 64 points.
- val_ood_kinds : chirp et bursts.
- val_ood_relation : cointégration en multivarié.
- Suites test_syn_* : réservées au rapport final.

Le checkpoint `best.pt` est choisi sur la MASE de val_id.

### 1.2 Évolution des distributions d'entraînement

| config | hérite de | contextes | horizons | mix (G1/G2/G3/G4/G5/G6/G7/G8) | autre |
|---|---|---|---|---|---|
| data_v0 | — | 128/256/512/1024 (.15/.25/.40/.20) | 24/48/96/192 (.20/.25/.35/.20) | .15/.10/.15/.15/.20/.10/.15/— | patch 32, min 32 points observés |
| data_v1 | — | idem | idem | idem | holdouts exclus (bande P/L, chirp, bursts, cointégration) + multivarié 2 à 4 canaux (curriculum 10→40 %) |
| train_v0 | data_v1 | idem | idem | idem | multivarié désactivé (univarié pur) |
| train_v1 | train_v0 | **32/64**/128/256/512/1024 (.10/.10/.15/.20/.30/.15) | idem | idem | min 16 points observés |
| train_v1_aug | train_v1 | idem | idem | idem | sans scale/offset ; TiRex : amplitude modulation 0.5, censoring 0.5, spike injection 0.05 |
| train_v2 | train_v1 | 32→**2048** (.06/.08/.10/.14/.20/.22/.20) | 24/48/96/192/**336/720/1024** (.10/.12/.18/.18/.14/.16/.12) | idem | — |
| train_v3 | train_v2 | idem | idem | .12/**.05**/.10/.13/.20/.10/.10/**.20** | ajoute G8 ; supprime l'exclusion de la bande P/L |
| train_v4 | train_v3 | idem | idem | train_v3 + générateur `web_cloud` (10 %) | config et générateur supprimés depuis |
| train_v5 | train_v3 | idem | idem | .12/**.10**/.10/**.11**/**.17**/.10/.10/.20 | calendar_seasonal 0.2.0 (10S, P = 360, trapèze) |
| train_v6 | train_v5 | idem | idem | .10/.10/.08/**.13**/**.20**/.09/.10/.20 | sde/AR remis aux parts de v3 |
| train_v7 | train_v6 | idem | idem | .08/.10/.06/**.15**/**.24**/.07/.10/.20 | encore plus de « random walk like » |

### 1.3 Entraînement (commun sauf mention contraire)

- AdamW, lr 1e-3, warmup linéaire de 500 pas puis cosine jusqu'à 0.1 × lr.
- Weight decay 0.1 (sauf sur les normes et les biais), grad clip 1.0, batch 64, seed 0.
- Évaluation sur val_id tous les 1000 pas (20 batches).
- 4M épisodes = 62 500 pas.
- Perte :
  - V0 : MAE.
  - V1 et suivants : pinball sur 9 quantiles (0.1 à 0.9, ceux de la CRPS de GIFT-Eval),
    moyennée sur les positions.
  - JEPA : moyennée d'abord par série (`loss_reduction: series`).
- Matériel :
  - v0, v1 : CPU.
  - v1_long : environ 5 h, environ 225 ep/s.
  - v1_gpu_8h, ablations, v2_3h, jepa_e0/e1 : RX 6800 XT en local (ROCm, 12 workers).
  - À partir de jepa_e0_30m : Nebius L40S preemptible (44 workers, environ 2400 à 2700 ep/s,
    environ 25 min pour 4M épisodes).
- fp32 partout, sauf v0/v1 (amp sur CPU) et v1_gpu_8h (bf16). Le bf16 s'est révélé être la
  cause de l'ancrage cassé : à partir de là, tous les runs utilisent `--no-amp`.

---

## 2. Architectures

### 2.1 V0 / V1 — Patch Transformer encoder-only (`src/tsfm/models/patch_v0.py`, retiré, tag `pre-cleanup`)

```
canaux TARGET, historique seul          [N, L]
-> patches de 32 (valeurs ++ masque)    [N, P, 64]
-> embedding MLP résiduel (hidden 384)  [N, P, 192]
-> 8 x (RMSNorm, attention 3 têtes + RoPE, RMSNorm, SwiGLU 768), bidirectionnel
-> dernier patch d'historique -> RMSNorm -> tête MLP résiduelle (hidden 768) -> 192 x Q
```

- d_model 192, 8 couches, 3 têtes, FFN 768, max_horizon 192.
- Au-delà de 192 pas, la prévision se fait par **rollout** : la médiane est réinjectée comme
  historique.
- V0 : point forecast (Q = 1), perte MAE. 5.17M paramètres.
- V1 : 9 quantiles, perte pinball, quantiles triés à l'inférence. 6.64M paramètres.

### 2.2 V2 — future tokens (Chronos-2 / Timestral DHF-like)

- V1 + un token appris par patch futur, ajouté après l'historique.
- Attention complète entre tous les tokens. Chaque token futur est décodé en un bloc de
  32 × Q.
- max_horizon 1024 en une seule passe, sans rollout. 5.26M paramètres.

### 2.3 JEPA E0 / E1 (`src/tsfm/models/jepa.py`)

```
canaux TARGET, historique seul           [N, L]
-> patches de 16 (valeurs ++ masque)     [N, P, 32]
-> embedding MLP résiduel + encodeur     6 x Block, bidirectionnel -> h [N, P, 192]
-> prédicteur sur [RMSNorm(h) ; K queries futures]   3 x Block      -> z_hat [N, K, 192]
-> tête par patch : 16 pas x 9 quantiles, direct jusqu'à 1024 (pas de rollout)
```

- d_model 192, 3 têtes, FFN 512, embed hidden 384, head hidden 384.
- **Ancrage explicite :** médiane = dernière valeur observée + offset appris (un random walk
  n'a besoin que d'un offset nul).
- Les autres quantiles sont obtenus à partir de la médiane avec des largeurs softplus
  cumulées, donc ils ne se croisent jamais.
- **E0** (`use_jepa: false`) : perte de prévision seule. 4.25M paramètres.
- **E1** (`use_jepa: true`) : ajoute un encodeur cible, copie EMA de l'embedding et de
  l'encodeur (momentum de 0.996 à 1.0, schedule cosine), sans gradient.
  - Il lit historique + vrai futur. Ses sorties aux positions futures, après layer norm,
    servent de cibles à `jepa_proj(z_hat)` (smooth L1, poids 0.1).
  - Il n'est pas utilisé à l'inférence. 4.28M paramètres, sans compter l'encodeur cible.

---

## 3. Expériences dans l'ordre

### V0 — baseline (`v0`, 2026-11-11)
- **Archi** V0 · **Données** train_v0 · **Train** 500k épisodes, CPU, MAE.
- **Résultat** 1.103 (short 0.987 / med 1.237 / long 1.312). Bat Seasonal Naive sur 51 des
  97 configs.
- Points faibles :
  - m4_yearly : contexte d'environ 29 points, sous le minimum d'entraînement de 128.
  - bizitobs 10S.
  - Horizons longs, à cause du rollout.
- La val_id baissait encore à la fin : le modèle est sous-entraîné.

### V1 — quantiles (`v1`, 2026-11-12)
- **Archi** V1 (9 quantiles) · **Données** train_v0. Note : pas train_v1 ·
  **Train** 500k épisodes, CPU, pinball.
- **Résultat** 1.096 / WQL 0.746.
- Couverture [q0.1, q0.9] de 78 % sur val_id, mais seulement 66 % sur val_ood_horizon (effet
  du rollout).
- Conclusion : le goulot d'étranglement est la précision du point (contextes courts, horizons
  longs), pas la tête quantile.

### V1 long — contextes courts (`v1_long`, 2026-11-12)
- **Archi** V1 · **Données** train_v1 (ajout des contextes 32 et 64) ·
  **Train** 4M épisodes, environ 5 h.
- **Résultat** 1.011 / WQL 0.682. En sym : 0.963 / 0.677.
- Bat Seasonal Naive sur 61 des 97 configs ; 80 configs s'améliorent par rapport à V1.
- m4_yearly passe de 1.832 à 0.957 : les contextes courts règlent ce cas.
- Régressions : bitbrains 5T, electricity/H/long, ett2/W/short.

### V1 GPU 8h — plus de volume (`v1_gpu_8h`, 2026-11-13)
- **Archi** V1 · **Données** train_v1 ·
  **Train** 30M épisodes (468 750 pas), RX 6800 XT, bf16, environ 1280 ep/s, 6.6 h.
- **Résultat** 0.966. **Premier score sous 1.0.** En sym : 0.927 / WQL 0.651.
- Diagnostic :
  - Ancrage cassé : RW 1-step à 1.29× le naive. Cause identifiée ensuite : le bf16.
  - Un contexte long pénalise les séries non stationnaires (m4_weekly 3.70 à L = 1024
    contre 2.27 à L = 128).
  - L'écart avec Timestral-5M grandit avec l'horizon (rollout au-delà de 192).
  - Les pires configs sont les hautes fréquences (10S, 5T, 10T, 15T, H).
- Le symmetric averaging fait passer de 0.966 à 0.927 sans réentraînement. Il est adopté par
  défaut.

### Ablations phase 1 (2026-11-13, recette v1_long, 4M épisodes, fp32, scores sym ; référence v1_long sym 0.963)

| run | changement | résultat | verdict |
|---|---|---|---|
| abl_harmonic | poids d'horizon 1/h | 0.971 (short 0.852, mieux ; med/long pires) ; RW 1.06 | non retenu |
| abl_naive_scale | poids par série 1/(MAE naive) | 1.029 | non retenu |
| abl_aug | sans scale/offset + augmentations TiRex | 1.023 | non retenu |

Leçon annexe : en fp32, le probe RW vaut 1.13, contre 1.29 en bf16. Tous les runs GPU
suivants sont en `--no-amp`.

### V2 — future tokens (`v2_3h`, 2026-11-13)
- **Archi** V2 (future tokens, max_horizon 1024) · **Données** train_v2 (horizons jusqu'à
  1024, contextes jusqu'à 2048) · **Train** 10M épisodes, GPU fp32, environ 2.5 h.
- **Résultat** 1.009 (short 0.999 / med 1.014 / long 1.031).
- Medium et long sont meilleurs qu'en V1 (plus de dérive due au rollout), mais **l'ancrage
  s'effondre** : RW à 2.42×.
- Bug rencontré : des poids passaient à inf, à cause des copies H2D non bloquantes sous ROCm.
  Corrigé.
- Abandonné au profit de JEPA, avec ancrage explicite.

### JEPA E0 vs E1 (2026-11-24, 4M épisodes chacun, train_v2, GPU local)
- **jepa_e0** : 0.895 / WQL 0.632. Nouveau meilleur score, et il bat V1 entraîné sur 30M
  épisodes (0.927).
  - RW 1.14 / 1.06 / 1.06 : ancrage réparé.
  - m4 n'est plus pénalisé par les contextes longs.
- **jepa_e1** : 0.911 / WQL 0.640. Moins bon sur GIFT (il ne fait mieux que sur 40 des 97
  configs).
  - Pourtant meilleur sur toutes les suites synthétiques (val_id 1.381 contre 1.443).
  - **JEPA aide in-distribution mais nuit au transfert.**
  - Pas de collapse : std des cibles de 0.59 à 0.48.
  - Débit environ 620 ep/s, contre environ 2060 pour E0.
- Décision : on garde E0.

### Volume de données (`jepa_e0_30m`, 2026-11-25, Nebius L40S)
- E0, train_v2, **30M épisodes**.
- **Résultat** 0.891 / WQL 0.619, contre 0.895 à 4M : **le volume n'est pas le goulot**. On
  itère ensuite à 4M (environ 25 min par run).
- Tests à l'inférence, sans réentraînement :
  - last.pt : 0.895.
  - Ensemble de contextes 256 / 1024 / 2048 : 0.910, pire.
  - Contexte 2048 : 0.891, identique.
  - C'est une impasse.

### Saisonnalité calendaire (`jepa_e0_v3b`, train_v3)
- Ajout de G8 `calendar_seasonal` (20 %), complex_periodic réduit à 5 %, suppression de
  l'exclusion de la bande P/L.
- Première version abandonnée : les cibles normalisées étaient extrêmes. Elle a été corrigée
  (daylight 0.62 à 0.75, bases pulse/business ≥ 0.15 à 0.2).
- **Résultat** 0.892 / WQL 0.615.
- Gains sur les cibles visées :
  - us_births D : 0.95 → 0.66.
  - solar H : 1.30 → 1.06.
  - fréquence H : 0.877 → 0.849.
  - fréquence D : 0.794 → 0.758.
- En revanche, **10S s'effondre** (1.263 → 1.665), et W et A empirent.

### Générateur web/cloud (`jepa_e0_v4`, train_v4)
- train_v3 + générateur `web_cloud` (dérive bruitée non saisonnière, bursts), 10 %. Les parts
  sde et AR baissent à 0.17 / 0.11.
- **Résultat** 0.914. RW 2.17 : l'ancrage est cassé, et 10S monte à 1.84.
- Générateur et config supprimés.
- Leçon : les vraies séries bizitobs 10S sont des fenêtres horaires en trapèze à plateau sur
  base peu bruitée. **Il faut regarder les vraies séries cibles avant de concevoir un
  générateur.**

### Trapèze 10S (`jepa_e0_v5`, train_v5)
- complex_periodic remis à 10 % + calendar_seasonal 0.2.0 (10S, P = 360, trapèze). sde et AR
  restent à 0.17 / 0.11.
- **Résultat** 0.891 (short 0.884 / med **0.878** / long **0.923**, les meilleurs medium et
  long jusque-là).
- 10S passe de 1.665 à 1.176.
- Mais RW 1.98 : l'ancrage est cassé et short se dégrade.

### Ancrage via la part random-walk (`jepa_e0_v6`, train_v6) — meilleur mix de données, base de toutes les phases suivantes
- v5 avec regime_sde 0.20 et autoregressive 0.13.
- **Résultat 0.865** (short 0.846 / med 0.874 / long 0.908), WQL 0.603, RW 1.19 / 1.07 / 1.08.
- Hypothèse confirmée : l'ancrage est très sensible à la part de données de type random walk
  (sde + AR). Il ne faut jamais la réduire.

### Plus de random walk (`jepa_e0_v7`, train_v7)
- sde 0.24 / AR 0.15, au détriment de trend_seasonal, du GP et des events.
- **Résultat** 0.894 (short 0.875 / med 0.903 / long 0.938), RW 1.25. Pire que v6 sur tous
  les horizons.

### Pondération d'horizon 1/√h (`jepa_e0_v7b`, train_v6)
- v6 + `--loss-weighting inv_sqrt` (w_h = 1/√h : à H = 1024, les 24 premiers pas portent
  environ 15 % du poids).
- **Résultat** 0.879 (short 0.859 / med 0.889 / long 0.922), RW 1.61. Pire que v6.

### Phase 0 — audit : décalage du nombre de queries futures (2026-11-26, pas de réentraînement)
- **Bug :** à l'entraînement, `horizon` = H_max du batch, donc K = ceil(H_max / 16) queries
  futures pour toutes les séries. Avec 12 % d'horizons à 1024 et un batch de 64, K = 64 dans
  99.97 % des batches.
- À l'inférence, on demandait `prediction_length` : K = 1 à 4 pour les configs short.
- Le prédicteur est bidirectionnel sur [historique ; queries] : l'historique dépend donc de K,
  et le modèle était évalué hors de son régime d'entraînement.
- **Sonde** `scripts/probe_horizon.py` (single pass ; MASE des premiers pas, H exact →
  H = 1024 tronqué) :
  - val_id : 2.26 → 2.08 ;
  - m4_hourly : 2.47 → 1.83 ;
  - m4_weekly : 5.15 → 2.47 ;
  - us_births/M : 1.76 → 1.29.
- **Correctif à l'inférence :** `model_predictor(full_horizon=True)` / `eval_gift.py
  --full-horizon` (suffixe `_fh`) demande toujours `max_horizon` puis tronque.
- **jepa_e0_v6, même checkpoint :** **0.843** (short **0.811** / med 0.868 / long 0.907),
  WQL **0.591**, au lieu de 0.865 / 0.603. 23 configs sur 97 restent pires que Seasonal Naive.
- **Probe RW en full-horizon :** **1.02 / 1.01 / 1.04**, au lieu de 1.19 / 1.07 / 1.08.
  - Une grande partie de « l'ancrage cassé » mesuré jusqu'ici venait de ce décalage (le probe
    demande H = 1, donc K = 1).
  - Les probes RW des runs précédents sont donc à réinterpréter.
  - Les écarts entre runs (1.19 à 1.61) reflètent peut-être surtout la sensibilité de chaque
    modèle à K, plutôt que l'ancrage lui-même.
- Les scores GIFT des runs précédents (tous sans `_fh`) restent comparables entre eux, mais
  pas avec les nouveaux. `run_jepa.sh` (aujourd'hui `scripts/run_experiment.sh`) utilise maintenant `--full-horizon` pour GIFT et pour
  le probe.

**Réévaluation `_fh` des checkpoints existants** (mêmes poids, aucun réentraînement) :

| run | avant (all) | `_fh` all | short | med | long | WQL | RW `_fh` (128/512/1024) | RW avant (L=128) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| v4 | 0.914 | 0.865 | 0.817 | 0.917 | 0.949 | 0.604 | 1.04 / 1.03 / 1.06 | 2.17 |
| v5 | 0.891 | 0.852 | 0.818 | 0.876 | 0.923 | 0.597 | 1.03 / 1.03 / 1.04 | 1.98 |
| v6 | 0.865 | 0.843 | 0.811 | 0.868 | 0.907 | 0.591 | 1.02 / 1.01 / 1.04 | 1.19 |
| v7 | 0.894 | 0.871 | 0.837 | 0.901 | 0.937 | 0.611 | 1.04 / 1.09 / 1.17 | 1.25 |
| v7b (1/√h) | 0.879 | **0.841** | **0.796** | 0.887 | 0.922 | **0.590** | 1.02 / 1.04 / 1.06 | 1.61 |

Conclusions révisées :
- **L'ancrage n'était cassé dans aucun run JEPA** : en `_fh`, le RW reste entre 1.02 et 1.06
  partout, sauf v7 à L = 1024. Les écarts de 1.2 à 2.2 venaient de la sensibilité de chaque
  checkpoint au faible nombre de queries.
- L'hypothèse « baisser sde/AR casse l'ancrage » (v4/v5 → v6) est donc **fausse**. v6 reste
  meilleur que v5 (0.843 contre 0.852), mais l'écart est petit et reste à comparer au bruit
  entre seeds.
- v4 (générateur web_cloud) n'est plus catastrophique : 0.865, contre 0.852 pour v5. Il est
  moins bon, mais pas de façon spectaculaire.
- v7 (plus de sde/AR) reste le moins bon de la série.
- **v7b (perte 1/√h) devient ex-aequo avec v6** (0.841 contre 0.843). Il est meilleur sur
  short (0.796) et moins bon sur med/long. Le rejet de la pondération 1/√h est à revoir.

### Phase 0 — variance entre seeds de v6 (§5.1, Nebius L40S preemptible, 2026-11-26)
- Même recette que v6 (train_v6, 4M épisodes). `--seed` ne change que l'initialisation : le
  flux de données est identique.
- **jepa_e0_v6_s1** : la loss d'entraînement est quasi identique à celle de seed 0 (médianes
  +0.5 à 0.8 %), mais :
  - `best.pt` donne **1.019** en GIFT `_fh` (RW 1.15 / 1.66 / 2.13) ;
  - `last.pt` donne **0.853** (short 0.823 / med 0.880 / long 0.908), RW 1.03 / 1.02 / 1.05.
- **Cause : sélection de `best.pt` hors régime.** L'éval périodique demandait l'horizon de la
  val_id, qui plafonne à 192 (≤ 12 queries au lieu de 64). Cette mesure est bruitée et décorrélée
  de GIFT, et elle a retenu un mauvais checkpoint intermédiaire.
  - Ce n'est pas lié au padding (vérifié : prédictions identiques avec ou sans left-padding).
  - Ce n'est pas lié aux reprises après préemption (seed 1 est mauvais en val_id dès les
    premières évals).
- **Correctif :** `evaluate_suite(full_horizon=True)` est le nouveau défaut, et les évals
  périodiques passent `horizon = max(H, max_horizon)`.
- Pour seed 0, `last.pt` = `best.pt` = 0.843.
- **Variance due à l'init, `last.pt` contre `last.pt` :**

| seed | GIFT `_fh` | short | med | long | WQL | RW (128/512/1024) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.843 | 0.811 | 0.868 | 0.907 | 0.591 | 1.02 / 1.01 / 1.04 |
| 1 | 0.853 | 0.823 | 0.880 | 0.908 | 0.600 | 1.03 / 1.02 / 1.05 |
| 2 | 0.870 | 0.831 | 0.908 | 0.940 | 0.602 | 1.03 / 1.02 / 1.02 |
| **moyenne ± écart-type** | **0.855 ± 0.014** | 0.822 | 0.885 | 0.918 | 0.598 | |

- **Seed 0 était un tirage favorable.** La référence honnête pour v6 est 0.855 ± 0.014, avec
  seulement 3 seeds et l'init seule. Un écart mesuré sur un seul seed doit donc dépasser environ 0.03
  (2σ) pour être crédible. Sinon, il faut plusieurs seeds par variante, ou des comparaisons
  appariées par config.
- Avec cette grille de lecture, v4 / v5 / v6 / v7 / v7b (0.841 à 0.871, un seul seed chacun)
  sont **tous dans le bruit**. Aucune conclusion des runs v4 à v7b n'est solide.
- Le palier 1 (< 0.85) n'est pas atteint de façon robuste : seule la moyenne compte.
- **Le test apparié par config ne remplace pas les seeds.** `scripts/analyze_gift.py --compare`
  (bootstrap sur les 97 configs), calibré sur les trois seeds de la même recette :
  - seed 1 contre seed 0 : 1.011 [1.002, 1.023] ;
  - seed 2 contre seed 0 : 1.032 [1.019, 1.047] ;
  - seed 2 contre seed 1 : 1.020 [1.010, 1.031].

  Les intervalles excluent 1 alors que la recette est identique. Le bruit d'init est un
  décalage global du modèle, et le bootstrap par config ne le voit pas.
- **Protocole retenu :** au moins 2 seeds par variante, et on compare les moyennes. Avec
  σ ≈ 0.014 par run, l'erreur-type d'une différence entre deux moyennes de 2 seeds est
  d'environ 0.014 : il faut un écart d'au moins 0.03 pour conclure.

### Phase 1 — normalisations N1 à N4
- Les normalisations sont faites **côté modèle** (`JepaConfig.normalization`, presets
  `jepa_e0_n1` à `jepa_e0_n4`). Le batch arrive normalisé en median/MAD, puis le modèle
  re-normalise chaque série à partir de son historique visible : `u = T((z − m) / s)`.
  - Une re-normalisation affine d'une normalisation affine équivaut exactement à cette
    normalisation appliquée à la série brute.
  - La perte pinball est calculée dans l'espace du modèle (`quantiles_model`), puis
    `sinh` et l'inverse affine ramènent les quantiles vers l'espace d'éval. T est
    monotone, donc les quantiles commutent avec T.
  - N1 = median/MAD + asinh · N2 = mean/std · N3 = mean/std + asinh · N4 = dernière valeur /
    mean |Δx|.
  - Ancrage conservé : la médiane vaut la dernière valeur observée dans l'espace du modèle.
- Tests (`tests/models/test_jepa.py`) :
  - monotonie, sorties finies, aucune fuite du futur ;
  - équivariance affine (N2, N4) ;
  - ancrage, aller-retour entre espaces ;
  - les presets ne diffèrent de E0 que par la normalisation (même nombre de paramètres).
- Smoke test local de 300 pas : loss finie pour les quatre variantes. Pour N4, la loss et la
  norme du gradient sont plus élevées (cibles longues en unités de pas) : à surveiller.

**Résultats** (train_v6, 4M épisodes, Nebius L40S, GIFT `_fh` + sym, `best.pt` choisi avec
l'éval périodique corrigée) :

| variante | seed 0 | seed 1 | moyenne | short | med | long | WQL | RW (128/512/1024, seed 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v6 (median/MAD), 3 seeds | 0.843 | 0.853 | 0.855 ± 0.014 | 0.822 | 0.885 | 0.918 | 0.598 | 1.02 / 1.01 / 1.04 |
| N1 MAD + asinh | 0.820 | 0.820 | 0.820 | 0.782 | 0.860 | 0.885 | 0.565 | 1.02 / 1.02 / 1.04 |
| N2 mean/std | 0.820 | 0.817 | 0.819 | 0.789 | 0.838 | 0.883 | 0.574 | 1.02 / 1.03 / 1.05 |
| **N3 mean/std + asinh** | **0.796** | **0.796** | **0.796** | **0.768** | **0.815** | **0.854** | **0.556** | 1.03 / 1.03 / 1.05 |
| N4 dernière valeur / mean \|Δx\| | 0.936 | — | 0.936 | 0.899 | 0.978 | 0.995 | 0.640 | 1.03 / 1.02 / 1.03 |

(La colonne seed 1 de v6 donne seed 1 ; seed 2 = 0.870.)

- **N3 = 0.796 sur les 2 seeds** : c'est **sous l'objectif principal de la roadmap (< 0.800)**,
  avec 4.25M paramètres et 4M épisodes.
  - Gain de 0.059 sur la moyenne de v6, sur les trois horizons à la fois. Le gain est
    nettement plus grand que le bruit entre seeds.
  - 15 configs sur 97 restent pires que Seasonal Naive (24 pour v6).
- **asinh et mean/std s'additionnent :** chacun apporte environ 0.035, et N3 environ 0.06.
  asinh aide surtout les horizons courts et la WQL, mean/std surtout les horizons moyens.
- **Les modèles normalisés sont beaucoup plus stables d'un seed à l'autre :** l'écart entre
  seeds est de 0.000 à 0.003, contre 0.027 pour v6. La compression des cibles extrêmes rend
  l'optimisation plus reproductible.
- **N4 est rejeté** (0.936, environ 6σ moins bon). En unités de |Δx|, les cibles à horizon long
  explosent et dominent la perte. Le seed 1 n'a pas été lancé pour économiser le run.
- Pires configs restantes pour N3, par part du gap avec Timestral-5M : bizitobs_l2c/5T/long,
  solar/10T/short, ett2/W/short, m4_hourly/H/short, bizitobs_l2c/5T/medium et
  jena_weather/H/long.
- **Nouvelle référence : jepa_e0_n3 (0.796).** Les phases suivantes (données, échantillonnage
  des horizons, etc.) partent de ce preset.

### Phase 2/3 — H1 (horizons courts) et G9 (SARIMA-2)
Les deux expériences partent de la référence `jepa_e0_n3` et ne changent qu'une variable chacune.

- **H1** (`configs/train_h1.yaml`, roadmap §8.1) : train_v6 avec des horizons tirés
  uniformément dans des plages `{1-16: .15, 17-32: .20, 33-64: .20, 65-128: .15, 129-256: .10,
  257-512: .08, 513-1024: .12}`. 55 % des horizons sont ≤ 64, contre 0 % ≤ 16 et 22 % ≤ 48 dans
  v6.
  - Le support des plages `"lo-hi"` a été ajouté à `dataset._draw`. Avec des clés fixes, le
    flux aléatoire est conservé : les épisodes de train_v6 sont identiques bit à bit (vérifié
    par hash).
  - Seule la distribution des tâches change, pas la pondération de la perte.
- **G9** (`src/tsfm/data/generators/sarima.py`, `configs/train_g9.yaml`, roadmap §7.2) :
  - **Base :** partie ARIMA(p,d,q) normalisée + g × saisonnalité stochastique de période s
    (g ~ log-U(0.3, 5)).
    - D = 1 : marche aléatoire saisonnière à innovations lissées le long du cycle, à partir
      d'un profil lisse. Le motif dérive.
    - D = 0 : AR/MA saisonnier autour du profil.
  - **Compositions SARIMA-2 :** additive ou multiplicative, avec une seconde période.
    Innovations gaussiennes, Student-t, Laplace ou asymétriques.
  - C'est une paramétrisation à nous, inspirée de SarSim : le papier n'a pas été reproduit.
  - **Première version rejetée avant tout entraînement :** un SARIMA pur avec D = 1 fait de
    chaque phase une marche aléatoire indépendante. On obtient du bruit qui grandit, sans
    saison visible (vu sur les tracés).
  - **Audit §7.7 :** 1 300 enregistrements/s, 100 % de valeurs finies, max |z| futur normalisé
    médiane 3.1 / p95 7.8 / p99 10.9 (le plus bas des familles ; regime_sde a un p99 de 71).
  - **Mix :** 10 % de SARIMA, pris proportionnellement aux familles non protégées
    (trend_seasonal, complex_periodic, GP, events, composite : 0.47 → 0.37). AR, SDE et
    calendar sont inchangés.
- Smoke tests de 300 pas avec N3 : loss finie, environ 800 ep/s en local.

**Résultats** (jepa_e0_n3, 4M épisodes, Nebius L40S, GIFT `_fh` + sym) :

| run | seed 0 | seed 1 | short | med | long | WQL | RW (128/512/1024, seed 0) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N3 (référence, train_v6) | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 1.03 / 1.03 / 1.05 | — |
| N3 + H1 (horizons courts) | 0.809 | 0.809 | 0.771 | 0.841 | 0.885 | 0.563 | 1.01 / 1.01 / 1.01 | **rejeté** |
| N3 + G9 (SARIMA 10 %) | 0.797 | 0.796 | 0.762 | 0.826 | 0.865 | 0.560 | 1.03 / 1.04 / 1.06 | **neutre** |

- **H1 est rejeté** (+0.013 sur les 2 seeds, alors que le bruit de N3 est de 0.001).
  - Même les horizons courts ne gagnent presque rien (0.771 contre 0.768). Medium et long se
    dégradent nettement.
  - Le probe RW passe à 1.01 : la prédiction à 1 pas est mieux apprise, mais ça ne se traduit
    pas sur GIFT.
  - Hypothèse : avec la perte moyennée par série, des tâches courtes fournissent moins de
    supervision par épisode, et le modèle apprend moins de structure de long terme.
  - C'est le troisième échec d'une approche « mettre l'accent sur les horizons courts »
    (1/h, 1/√h, puis H1). Le retard sur les horizons courts ne vient pas d'un manque de
    supervision courte.
- **G9 est neutre** (0.797 / 0.796).
  - Il gagne un peu sur les horizons courts (0.762 contre 0.768) et perd sur medium/long
    (0.826 / 0.865 contre 0.815 / 0.854). Les deux effets se compensent.
  - La perte sur medium/long vient probablement des 10 % retirés aux autres familles
    (trend_seasonal, complex_periodic, GP).
  - Le générateur est conservé dans le code (testé, désactivé par défaut). Un mix à 5 %, ou
    pris sur d'autres familles, reste à tester s'il y a une hypothèse précise.

### Phase 5 — post-entraînement en contexte long (roadmap §10)
- **Code :**
  - `TrainConfig.init_from` : repart des poids d'un checkpoint (la config de modèle doit être
    identique), avec un optimiseur et un schedule neufs ;
  - `configs/train_long.yaml` : train_v6 avec des contextes `{32-512: .30, 513-2048: .40,
    2049-4096: .20, 4097-8192: .10}`, tirés uniformément dans chaque plage ;
  - `sequence.bucket_contexts_per_batch` : chaque batch tire un seul bucket, avec la même loi
    marginale. Le padding est réduit d'environ 3× et le débit doublé ;
  - runner : variables `INIT`, `LR`, `WARMUP`, `MAXCTX`.
- **Recette :** on part de `jepa_e0_n3` (best.pt de chaque seed), 1M épisodes (15 625 pas),
  LR 3e-4, warmup 200. Environ 1 900 ep/s sur L40S, soit environ 9 min par run.
- **N3 sans post-entraînement, évalué en contexte 4096 : 1.081.** Le modèle ne sait pas
  exploiter un contexte qu'il n'a jamais vu.
- **Témoin :** même post-entraînement sur train_v6 (contextes ≤ 2048), pour séparer l'effet
  « plus de budget » de l'effet « contextes longs ».

| GIFT `_fh` + sym | seed 0 | seed 1 | moyenne | short | med | long | WQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| N3 (ctx 2048) | 0.796 | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 |
| témoin : + 1M ép. ctx ≤ 2048 (éval ctx 2048) | 0.793 | 0.797 | 0.795 | 0.766 | 0.815 | 0.853 | 0.554 |
| **+ 1M ép. contextes longs, éval ctx 2048** | 0.792 | 0.787 | **0.790** | 0.765 | 0.807 | 0.842 | — |
| + 1M ép. contextes longs, éval ctx 4096 | 0.791 | 0.787 | 0.789 | 0.766 | 0.805 | 0.838 | — |
| + 1M ép. contextes longs, éval ctx 8192 | 0.792 | 0.788 | 0.790 | 0.769 | 0.802 | 0.837 | 0.553 |
| + contextes longs, ctx adapté (short 2048, med/long 8192) | 0.790 | 0.785 | 0.7875 | 0.765 | 0.802 | 0.837 | 0.551 |

- **Le budget supplémentaire seul (témoin) n'apporte rien** : 0.795 contre 0.796.
- **Entraîner sur des séries longues apporte environ 0.005**, sur les 2 seeds. Le gain se
  concentre sur medium et long (environ −0.01 / −0.015), et il existe **même avec une éval en
  contexte 2048**. Voir des séries longues améliore le modèle au-delà de l'accès à un long
  contexte à l'inférence.
- Évaluer en contexte 4096 ou 8192 apporte encore un peu sur medium et long, mais coûte un peu
  sur short.
  - Le contexte adapté à l'horizon donne 0.7875. Mais cette règle a été choisie en regardant
    GIFT (risque de surapprentissage du benchmark) : elle est à valider sur des suites
    synthétiques avant de la retenir.
- **Nouvelle référence : `jepa_e0_n3` + post-entraînement long** (`runs/approach1/jepa_e0_n3_long*`),
  0.790 en contexte 2048 ou 8192.

### §13 — suite de validation par capacité (holdout_v2)
- `configs/holdout_v2.yaml` définit 12 suites figées, chacune dans un namespace `val_ood/v2_*`
  (graines disjointes de l'entraînement et de holdout_v1). Base : priors de train_v6,
  augmentations coupées (sauf heavy_tailed). Les suites :
  - `random_walk`, `ar`, `seasonal`, `multi_seasonal`, `regime_shift`, `intermittent` ;
  - `heavy_tailed` (sauts, outliers) ;
  - `short_context` (16-64), `short_horizon` (1-16) ;
  - `long_context` (4096-8192), `long_horizon` (720-1024) ;
  - `external` (SARIMA G9, une famille absente du mix d'entraînement).
- `scripts/eval_suites.py` : MASE médiane par suite, comparée aux baselines, plus la couverture
  [q0.1, q0.9]. Agrégat : moyenne géométrique sur les suites de MASE / MASE seasonal naive.
  Single pass, full-horizon. Option `--max-context` (troncature de l'historique dans
  `evaluate_suite`).
- **Références :**

| suite | snaive | meilleure baseline | v6 | N3 | témoin post | N3 + long (ctx 2048) | N3 + long (ctx 8192) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 1.009 | 0.735 | 0.747 | 0.739 | 0.741 | 0.742 | 0.742 |
| external (SARIMA) | 1.496 | 1.202 | 1.109 | 0.993 | 0.981 | 0.974 | 0.974 |
| heavy_tailed | 2.199 | 1.649 | 1.617 | 1.537 | 1.537 | 1.562 | 1.562 |
| intermittent | 1.024 | 0.780 | 0.754 | 0.751 | 0.744 | 0.742 | 0.742 |
| long_context | 2.455 | 2.034 | 2.835 | 3.221 | 2.796 | **1.000** | 1.045 |
| long_horizon | 2.922 | 2.316 | 1.778 | 1.652 | 1.608 | 1.560 | 1.560 |
| multi_seasonal | 1.723 | 1.353 | 0.869 | 0.829 | 0.813 | 0.805 | 0.805 |
| random_walk | 5.583 | 4.509 | 5.406 | 5.347 | 5.386 | 5.447 | 5.447 |
| regime_shift | 4.210 | 3.237 | 3.745 | 3.888 | 3.826 | 3.848 | 3.848 |
| seasonal | 1.984 | 1.608 | 1.079 | 0.933 | 0.883 | 0.882 | 0.882 |
| short_context | 1.663 | 1.328 | 1.379 | 1.330 | 1.297 | 1.312 | 1.312 |
| short_horizon | 1.176 | 0.867 | 0.937 | 0.868 | 0.855 | 0.862 | 0.862 |
| **agrégat** | 1.000 | | 0.752 | 0.727 | 0.708 | **0.650** | 0.653 |

(Seed 0 pour chaque modèle. La troncature n'affecte que `long_context`, puisque les autres
suites ont L ≤ 2048.)

- **L'agrégat v2 classe les modèles comme GIFT** (v6 > N3 > témoin > N3 + long). La suite est
  donc utilisable pour piloter les décisions sans toucher à GIFT.
- **La règle de contexte adaptatif n'est pas validée.** Sur `long_context` (horizons
  96-720), N3 + long fait 1.000 en contexte 2048 contre 1.045 en 8192, alors que GIFT
  favorisait 8192 pour medium/long. Elle n'est pas retenue : le contexte 2048 reste le défaut.
- N3 non post-entraîné s'effondre sur des historiques de 4096 à 8192 points (3.22). Le
  post-entraînement long le ramène à 1.00, deux fois mieux que la meilleure baseline.
- **Faiblesses révélées :**
  - sur `random_walk` et `regime_shift`, tous les modèles font moins bien que la meilleure
    baseline (naive) en multi-pas : 5.4 contre 4.5, et 3.8 contre 3.2 ;
  - `short_context` est au niveau de la baseline ;
  - la couverture reste proche de 80 % partout, sauf `long_context` pour les modèles non
    post-entraînés (50 à 67 %).

### Phase 2 — générateurs G10 à G13 (roadmap §7.3 à 7.6, Nebius L40S preemptible, 2026-11-27)
- **Générateurs** (`src/tsfm/data/generators/`) :
  - G10 `causal.py` : graphes causaux ;
  - G11 `nonstationary_sde.py` : SDE à paramètres variables dans le temps ;
  - G12 `rhythms.py` : rythmes stochastiques ;
  - G13 `statistical.py` : ETS, espace d'état, Croston.
- **Mix** (`configs/train_g10..g13.yaml`) : même schéma que G9. Chaque générateur prend 10 %,
  retirés proportionnellement aux familles non protégées (0.47 → 0.37).
- **Recette :** jepa_e0_n3, 4M épisodes, 2 seeds par générateur, sans post-entraînement long.
  On compare donc à N3 et pas à N3 + long.

| run | seed 0 | seed 1 | moyenne | short | med | long | WQL | v2 (s0 / s1) | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| N3 (référence) | 0.796 | 0.796 | 0.796 | 0.768 | 0.815 | 0.854 | 0.556 | 0.727 / — | — |
| N3 + G10 (causal) | 0.808 | 0.807 | 0.808 | 0.777 | 0.827 | 0.872 | 0.563 | 0.715 / 0.701 | **rejeté** |
| N3 + G11 (SDE non stationnaires) | 0.812 | 0.808 | 0.810 | 0.784 | 0.825 | 0.866 | 0.567 | 0.695 / 0.728 | **rejeté** |
| N3 + G12 (rythmes) | 0.795 | 0.807 | 0.801 | 0.771 | 0.819 | 0.865 | 0.558 | 0.721 / 0.696 | neutre à négatif |
| N3 + G13 (ETS / Croston) | 0.806 | 0.804 | 0.805 | 0.772 | 0.830 | 0.871 | 0.563 | 0.707 / 0.720 | **rejeté** |

(short / med / long et WQL : moyenne des 2 seeds.)

- **Sur GIFT, aucun des quatre générateurs n'aide.** G10, G11 et G13 perdent environ 0.01 sur
  les 2 seeds, alors que N3 a un écart de 0.001 entre ses seeds. G12 égale N3 sur la seed 0,
  mais pas sur la seed 1 (0.807).
  - Comme pour G9, ce sont surtout medium et long qui perdent. Le coût vient probablement des
    10 % retirés à trend_seasonal, complex_periodic et GP.
  - G12 montre que l'écart entre seeds peut atteindre 0.012 dès qu'on change le mix : l'écart
    de 0.001 mesuré sur N3 ne s'applique pas à toutes les recettes.
- **Pas de gain ciblé non plus sur holdout_v2.** G11 ne fait pas mieux sur `regime_shift`
  (3.96 / 3.82 contre 3.89), et il dégrade `seasonal` (1.00 contre 0.93). G10 ne fait pas
  mieux sur `external` (1.00 contre 0.99).
- **L'agrégat v2 est bruité sur les modèles non post-entraînés.** Selon la seed, `long_context`
  va de 1.45 à 2.82 pour une même recette, et c'est lui qui fait bouger l'agrégat. Sur ces
  modèles, il faut lire l'agrégat sans `long_context`, ou avec plusieurs seeds.
- Les quatre générateurs ont été retirés du code au nettoyage du 2026-11-29 (tag `pre-cleanup`).

---

### En cours — 13 runs d'architecture sur N3 (Nebius, lancés le 2026-11-27, résultats pas encore rapatriés)
- Recette N3 (train_v6, 4M épisodes) avec un seul changement par run, puis GIFT `_fh`, holdout_v2
  et le probe RW. Référence : **N3 = 0.796 / 0.796** (pas les modèles post-entraînés à 0.790).
- Presets (`src/tsfm/models/__init__.py`) : `jepa_e0_n3_p8`, `_p32` (§11.1), `_gate` (§11.3),
  `_anchor` (§11.4), `_causal`, `_dense05` / `_dense10` / `_dense25` (§9.1), avec la seed 1 pour
  p8, p32, gate, anchor et causal.
- VMs `tsfm-arch-a` / `tsfm-arch-b` : elles s'éteignent seules à la fin de leur file. Pour
  rapatrier : les démarrer, vérifier `~/tsfm/runs/queue.log`, puis copier avec rsync
  `runs/approach1/jepa_e0_n3_{p8,p32,gate,anchor,causal,dense}*`, `reports/gift_eval/approach1/`
  et `reports/suites/`. Supprimer ensuite les VMs.
- **Règles fixées avant les résultats :** une variante n'est retenue que si les 2 seeds battent
  N3. Le DHF (§9.2) ne sera codé que si `causal` seul ne coûte presque rien. Pour dense, seule
  la meilleure pondération reçoit une seed 1.

## Couverture de la roadmap (état au 2026-11-29)

| § | expérience | statut | résultat |
|---|---|---|---|
| 5.1 | seeds de la référence | **fait** | v6 : 0.855 ± 0.014 ; modèles normalisés : écart ≤ 0.004 entre seeds |
| 5.2 | audit d'implémentation | **partiel** | bug du nombre de queries trouvé et corrigé (inférence + sélection de `best.pt`) ; normalisation sans fuite, padding, alignement des patches, symmetric averaging et agrégation vérifiés. Non vérifiés en détail : séries quasi constantes, précision basse |
| 5.3 | cohérence des horizons | **fait** | forte incohérence → `--full-horizon` (0.865 → 0.843 sans réentraînement) |
| 5.4 | analyse des échecs | **fait** | `scripts/analyze_gift.py` ; gap dominé par short (63 %), fréquences H et 5T |
| 6 | normalisations N1 à N4 | **fait** | N3 mean/std + asinh = 0.796 (retenu) ; N4 rejeté |
| 6 | log de la distribution des entrées normalisées | partiel | fait pour les générateurs (audit G9), pas en continu pendant l'entraînement |
| 7.2 | G9 SARIMA-2 | **fait** | neutre (0.797 / 0.796), pas dans le mix par défaut |
| 7.3 | G10 générateurs causaux | **fait** | rejeté (0.808 / 0.807) |
| 7.4 | G11 SDE non stationnaires | **fait** | rejeté (0.812 / 0.808) |
| 7.5 | G12 rythmes stochastiques | **fait** | neutre à négatif (0.795 / 0.807) |
| 7.6 | G13 priors statistiques (ETS, Holt…) | **fait** | rejeté (0.806 / 0.804) |
| 7.7 | audit qualité des générateurs | fait pour G9 | |
| 8.1 | échantillonnage d'horizons courts H1 | **fait** | rejeté (0.809) |
| 8.2 | ratio contexte / horizon | **pas fait** | |
| 8.3 | patches partiels | **pas fait** (audit) | |
| 9 | supervision dense / DHF | **en cours** (9.1 : causal, dense 0.05 / 0.10 / 0.25) | DHF selon le résultat de `causal` |
| 10 | post-entraînement en contexte long | **fait** (jusqu'à 8192) | 0.790, retenu ; témoin sans gain |
| 11.1 | patch size 8 / 32 | **en cours** | |
| 11.2 | multi-résolution | **pas fait** | |
| 11.3 | gated attention | **en cours** | |
| 11.4 | ancrage amélioré | **en cours** (anchor_mix) | |
| 11.5 | 19 ou 21 quantiles | **pas fait** | |
| 13 | suite de validation synthétique élargie | **fait** (holdout_v2, 12 suites) | a invalidé la règle de contexte adaptatif |
| 14 | E0_Combined / E0_Final | **pas fait** | combinaison actuelle : N3 + post-entraînement long |

---

## 4. Leçons et questions ouvertes

1. **Ancrage du niveau = facteur n°1 sur les horizons courts.** Ce qui le casse : le bf16, les
   future tokens sans ancrage explicite, et toute baisse de la part sde/AR. La médiane
   ancrée sur la dernière valeur (JEPA) le répare.
2. **La distribution des données compte plus que le volume** : 4M → 30M épisodes ne fait
   gagner que 0.004. Les gains viennent des générateurs ciblés (calendar, trapèze 10S).
3. **JEPA (E1) aide les suites synthétiques mais nuit au transfert vers GIFT.**
4. **Les pondérations de perte (1/h, 1/√h, naive-scale) et les augmentations TiRex n'ont jamais
   aidé.**
5. **Bruit entre runs non mesuré.** Le probe RW varie de 1.19 à 1.61 entre des runs voisins.
   La répétition de v6 avec la seed 1, qui devait le mesurer, n'a jamais été rapatriée. La VM
   Nebius était arrêtée, et elle a été supprimée avec son disque le 2026-11-26.
6. Il reste à combler l'écart avec Timestral-5M (0.705). Environ 63 % de cet écart vient des
   horizons courts, et les pires fréquences sont 10S, 5T, 10T, 15T et H.
