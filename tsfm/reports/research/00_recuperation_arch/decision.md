# Décision : première expérience de la campagne Timestral-5M

**Date.** 2026-11-30.

**Choix.** La supervision multi-origines (expérience 01) passe avant l'encodeur à deux résolutions.

## Données disponibles

Les 13 runs d'architecture du 2026-11-27 sont p8, p8_s1, p32, p32_s1, gate, gate_s1, anchor, anchor_s1, causal, causal_s1, dense05, dense10 et dense25. Ils ont tourné sur les VMs tsfm-arch-a et tsfm-arch-b, qui ont ensuite été supprimées sans rapatriement. Au 2026-11-30, il n'existe ni VM ni disque sur Nebius, ni copie locale ou dans les dossiers Codex. Les poids, les CSV GIFT et les rapports de suites de ces runs sont donc **perdus**.

L'utilisateur a consulté ces résultats avant la suppression. Son témoignage du 2026-11-30 : « arch a et b […] ça a apporté rien ». Aucun des variants ne présentait de gain sur N3. Ce témoignage n'a pas de valeur chiffrée vérifiable. Les runs utiles à la décision (causal ×2, dense10, p8, p32) sont relancés avec la même recette. Leurs résultats appariés seront ajoutés ici et marqués comme vérification.

## Application de la règle fixée dans manifest.json

- `resolution_supported` exige un gain de p8 ou de p32 sur les suites long_context, multi_seasonal et seasonal. Selon le témoignage, ce n'est pas le cas.
- L'encodeur à deux résolutions ne passe en premier que si `resolution_supported` est vrai **et** `aux_supported` est faux. Ce n'est pas le cas ici, quelle que soit la valeur de `aux_supported`.
- **La supervision multi-origines est donc retenue**, conformément à la priorité du protocole. Le résultat des reruns ne peut pas inverser ce choix, sauf si p8 ou p32 montrait finalement un gain ciblé. Dans ce cas, l'expérience 02-résolution serait avancée juste après 01.

Le bras causal du protocole est retiré de l'expérience 01. L'auxiliaire réencode des préfixes réellement tronqués et normalisés indépendamment. Il ne dépend donc pas d'un masque causal, et un masque causal seul n'aurait de toute façon pas suffi : la normalisation utilise tout l'historique. Les détails sont dans `../01_multi_origines/manifest.json`.
