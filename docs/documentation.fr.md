[English](documentation.md) | **Français**

# Documentation technique

## Le chemin des données

Dans un premier temps, on répartit les photos dans quatre listes : `train`, `val`, `pool` et `test`. Ces listes sont enregistrées dans le dépôt, pour que n'importe qui puisse refaire l'expérience avec les mêmes images.

```mermaid
flowchart LR
    photos["Photos,<br/>réparties en listes"]
    bank["Banque de mémoire<br/>des zones saines"]
    scores["Score et carte<br/>de chaque image"]
    threshold["Seuil"]
    metrics["Mesures"]

    photos -->|train| bank
    photos -->|val, pool, test| scores
    bank -->|comparaison| scores
    scores -->|val| threshold
    scores -->|pool, test| metrics
    threshold --> metrics
```

PatchCore étudie ensuite les pièces saines de `train` et garde en mémoire les zones les plus représentatives : c'est sa **banque de mémoire**. Pour chaque nouvelle photo, il compare chaque zone à la plus ressemblante de la banque, ce qui donne une **carte d'anomalie** (où se trouve le problème) et un **score** (à quel point la pièce est anormale).

Il faut ensuite définir à partir de quel score on rejette une pièce. Ce **seuil** est réglé sur les pièces de `val`, qui sont saines elles aussi mais que PatchCore n'a pas encore étudiées.

Les vrais défauts, eux, n'arrivent qu'à la fin, dans `pool` et `test`, puisqu'on cherche à développer un système de détection de défaut *qui n'a pas de défauts sur lesquels s'appuyer*. Ils ne servent **jamais à entraîner PatchCore ni à régler le seuil**.

## Le découpage des images

Chaque liste a un rôle précis : `train` sert à apprendre, `val` à régler le seuil, `pool` à regarder de vrais défauts pendant le développement et `test` à mesurer le résultat final.

*Exemple de `metal_nut` :*

```mermaid
flowchart LR
    train_good["Dossier d'entraînement<br/>220 saines"]
    test_folder["Dossier de test<br/>22 saines<br/>93 défectueuses"]
    train_good --> train["train<br/>198 saines"]
    train_good --> val["val<br/>22 saines"]
    test_folder --> pool["pool<br/>29 défectueuses"]
    test_folder --> test["test, scellé<br/>22 saines<br/>64 défectueuses"]
```

Le choix des images qui vont dans `val` et `pool` repose sur le hasard, mais avec une **seed fixe** afin de toujours retomber sur le même découpage. Pour `pool`, on prend un tiers de chaque type de défaut, pour qu'ils soient tous représentés.

Pour `metal_nut` et `screw`, les deux catégories de la comparaison finale, **le test est scellé** : le code refuse de le charger tant qu'on ne l'a pas déverrouillé volontairement. Sinon, à force de regarder les résultats, on finirait par choisir les réglages qui marchent sur ces photos en particulier, et *le résultat ne serait plus représentatif*.

## PatchCore

Le principe de PatchCore est assez simple : *si une zone ne ressemble à rien de ce qu'on a vu sur des pièces saines, alors c'est probablement un défaut*.

Pour faire cette comparaison, on utilise **WideResNet-50**, un réseau déjà entraîné. Il découpe chaque image en 1 024 zones, qui sont toutes décrites par 1 536 nombres. On ne touche pas à ce réseau qui vient de l'extérieur : rien n'est entraîné, PatchCore se contente de mémoriser.

Pour éviter de garder toutes les zones, ce qui serait beaucoup trop lourd alors que la plupart se ressemblent, on en garde seulement **10 %**. On choisit celles qui sont les plus éloignées entre elles pour avoir une représentativité maximale de tout ce qui peut être vu. Cette sélection constitue le **coreset**.

Quand on étudie une image, on regarde à quel point chaque zone est éloignée de sa voisine la plus proche dans le coreset. Si elle est très éloignée (très différente) de ce qui lui ressemble le plus, c'est probablement une anomalie. On garde comme score de l'image celui de sa zone la plus anormale, donc *un seul défaut peut suffire à rejeter une pièce*.

Pour vérifier que le code fonctionne bien, on l'a comparé au PatchCore d'anomalib. Sur une même banque, les résultats sont **identiques à 0,0001 près** sur les 2 images testées.

## Les mesures

Un seul chiffre ne suffit pas pour juger le modèle, donc on en utilise plusieurs, qui répondent chacun à une question :

| Mesure | Question | Moyenne |
| --- | --- | --- |
| AUROC image | Une pièce défectueuse a-t-elle un score plus haut qu'une pièce saine ? | 0,983 |
| AUROC pixel | Même question, pixel par pixel | 0,978 |
| AP pixel | Les pixels signalés sont-ils vraiment des défauts ? | 0,557 |
| AUPRO | Chaque défaut est-il bien couvert, même petit ? | 0,925 |
| Défauts manqués | Combien de pièces défectueuses sont acceptées ? | 4 % |
| Fausses alertes | Combien de pièces saines sont rejetées ? | 16 % |

*Moyennes sur les 13 catégories dont le test n'est pas scellé.*

L'**AUROC pixel** est à prendre avec des pincettes : comme la plupart des pixels sont normaux, elle reste élevée même avec beaucoup de fausses alertes. L'**AP pixel** est beaucoup plus sévère, et montre que PatchCore trouve les défauts, mais *les délimite assez mal*.

Chaque résultat est donné avec un **intervalle de confiance**, puisque certaines catégories ont très peu d'images. Par exemple, `toothbrush` n'a que 12 pièces saines, donc l'AUROC image peut varier de 0,806 à 1,000.

## Le seuil

Le seuil est réglé pour laisser passer environ **99 % des pièces saines de `val`**. En théorie, on devrait donc avoir très peu de fausses alertes, mais ce n'est pas ce qu'on observe sur `wood` :

| Planches | Score médian | Rejetées (score de 33,9 ou plus) |
| --- | --- | --- |
| Saines, mises de côté (`val`) | 31,2 | 1 sur 25 |
| Saines, test | 34,0 | 12 sur 19 |
| Défectueuses | 61,2 | 60 sur 60 |

Les planches défectueuses sont très bien séparées des autres, donc le modèle fonctionne bien. Le problème vient des planches saines du test, qui ont des scores un peu plus hauts que celles de `val`, ce qui crée un **décalage de distribution** dont on ignore l'origine.

En usine, il faudrait donc *régler le seuil sur des pièces prises dans les conditions réelles*, et le vérifier dès que ces conditions changent.

## Refaire les résultats

Une fois le projet installé et les données téléchargées (voir le [README](../README.fr.md)), deux séries de commandes suffisent. Un GPU est conseillé : les résultats publiés ont été calculés sur Kaggle.

Les 13 catégories dont le test n'est pas scellé :

```bash
uv run python scripts/train.py experiment=part1 model=patchcore data=mvtec_unsealed "split=[val,pool,test]"
uv run python scripts/evaluate.py data=mvtec_unsealed "split=[val,pool,test]"
```

`metal_nut` et `screw`, avec trois seeds et sans toucher au test :

```bash
uv run python scripts/train.py --multirun experiment=part1 model=patchcore data=metal_nut,screw seed=0,1,2 "split=[val,pool]"
uv run python scripts/evaluate.py "data.categories=[metal_nut,screw]" "split=[val,pool]"
```

Les métriques sont écrites dans `outputs/metrics/`. Si le calcul est interrompu, il suffit de relancer la même commande : *les étapes déjà terminées sont sautées*.

De petits écarts sont normaux d'une machine à l'autre. Sur `screw`, le simple fait de changer de seed fait varier l'AUROC image de **0,974 à 0,991**.
