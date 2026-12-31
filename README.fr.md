[English](README.md) | **Français**

# Kiroshi

## La problématique

La plupart des modèles de ML utilisent **l'apprentissage supervisé** : ils étudient des pièces saines en sachant qu'elles sont saines et des pièces défectueuses en sachant qu'elles sont défectueuses, pour pouvoir ensuite prédire à quelle catégorie appartient une nouvelle pièce.

Cependant, lorsqu'on a *uniquement des pièces saines* à disposition (par exemple dans l'industrie du luxe, où le volume de production est faible, ou à grande échelle quand la production est bien maîtrisée, donc peu ou pas de pièces défectueuses à disposition), le modèle doit faire de la **détection d'anomalie** pour identifier les pièces défectueuses, ce qui est nettement plus compliqué.

<br>

Le but du projet est donc de voir ce qui est le plus efficace pour répondre à cette problématique entre la **détection d'anomalie** (qu'on fait avec PatchCore) et la **génération de défauts artificiels** pour avoir des données d'entraînement de défauts, qui est la 2e étape du projet.

![Cinq pièces, le masque de leur défaut et la carte d'anomalie de PatchCore](docs/images/part1_examples.jpg)

*De haut en bas : l'image, le vrai défaut, la carte de PatchCore (plus c'est clair, plus c'est anormal).*<br>
*Trois défauts trouvés, un défaut manqué, une pièce saine rejetée à tort. Images : [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), (redimensionnées et annotées)*

## Résultats

Pour vérifier la qualité du PatchCore recodé, on le compare à celui d'anomalib, puisque c'est ce sur quoi on se base. On utilise l'**AUROC** pour regarder si PatchCore classe bien : elle donne *la probabilité qu'une pièce défectueuse ait un score d'anomalie plus haut qu'une pièce saine*.

On constate une AUROC de **0,983** pour le PatchCore du projet contre **0,980** publié par anomalib sur les mêmes catégories (écart probablement dû au hasard et aux réglages), donc le PatchCore fonctionne.

En revanche, on obtient en moyenne **4 % de défauts non détectés** et **16 % de pièces saines rejetées** : le modèle est donc un peu trop sévère, mais on pourrait se dire qu'il vaut mieux ce cas plutôt que l'inverse.

Le cas le plus net est la catégorie *wood*, où il détecte des anomalies sur **63 % des planches saines**.

En étudiant plus en détail ce qu'il se passe, on constate que le seuil a été réglé sur des planches mises de côté, légèrement différentes de celles utilisées pour le test. Il est donc **mal calibré**, ce qui crée de grosses erreurs.

Une des voies d'amélioration du projet serait donc de *régler le seuil sur des cas réels*.

Tous les résultats : [results/part1.md](results/part1.md).

Pour aller plus loin : [documentation technique](docs/documentation.fr.md) et [décisions importantes](docs/decisions.fr.md).

## Lancer le projet

Il faut Python 3.11 et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/BrewenP/Kiroshi.git
cd Kiroshi
uv sync --extra core --extra dev
uv run pytest

uv run python scripts/download_data.py
uv run python scripts/train.py experiment=part1 model=patchcore data=bottle "split=[val,pool,test]"
uv run python scripts/evaluate.py data=bottle "split=[val,pool,test]"
```

Les tests n'ont besoin ni des données ni d'un GPU. Les trois dernières commandes téléchargent les données, lancent PatchCore sur la catégorie `bottle`, puis écrivent les métriques dans `outputs/metrics/test/metrics.csv`.

Si le serveur de MVTec refuse le téléchargement, récupérer l'archive `mvtec_anomaly_detection.tar.xz` dans un navigateur, la placer dans `data/archives/`, puis relancer la commande.

## Limites

Le modèle a malgré tout ses limites.

PatchCore détecte mal les **éléments intervertis mais d'apparence normale**, puisqu'il se contente, pour chaque zone de l'image, de la comparer à la plus ressemblante dans sa banque d'entraînement, *sans regarder où elle se trouve*.

Ainsi, dans le 4e exemple de la figure (fils), il ne détecte pas les câbles intervertis.

De plus, on n'a pour l'instant aucune mesure de la **vitesse de détection** ni de la **mémoire requise**, ce qui serait nécessaire pour un déploiement réel dans une usine.

## Usage de l'IA

Ce projet a été réalisé avec **l'assistance d'une IA**, notamment pour les métriques, l'évaluation, les scripts et les tests.

Le **cœur de PatchCore** (extraction, coreset, calcul des scores) a été construit pas à pas, à partir d'un guide, afin de comprendre chaque étape, puisque la logique du projet repose dessus.

J'ai arbitré les décisions, les choix techniques et les orientations du projet.

## Licences

- Code : MIT, voir [LICENSE](LICENSE).
- MVTec AD : [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), sans usage commercial. Tout ce qui en est dérivé, dont la figure ci-dessus, suit la même licence.
- [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/), des textures prévues pour générer des défauts : recherche uniquement.
