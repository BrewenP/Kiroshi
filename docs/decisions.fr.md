[English](decisions.md) | **Français**

# Les décisions importantes

## PatchCore plutôt qu'un modèle plus récent

PatchCore ne demande aucun entraînement, il est assez court pour être recodé et on peut le vérifier face à anomalib. En revanche, ce n'est *plus le plus performant* : des modèles récents comme Dinomaly font mieux sur des jeux de données plus difficiles.

## Suivre anomalib plutôt que le code d'origine

Quand les deux diffèrent, on suit anomalib. On peut ainsi comparer les résultats **nombre par nombre**, ce qui est bien plus strict que de comparer deux moyennes. La comparaison complète n'a été faite que sur `bottle`.

## Ne pas recadrer les images

L'article de PatchCore coupe les bords des images. On ne le fait pas, car sur `screw` on perdrait **2,7 % des pixels de défaut**, et jusqu'à 54 % pour l'un d'eux. En échange, il y a 31 % de zones en plus à traiter.

## Comparer sur `metal_nut` et `screw`

D'après les résultats publiés, un modèle entraîné sur des défauts générés bat **DRAEM, une méthode de détection d'anomalie,** sur `metal_nut`, mais perd sur `screw`. Ce sont donc *deux cas opposés*, ce qui rend la comparaison plus intéressante. La limite est que PatchCore est déjà presque parfait sur `metal_nut` : il faudra surtout regarder les mesures par pixel.

## Régler le seuil sans aucun défaut

Le seuil vient uniquement de pièces saines, puisqu'on part du principe qu'on n'a pas de défauts. C'est plus réaliste, mais **plus fragile**, comme on l'a vu sur `wood`.

## Tirer des images au hasard, pas des pixels

Pour les intervalles de confiance, on retire au hasard des images entières. Les pixels d'une même image se ressemblent, donc les tirer séparément donnerait des intervalles *beaucoup trop optimistes*. Comme il y a peu d'images, les intervalles sont larges.
