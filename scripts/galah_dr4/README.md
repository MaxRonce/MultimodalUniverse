# GALAH DR4 pour MMU v1.6

Pour les chemins Ceph et les commandes SLURM de Polymathic, voir le [tutoriel Rusty](RUSTY.md).

Le pipeline récupère le catalogue officiel `allspec` et les spectres d'observation publics `single_fit_spectrum.fits` d'AAO Data Central. Il garde une ligne par observation disponible, avec les positions de `allspec`, les identifiants GALAH et Gaia, les flags et les tableaux spectraux. Ce produit est le spectre normalisé et corrigé en vitesse issu du fit individuel. Les FITS originaux de réduction à huit extensions et les coadditions `allstar` sont des produits distincts. [Article GALAH DR4, section 7.3](https://doi.org/10.1017/pasa.2025.26) · [Catalogue `allspec`](https://www.galah-survey.org/dr4/the_catalogues/)

## Pilote de bout en bout

Depuis la racine du dépôt, utiliser Python 3.11 et un espace de stockage persistant. Les chemins ci-dessous fonctionnent depuis un shell Bash.

```bash
python -m pip install -r hats-requirements.txt astropy
export GALAH_ROOT=/path/to/galah-dr4
python -m scripts.galah_dr4.download --root "$GALAH_ROOT/raw" --limit 16
python -m scripts.galah_dr4.build prepare --root "$GALAH_ROOT/raw" \
  --shards "$GALAH_ROOT/pilot/prepared" --limit 16
python -m scripts.galah_dr4.build hats --shards "$GALAH_ROOT/pilot/prepared" \
  --output "$GALAH_ROOT/pilot/hats" --name galah_dr4_pilot --debug
```

`--ids` permet de choisir des observations explicites. Employer la même sélection pour le téléchargement et la préparation.

## Production et dossier Hugging Face

Sans `--ids` ni `--limit`, les deux premières commandes parcourent les 1 085 520 lignes de `allspec`. Le téléchargement utilise 16 workers par défaut et affiche le débit en observations par seconde. Les fichiers et les réponses 404 sont conservés dans le cache local. Une erreur réseau ou HTTP autre que 404 qui persiste après les tentatives interrompt cette étape. La préparation exige un résultat de téléchargement pour chaque observation sélectionnée. Le rapport compte les produits absents. Aucune coupe de qualité n'est appliquée aux spectres disponibles.

Les FITS d'un pilote de quelques dizaines d'observations pèsent environ 0,5 Mo par observation, soit de l'ordre de 500 Go de FITS si cette taille se confirme sur l'ensemble du catalogue. Ce chiffre est une extrapolation. Il faut également prévoir l'espace des lots intermédiaires, de l'ingestion et du HATS final.

```bash
python -m scripts.galah_dr4.download --root "$GALAH_ROOT/raw"
python -m scripts.galah_dr4.build prepare --root "$GALAH_ROOT/raw" \
  --shards "$GALAH_ROOT/full/prepared"
python -m scripts.galah_dr4.build hats --shards "$GALAH_ROOT/full/prepared" \
  --output "$GALAH_ROOT/full/hats"
```

Le dossier à téléverser manuellement est `$GALAH_ROOT/full/hats/galah_dr4/` en entier, avec `collection.properties`, le catalogue principal, la marge, la fiche Hugging Face `README.md` et le rapport de build. L'ingestion emploie le writer MMU et contrôle la concordance des identifiants avec les lots préparés. Le rapport donne les effectifs observés. En cas d'interruption de HATS, répéter la troisième commande avec `--resume` sur les mêmes chemins. Prévoir de la place pour les FITS, les lots, l'espace de travail de l'ingestion et le HATS final. [Guide d'ingestion MMU](../../docs/hats_integration.md)
