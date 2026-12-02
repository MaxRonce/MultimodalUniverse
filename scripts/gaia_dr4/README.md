# Gaia DR4 XP sur Rusty

Ce pipeline construit `gaia_dr4_xp`, un catalogue HATS des spectres moyens BP/RP de Gaia DR4. Il publie `source_id`, `ra`, `dec`, les deux identifiants de base et les deux vecteurs de coefficients `float64` fournis par Gaia. Les positions proviennent de `AllSourceAstrometry` en ICRS à J2017.5. Les vecteurs gardent leur longueur et leur précision d’origine. Les premières sources sondées dans la tuile DZA `000` ont 51 coefficients BP et 55 RP. Le rapport du build donne la distribution des longueurs sur les données effectivement publiées. [Schéma XP DR4](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_xp_continuous_mean_spectrum.html) · [Inventaire Gaia DR4](https://www.cosmos.esa.int/web/gaia/dr4)

Les dix archives XP et l’archive de positions représentent **21,58 To bruts** d’après les en-têtes HTTP DZA. L’extraction du pipeline lit les colonnes utiles directement dans les membres Parquet des TAR. Réserver en plus de l’espace pour l’index de positions, les lots Parquet, le shuffle de HATS, le catalogue final et ses marges. La taille du HATS tout ciel reste à mesurer. [Miroir DZA](https://gaia.dzastro.de/)

## 1. Cloner le fork et installer l’environnement

Sur Rusty, utiliser Python 3.11 ou 3.12. Exécuter les commandes de soumission depuis la racine du clone.

```bash
export GAIA_DR4_ROOT=/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4
mkdir -p "$GAIA_DR4_ROOT/logs"
df -h "$GAIA_DR4_ROOT"

git clone --branch codex/gaia-dr4-xp --single-branch \
  https://github.com/MaxRonce/MultimodalUniverse.git \
  "$HOME/MultimodalUniverse-gaia-dr4"
cd "$HOME/MultimodalUniverse-gaia-dr4"

python3 --version
python3 -m venv "$GAIA_DR4_ROOT/.venv"
export GAIA_DR4_PYTHON="$GAIA_DR4_ROOT/.venv/bin/python"
"$GAIA_DR4_PYTHON" -m pip install -r hats-requirements.txt 'lsdb>=0.9,<0.10'
"$GAIA_DR4_PYTHON" -m scripts.gaia_dr4.build --help
```

Vérifier le quota du projet Polymathic en plus de l’espace du système de fichiers. Le venv, les entrées, les sorties et les checkpoints doivent être visibles depuis tous les nœuds du job. Ajouter les options de compte et de partition de l’allocation locale à `SLURM_OPTIONS` si nécessaire. [Documentation Flatiron](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html)

## 2. Vérifier le miroir et soumettre le pilote

```bash
SLURM_OPTIONS=()   # Exemple selon l’allocation : (--account=MON_COMPTE --partition=MA_PARTITION)
srun "${SLURM_OPTIONS[@]}" --time=00:10:00 --cpus-per-task=1 --mem=1G \
  bash scripts/gaia_dr4/download_rusty.sh plan pilot
bash scripts/gaia_dr4/download_rusty.sh plan full | tee "$GAIA_DR4_ROOT/logs/plan-full.tsv"
```

Le pilote XP affiche **9 437 757 440 octets**. Une taille distante indisponible sur le nœud de calcul indique que l’accès HTTPS au miroir sur le port 1095 reste à vérifier. Les transferts peuvent aussi être lancés depuis un nœud autorisé en utilisant le même dossier partagé.

Le pilote prend jusqu’à 50 000 lignes XP dans la tuile `000`. DZA fournit `AllSourceAstrometry` en une seule archive de **604,47 Go**. On en fait un index compact une seule fois, réutilisé ensuite en production. Les téléchargements du pilote et des positions sont sérialisés.

```bash
runner=scripts/gaia_dr4/slurm_rusty.sh
submit() {
  local job
  job=$(sbatch --parsable "${SLURM_OPTIONS[@]}" \
    --output="$GAIA_DR4_ROOT/logs/%x-%j.log" "$@") || return
  printf '%s\n' "${job%%;*}"
}

DL_PILOT=$(submit --job-name=gaia-dl-pilot --time=01:00:00 --mem=2G \
  "$runner" download pilot) &&
DL_POS=$(submit --job-name=gaia-dl-pos --dependency="afterok:$DL_PILOT" \
  --time=1-00:00:00 --mem=2G "$runner" download astrometry) &&
COORDS=$(submit --job-name=gaia-index-pos --dependency="afterok:$DL_POS" \
  --time=2-00:00:00 --cpus-per-task=4 --mem=24G "$runner" coordinates) &&
PREP_PILOT=$(submit --job-name=gaia-prep-pilot --dependency="afterok:$COORDS" \
  --time=01:00:00 --cpus-per-task=2 --mem=12G "$runner" prepare pilot) &&
HATS_PILOT=$(submit --job-name=gaia-hats-pilot --dependency="afterok:$PREP_PILOT" \
  --time=02:00:00 --cpus-per-task=4 --mem=24G "$runner" build pilot --debug) &&
printf 'Download XP %s\nDownload positions %s\nIndex %s\nPréparation %s\nHATS %s\n' \
  "$DL_PILOT" "$DL_POS" "$COORDS" "$PREP_PILOT" "$HATS_PILOT"
```

Après `COMPLETED`, lire le rapport et la taille réelle. Le build vérifie que LSDB retrouve une source préparée avec les mêmes coefficients.

```bash
sacct -j "$HATS_PILOT" --format=JobID,State,ExitCode,Elapsed
cat "$GAIA_DR4_ROOT/hats/gaia_dr4_xp_pilot/gaia-dr4-xp-build.json"
du -sh "$GAIA_DR4_ROOT/hats/gaia_dr4_xp_pilot"
```

## 3. Produire le HATS tout ciel

Les dix tâches de téléchargement tournent une à la fois, au débit maximal de 25 Mio/s utilisé dans les commandes DZA. Prévoir environ **9,5 jours de transfert brut** pour le jeu complet à ce débit, puis la préparation et le build. Ajuster les allocations au débit réseau, à la mémoire et aux contraintes des partitions disponibles. L’exemple démarre quatre tâches de projection simultanées et utilise un nœud pour HATS.

```bash
DL_XP=$(submit --job-name=gaia-dl-xp --array='1-10%1' \
  --time=2-00:00:00 --mem=2G "$runner" download array) &&
PREP_XP=$(submit --job-name=gaia-prep-xp --array='1-10%4' \
  --dependency="afterok:$DL_XP" --time=2-00:00:00 --cpus-per-task=4 --mem=32G \
  "$runner" prepare array) &&
HATS_FULL=$(submit --job-name=gaia-hats-full --dependency="afterok:$PREP_XP" \
  --time=2-00:00:00 --cpus-per-task=16 --mem=128G "$runner" build full) &&
printf 'Téléchargement %s\nPréparation %s\nHATS %s\n' "$DL_XP" "$PREP_XP" "$HATS_FULL"
```

Le build contrôle le nombre de lignes XP attendu, l’unicité des identifiants et le nombre de lignes du plus gros pixel. Si des positions sont absentes ou invalides, il s’arrête avec le nombre d’exclusions. Examiner les fichiers `work/full/prepared/part*/missing_positions.txt` et relancer `build full --allow-missing-positions` si ces exclusions sont acceptées pour l’entraînement. Les exclusions restent traçables dans les rapports.

## 4. Vérifier, reprendre et ouvrir avec LSDB

```bash
sacct -j "$DL_XP,$PREP_XP,$HATS_FULL" --format=JobID,State,ExitCode,Elapsed
cat "$GAIA_DR4_ROOT/hats/gaia_dr4_xp/gaia-dr4-xp-build.json"
du -sh "$GAIA_DR4_ROOT"/{raw/dza,index,work,hats}
```

- `raw/dza/` contient les TAR d’origine. Le téléchargement reprend les `.part` et vérifie la taille distante, la présence de Parquet et l’inventaire TAR. `manifests/` conserve les URL, les membres et les SHA-256 calculés localement. `download_rusty.sh verify full` recalcule les empreintes des onze fichiers sur le nœud qui exécute la commande.
- `index/positions/` contient les positions projetées, groupées par HEALPix d’ordre 4 encodé dans l’identifiant. `work/full/prepared/part*/` contient les lots XP et leurs rapports d’extraction. Une étape relancée réutilise ses sorties complètes avec les mêmes entrées. Les étapes de préparation incomplètes peuvent être relancées par archive. Les répertoires `_gaia_prepare_scratch/` gardent les essais incomplets pour inspection.
- `hats/gaia_dr4_xp/` contient le catalogue, la marge et le rapport final. Pour reprendre une ingestion interrompue, relancer `build full --resume` avec les mêmes chemins et paramètres de partition. Le writer garde son état sur Ceph. Un job bloqué par une dépendance `afterok` doit être resoumis avec la dépendance du job de remplacement.
- Pour utiliser un scheduler Dask multi-nœuds, démarrer des workers sur l’allocation et passer `--scheduler-file /chemin/partage/scheduler.json --workers N` à `build full`. Voir les exemples du dépôt pour la procédure de démarrage et le dimensionnement. [Guide HATS](../../docs/hats_integration.md) · [Dask et Slurm](../jades/CLUSTER.md)

```bash
"$GAIA_DR4_PYTHON" - <<'PY'
from os import environ
from pathlib import Path
import lsdb

collection = Path(environ['GAIA_DR4_ROOT']) / 'hats' / 'gaia_dr4_xp'
catalog = lsdb.open_catalog(collection, columns=['source_id', 'ra', 'dec', 'bp_coefficients', 'rp_coefficients'])
print(catalog.cone_search(45.0, 0.0, 60.0).head(3))
PY
```

Les données proviennent de la mission Gaia de l’ESA, traitées par le DPAC et distribuées ici par le DZA. [Crédit et conditions d’utilisation Gaia](https://www.cosmos.esa.int/web/gaia/data-users)
