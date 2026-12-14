# Gaia DR4 XP sur Rusty

Ce pipeline construit `gaia_dr4_xp`, un catalogue HATS des spectres moyens BP/RP de Gaia DR4. Il publie `source_id`, `ra`, `dec`, les deux identifiants de base et les deux vecteurs de coefficients `float64` fournis par Gaia. Les positions proviennent de `AllSourceAstrometry` en ICRS à J2017.5. Les vecteurs gardent leur longueur et leur précision d’origine. Les premières sources sondées dans la tuile DZA `000` ont 51 coefficients BP et 55 RP. Le rapport du build donne la distribution des longueurs sur les données effectivement publiées. [Schéma XP DR4](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_xp_continuous_mean_spectrum.html) · [Inventaire Gaia DR4](https://www.cosmos.esa.int/web/gaia/dr4)

Les dix archives XP et l’archive de positions représentent **21,58 To bruts** d’après les en-têtes HTTP DZA. L’extraction du pipeline lit les colonnes utiles directement dans les membres Parquet des TAR. Réserver en plus de l’espace pour l’index de positions, les lots Parquet, le shuffle de HATS, le catalogue final et ses marges. La taille du HATS tout ciel reste à mesurer. [Miroir DZA](https://gaia.dzastro.de/)

## 1. Cloner le fork et installer l’environnement

Sur Rusty, charger explicitement le module Python 3.11 et exécuter les commandes de soumission depuis la racine du clone. PyArrow 24 nécessite au moins Python 3.10. [Modules Rusty](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html) · [PyArrow 24](https://pypi.org/project/pyarrow/24.0.0/)

```bash
export GAIA_DR4_ROOT=/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4
mkdir -p "$GAIA_DR4_ROOT/logs"
df -h "$GAIA_DR4_ROOT"

git clone --branch codex/gaia-dr4-xp --single-branch \
  https://github.com/MaxRonce/MultimodalUniverse.git \
  "$HOME/MultimodalUniverse-gaia-dr4"
cd "$HOME/MultimodalUniverse-gaia-dr4"

module load python/3.11
command -v uv >/dev/null || module load uv
uv venv --python "$(command -v python3.11)" "$GAIA_DR4_ROOT/.venv-py311"
export GAIA_DR4_PYTHON="$GAIA_DR4_ROOT/.venv-py311/bin/python"
uv pip install --python "$GAIA_DR4_PYTHON" -r hats-requirements.txt 'lsdb>=0.9,<0.10'
"$GAIA_DR4_PYTHON" -m scripts.gaia_dr4.build --help
```

Vérifier le quota du projet Polymathic en plus de l’espace du système de fichiers. Le venv, les entrées, les sorties et les checkpoints doivent être visibles depuis tous les nœuds du job. Ajouter les options de compte et de partition de l’allocation locale à `SLURM_OPTIONS` si nécessaire. [Documentation Flatiron](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html)

## Télécharger depuis le CDN ESA

Le chemin ESA lit les Parquet officiels par requêtes HTTP Range. Il récupère les cinq champs XP et les trois champs astrométriques utiles, joint les positions aux coefficients par région HEALPix et écrit les lots prêts pour HATS. Sur deux fichiers sondés, ces champs représentent environ **1,6 To sur tout le ciel** par extrapolation des tailles de colonnes compressées. Le débit réel dépend du nombre de requêtes et de la concurrence. Le pilote affiche les octets lus et le débit de préparation. [XP ESA](https://cdn.gea.esac.esa.int/?prefix=Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/) · [Astrométrie ESA](https://cdn.gea.esac.esa.int/?prefix=Gaia/gdr4/All-source/AllSourceAstrometry/)

Pour lancer la préparation tout ciel dans un dossier temporaire dédié, exécuter ce bloc sur Rusty. Le script crée son propre environnement via `uv`, avec `get-pip.py` comme solution de repli. Il soumet 32 lots sur la partition partagée `genx`, avec quatre tâches simultanées au maximum et huit lectures par tâche. Le chemin du dossier et le numéro du job s’affichent à la soumission. [Partitions Rusty](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html) · [Environnements uv](https://docs.astral.sh/uv/pip/environments/) · [Installation pip](https://pip.pypa.io/en/stable/installation/)

```bash
cd "$HOME/MultimodalUniverse-gaia-dr4"
git pull --ff-only
module load python/3.11
bash scripts/gaia_dr4/submit_esa_rusty.sh
```

Depuis le clone sur Rusty, mettre à jour le code et l’environnement, puis soumettre le pilote de la région `000`. Le pilote traite au plus 50 000 spectres.

```bash
git pull --ff-only
export GAIA_DR4_ROOT=/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4
module load python/3.11
command -v uv >/dev/null || module load uv
export GAIA_DR4_PYTHON="$GAIA_DR4_ROOT/.venv-py311/bin/python"
test -x "$GAIA_DR4_PYTHON" || uv venv --python "$(command -v python3.11)" "$GAIA_DR4_ROOT/.venv-py311"
uv pip install --python "$GAIA_DR4_PYTHON" -r hats-requirements.txt 'lsdb>=0.9,<0.10'
mkdir -p "$GAIA_DR4_ROOT/logs"

ESA_PILOT=$(sbatch --parsable --partition=genx --job-name=gaia-esa-pilot \
  --time=02:00:00 --cpus-per-task=1 --mem=8G \
  --output="$GAIA_DR4_ROOT/logs/%x-%j.log" \
  --wrap='bash scripts/gaia_dr4/slurm_rusty.sh esa-prepare pilot && bash scripts/gaia_dr4/slurm_rusty.sh esa-build pilot --debug')
sacct -X -j "${ESA_PILOT%%;*}" --format=JobID,State,ExitCode,Elapsed
```

Le pilote publie `hats/esa/gaia_dr4_xp_pilot/` sous la racine Gaia. Après validation, lancer la production. L’exemple répartit les régions en 32 lots, avec jusqu’à deux tâches Slurm et quatre lectures concurrentes par tâche.

```bash
runner=scripts/gaia_dr4/slurm_rusty.sh
ESA_PREP=$(sbatch --parsable --partition=genx --job-name=gaia-esa-prep \
  --array='0-31%2' --time=12:00:00 --cpus-per-task=1 --mem=12G \
  --output="$GAIA_DR4_ROOT/logs/%x-%A_%a.log" \
  "$runner" esa-prepare full --shards 32 --workers 4) &&
ESA_HATS=$(sbatch --parsable --partition=gen --job-name=gaia-esa-hats \
  --dependency="afterok:${ESA_PREP%%;*}" \
  --time=2-00:00:00 --cpus-per-task=16 --mem=128G \
  --output="$GAIA_DR4_ROOT/logs/%x-%j.log" "$runner" esa-build full) &&
printf 'Préparation %s\nHATS %s\n' "$ESA_PREP" "$ESA_HATS"
```

Les inventaires officiels de tailles et de MD5 sont conservés dans `manifests/esa/`. Les rapports enregistrent les SHA-256 de ces inventaires, le nombre de régions et les octets effectivement lus. Les MD5 des fichiers complets restent ceux publiés par l’ESA, puisque seules certaines colonnes traversent le réseau. Les régions terminées dans `work/esa/full/prepared/` sont réutilisées lors d’une relance. Relancer les indices Slurm en échec avec le même `--shards 32`. Si une dépendance a échoué, resoumettre le build une fois toutes les régions prêtes. Le catalogue est publié dans `hats/esa/gaia_dr4_xp/`.

### Ajouter les quatre scalaires Gaia utilisés par AION-1

Le script réutilise la préparation ESA complète d’un run existant et son environnement Python. Il lit `source_id` avec `parallax` dans `AllSourceAstrometry` et les trois flux moyens dans `AllSourcePhotometry`. La jointure gauche par `source_id` garde toutes les sources XP, avec les valeurs manquantes de Gaia et les identifiants sans correspondance comptés séparément dans le rapport. La parallaxe est en mas et les flux en électrons par seconde. [Entrées AION-1](https://github.com/PolymathicAI/AION) · [Astrométrie ESA](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_all--source_catalogues/ssec_dm_all_source_astrometry.html) · [Photométrie ESA](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_all--source_catalogues/ssec_dm_all_source_photometry.html)

```bash
cd "$HOME/MultimodalUniverse-gaia-dr4"
git pull --ff-only
module load python/3.11
bash scripts/gaia_dr4/submit_aion_rusty.sh "$ESA_RUN" "$MMU_ROOT"
```

`ESA_RUN` est le dossier `esa-tmp.*` qui contient `work/esa/full/prepared/`. `MMU_ROOT` est le répertoire de la version MMU. Le script soumet la jointure avec 32 lectures ESA simultanées au maximum, puis le build HATS avec marge de 10″. Après validation, il publie atomiquement `Gaia_dr4_aion` à côté de `Gaia_dr4`. Prévoir de la place sur Ceph pour `work/esa/full-aion/prepared`, le catalogue enrichi et le scratch HATS. Les fichiers `aion-join.job.id` et `aion-build.job.id` se trouvent dans `ESA_RUN`, avec les logs dans `logs/`. En cas d’échec, relancer la même commande une fois les anciens jobs terminés. La jointure réutilise les régions validées et le build reprend le checkpoint HATS disponible. Le rapport final `gaia-dr4-xp-build.json` inclut les comptes `rows`, `missing_positions`, `scalar_nulls` et `scalar_unmatched_ids`.

### Compléter Gaia_dr4_aion avec les mouvements propres et les mesures de qualité

Depuis le clone sur Rusty, mettre à jour le code, puis lancer la jointure et le build.

```bash
git pull --ff-only
module load python/3.11
bash scripts/gaia_dr4/submit_aion_rusty.sh "$ESA_RUN" "$MMU_ROOT" --quality
```

Cette étape réutilise les spectres et les quatre scalaires de `work/esa/full-aion/prepared/`. Les seules colonnes lues sur le CDN sont `source_id` et les 16 nouveaux champs définis dans `AION_QUALITY_FIELDS`, issus de `AllSourceAstrometry`, `AllSourcePhotometry` et `XpSummary`. Les champs ajoutés représentent environ 119 Go de valeurs brutes avant compression, hors index, marge et métadonnées. Prévoir sur Ceph de la place pour les lots enrichis, un HATS complet et son espace de travail. [Résumé XP DR4](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_xp_summary.html)

Le build vérifie les 1 824 229 813 sources, l’absence d’exclusions de position, les valeurs nulles et la lecture via LSDB avant d’activer le nouveau catalogue au chemin `$MMU_ROOT/Gaia_dr4_aion`. La version précédente est conservée dans `$ESA_RUN/mmu-backups/Gaia_dr4_aion`. Le rapport de build contient l’empreinte du plan de préparation AION, les inventaires utilisés, les colonnes projetées et les compteurs par champ. La même commande reprend les régions terminées et le checkpoint de build disponible après un échec. Suivre `aion-quality-join.job.id` et `aion-quality-build.job.id` dans `ESA_RUN`.

## Gaia DR4 LightCurves sur Rusty

La collection `MMU_Gaia_DR4_LightCurves` couvre toute la photométrie standard publiée par transit dans `EpochPhotometry`, soit 121 845 163 512 transits. Le build projette les colonnes utiles depuis le CDN ESA et joint les coordonnées ICRS J2017.5 d’`AllSourceAstrometry` par `source_id`. Chaque ligne HATS contient une source avec `n_transits`, les nombres de points finis `n_g`, `n_bp`, `n_rp` et un `lightcurve` Arrow struct de listes alignées, lisible comme table imbriquée dans LSDB. Les temps par bande sont conservés en `BJD(TCB) − 2455197.5` jours, avec les flux natifs en électrons/s, leurs erreurs publiées et les flags de transit. Les champs non finis sont encodés en `NULL`. Toutes les longueurs et tous les transits publiés sont conservés, sans interpolation ni padding. Les éventuelles sources sans coordonnées utilisables sont conservées dans `unlocated/*.arrow` et comptées dans le rapport. [Schéma ESA](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_photometry/ssec_dm_epoch_photometry.html)

```bash
cd "$HOME/MultimodalUniverse-gaia-dr4"
git pull --ff-only
module load python/3.11
command -v uv >/dev/null || module load uv

BASE=/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4
WORK="$BASE/lightcurves"
MMU=/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6
export GAIA_DR4_PYTHON="$BASE/esa-tmp.xBrqVW/venv/bin/python"
uv pip install --python "$GAIA_DR4_PYTHON" --only-binary=:all: 'duckdb>=1.5,<2'
bash scripts/gaia_dr4/submit_lightcurves_rusty.sh pilot "$WORK"
```

La commande utilise l’environnement existant du projet Gaia. Le pilote traite la plus petite région ESA complète et publie dans `$WORK/pilot/hats/MMU_Gaia_DR4_LightCurves_pilot`. Un troisième argument permet de choisir une autre région dans un nouveau dossier de travail. Après validation du pilote et du quota, exécuter `bash scripts/gaia_dr4/submit_lightcurves_rusty.sh full "$WORK" "$MMU"` pour soumettre la préparation et le build dépendant. Le catalogue complet est publié dans `$MMU/MMU_Gaia_DR4_LightCurves` après vérification des comptes de sources et transits et d’une lecture LSDB.

Les nœuds Slurm téléchargent les colonnes par requêtes Range. Les projections et le tri externe temporaires se trouvent dans `$WORK/<mode>/_gaia_prepare_scratch/`, les lots durables dans `$WORK/<mode>/prepared/`, le staging HATS dans `$WORK/<mode>/hats/` et les logs dans `$WORK/logs/`. Les identifiants Slurm sont dans `$WORK/<mode>-prepare.job.id` et `$WORK/<mode>-build.job.id`. Après l’arrêt des jobs, la même soumission réutilise les régions validées et les checkpoints HATS. Pour le tout-ciel, réserver environ 4,6 To de lecture réseau et de l’ordre de 6 To de Parquet principal d’après les échantillons, en plus de la marge, des lots et du scratch de build. Le rapport `gaia-dr4-lightcurves-build.json` inclut les comptes, les inventaires et la révision du code.

### Reprendre uniquement le build HATS tout ciel

Une fois la préparation terminée et le job de build arrêté, la commande suivante soumet un seul job. Elle réutilise `$WORK/full/prepared/` et vérifie le plan ESA, les reçus régionaux et le total des transits avant l’ingestion. Elle conserve l’identifiant de préparation et actualise `full-build.job.id`.

```bash
cd "$HOME/MultimodalUniverse-gaia-dr4"
module load python/3.11
BASE=/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4
WORK="$BASE/lightcurves"
MMU=/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6
export GAIA_DR4_PYTHON="$BASE/esa-tmp.xBrqVW/venv/bin/python"
bash scripts/gaia_dr4/submit_lightcurves_rusty.sh build-only "$WORK" "$MMU"
```

Le pixel HEALPix d’ordre 10 le plus dense contient 53 795 sources. Le build tout ciel autorise désormais 65 536 sources par partition et travaille dans `$WORK/full/hats/order10-rows65536/`. Le premier essai avec ce seuil refait la répartition à partir des Parquet locaux. Les anciens fichiers du build à 32 768 restent intacts. Les tentatives suivantes reprennent les checkpoints compatibles du nouveau répertoire. Cette limite ne filtre aucune source et conserve la longueur de chaque courbe.

Sur Rusty le build tout ciel demande 8 CPU et 128 Gio. Le client garde au plus 16 tâches de fichiers en vol pour le catalogue et la marge. Ce réglage laisse les paramètres de partitionnement et les checkpoints inchangés. Pour reprendre après une interruption pendant `Catalog: Reducing`, relancer `build-only` avec le même environnement et vérifier `resume=True` dans le log. HATS vérifie les entrées, réutilise le découpage terminé et recherche les marqueurs des pixels déjà assemblés.

Les lignes `Catalog reducing`, `Margin mapping` et `Margin reducing` affichent les tâches terminées pendant la tentative courante et leur débit. La barre HATS peut apparaître seulement à la fin de chaque phase, après la soumission des tâches. Une barre à 100 % ne suffit pas pour conclure à la publication. Vérifier la fin du job et le rapport final.

```bash
job=$(cat "$WORK/full-build.job.id")
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
tail -c 32000 "$WORK/logs/gaia-lc-full-build-$job.log" | tr '\r' '\n' | tail -n 10
```

### Lire les courbes

Un lot peut être lu avec LSDB ou sous forme compacte pour un tokenizer à longueurs variables. Passer un fichier Parquet du catalogue principal à `iter_lightcurve_batches`. La courbe `i` est une tranche de `batch.transits` entre `batch.offsets[i]` et `batch.offsets[i+1]`.

```python
from mmu.gaia_lightcurves import iter_lightcurve_batches

for batch in iter_lightcurve_batches(primary_parquet_file):
    source_ids = batch.sources['source_id']
    offsets = batch.offsets
    first_curve = batch.curve(0)
```

## 2. Repartir des archives déjà téléchargées

Le build lit les dix archives `XpContinuousMeanSpectrum-part01.tar` à `XpContinuousMeanSpectrum-part10.tar` et `AllSourceAstrometry.tar` sous `$GAIA_DR4_ROOT/raw/dza/`. Si les onze archives sont déjà présentes, ce bloc contrôle leur présence, crée les reçus de validation qui manquent et soumet le build tout ciel sans retélécharger les TAR. Il réutilise l’index de positions et les préparations déjà terminées.

```bash
SLURM_OPTIONS=()   # Exemple selon l’allocation : (--account=MON_COMPTE --partition=MA_PARTITION)
runner=scripts/gaia_dr4/slurm_rusty.sh
submit() {
  local job
  job=$(sbatch --parsable "${SLURM_OPTIONS[@]}" \
    --output="$GAIA_DR4_ROOT/logs/%x-%j.log" "$@") || return
  printf '%s\n' "${job%%;*}"
}

build_from_existing_archives() {
  local archive needs_receipts=0
  local index_deps=()
  RECEIPTS=''
  for archive in XpContinuousMeanSpectrum-part{01..10}.tar AllSourceAstrometry.tar; do
    if [[ ! -s "$GAIA_DR4_ROOT/raw/dza/$archive" ]]; then
      printf 'Archive absente ou vide : %s\n' "$archive" >&2
      return 1
    fi
    [[ -s "$GAIA_DR4_ROOT/manifests/$archive.sha256" ]] || needs_receipts=1
  done
  if (( needs_receipts )); then
    RECEIPTS=$(submit --job-name=gaia-receipts --time=2-00:00:00 --mem=2G \
      "$runner" download full) || return
    index_deps=(--dependency="afterok:$RECEIPTS")
  fi
  COORDS=$(submit --job-name=gaia-index-pos "${index_deps[@]}" \
    --time=2-00:00:00 --cpus-per-task=4 --mem=24G "$runner" coordinates) &&
  PREP_XP=$(submit --job-name=gaia-prep-xp --array='1-10%4' \
    --dependency="afterok:$COORDS" --time=2-00:00:00 --cpus-per-task=4 --mem=32G \
    "$runner" prepare array) &&
  HATS_FULL=$(submit --job-name=gaia-hats-full --dependency="afterok:$PREP_XP" \
    --time=2-00:00:00 --cpus-per-task=16 --mem=128G "$runner" build full) &&
  printf 'Reçus %s\nIndex %s\nPréparation %s\nHATS %s\n' \
    "${RECEIPTS:-déjà présents}" "$COORDS" "$PREP_XP" "$HATS_FULL"
}

build_from_existing_archives
```

Le job `gaia-receipts` relit uniquement les archives dont le reçu manque. Il valide leur contenu TAR et calcule les empreintes locales. Suivre ensuite les jobs avec `sacct -j "$HATS_FULL" --format=JobID,State,ExitCode,Elapsed` et consulter la section de vérification ci-dessous. Le pilote reste disponible avec l’archive `XpContinuousMeanSpectrum-000.tar` et les étapes `prepare pilot` puis `build pilot --debug` après l’index de positions.

## 3. Vérifier le miroir et soumettre le pilote depuis zéro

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

## 4. Télécharger les archives de production et produire le HATS tout ciel

Les dix tâches de téléchargement tournent une à la fois, au débit maximal de 25 Mio/s utilisé dans les commandes DZA. Prévoir environ **9,5 jours de transfert brut** pour le jeu complet à ce débit, puis la préparation et le build. Ajuster les allocations au débit réseau, à la mémoire et aux contraintes des partitions disponibles. L’exemple démarre quatre tâches de projection simultanées et utilise un nœud pour HATS.

Pour un transfert parallèle, soumettre `download array-full` avec `--array='0-10%5'`. La tâche `0` télécharge les positions et les tâches `1` à `10` les archives XP, avec au plus cinq transferts simultanés et un verrou par archive. Réduire la concurrence si le miroir renvoie des erreurs de surcharge ou si le débit agrégé cesse d’augmenter. Les fichiers `.part` reprennent au même emplacement. Si un job lancé avec l’ancien verrou global tourne encore, finir ou arrêter ce job avant de lancer le tableau parallèle. [Portail DZA](https://gaia.dzastro.de/)

`GAIA_DR4_LIMIT_RATE` permet de régler le plafond curl par transfert. Le défaut `25M` reprend le réglage du portail DZA. Exporter `GAIA_DR4_LIMIT_RATE=0` avant la soumission pour tester sans plafond client, ou `GAIA_DR4_LIMIT_RATE=100M` pour 100 Mio/s. La valeur s’applique aux nouvelles soumissions Slurm et le débit reste lié au miroir et au réseau. [Option curl](https://curl.se/docs/manpage.html#--limit-rate)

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

## 5. Vérifier, reprendre et ouvrir avec LSDB

```bash
sacct -j "$PREP_XP,$HATS_FULL" --format=JobID,State,ExitCode,Elapsed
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

Les données Gaia DR4 sont diffusées sous **CC BY-NC 3.0 IGO**. Crédit **ESA/Gaia/DPAC**. Le rapport du build indique le distributeur utilisé. La fiche du HATS dérivé doit signaler la sélection des champs et la conversion en HATS. Pour un usage commercial, l’ESA renvoie aux conditions des archives scientifiques et à une demande d’autorisation. [Licence et crédits Gaia](https://www.cosmos.esa.int/web/gaia-users/license) · [Conditions ESA](https://www.cosmos.esa.int/web/esdc/terms-and-conditions)
