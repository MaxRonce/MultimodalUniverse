# ZTF DR24 sur Rusty

Le téléchargement réplique la collection publique **ZTF DR24 Lightcurves HATS** d’IRSA à partir de `s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/` (`us-east-1`). Le miroir contient toutes les courbes des bandes `g`, `r` et `i`, les métadonnées HATS, la marge et l’index `objectid` de la collection source. Le catalogue principal déclare environ 9,9 To et 5,4 milliards de lignes. La marge et l’index s’ajoutent à ce volume. [Collection IRSA](https://irsa.ipac.caltech.edu/cloud_access/index.html) · [Exemples LSDB](https://caltech-ipac.github.io/irsa-tutorials/ztf-lightcurves/)

## Télécharger le miroir complet

Sur le nœud de connexion Rusty, utiliser un checkout accessible aux nœuds Slurm. `setup-aws` installe AWS CLI v2 dans `$ZTF_ROOT/tools/` sans `sudo`, avec `curl` et `unzip`. Le job utilise cet exécutable par son chemin sur Ceph. Un `aws` disponible dans le `PATH` ou un chemin fourni par `ZTF_AWS` fonctionne aussi. Le bucket est public et le transfert utilise `--no-sign-request`. [Installation AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) · [AWS CLI `s3 sync`](https://docs.aws.amazon.com/cli/latest/reference/s3/sync.html)

```bash
git clone --branch codex/ztf-dr24 --single-branch \
  https://github.com/MaxRonce/MultimodalUniverse.git MMU-ztf-dr24
cd MMU-ztf-dr24

WORK=/mnt/ceph/users/polymathic/external_data/astro/
export ZTF_ROOT="${WORK%/}/ZTF_DR24"
mkdir -p "$ZTF_ROOT/logs"
bash scripts/ztf_dr24/rusty.sh setup-aws "$ZTF_ROOT" && \

DOWNLOAD=$(sbatch --parsable --partition=genx --job-name=ztf-dr24-download \
  --cpus-per-task=2 --mem=8G --time=2-00:00:00 \
  --output="$ZTF_ROOT/logs/download-%j.log" \
  scripts/ztf_dr24/rusty.sh download "$ZTF_ROOT") && \
  printf '%s\n' "${DOWNLOAD%%;*}" > "$ZTF_ROOT/download.job.id"
```

```bash
DOWNLOAD=$(cat "$ZTF_ROOT/download.job.id")
sacct -j "$DOWNLOAD" --format=JobID,State,Elapsed,ExitCode
tail -n 30 "$ZTF_ROOT/logs/download-$DOWNLOAD.log"
test -s "$ZTF_ROOT/download-complete.txt" && du -sh "$ZTF_ROOT/raw"
```

Les fichiers vivent dans `$ZTF_ROOT/raw/`, directement ouvrable avec `lsdb.open_catalog()`. À la fin du transfert, le script écrit `download-complete.txt`. Après expiration ou erreur réseau, relancer la même soumission. `aws s3 sync` réutilise les objets déjà présents et reprend le transfert des objets manquants ou incomplets. [Suivi Slurm à Flatiron](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html)

## Publier le build `clean30` dans MMU v1.6

Le build retient les époques dont `catflags == 0`, le temps, la magnitude et son erreur sont finis, et `magerr > 0`. Il conserve ensuite les `objectid` qui ont au moins **30 époques restantes**. Un `objectid` correspond à une courbe native dans une bande, un champ et un quadrant. Le produit garde les mesures en HMJD et magnitudes ZTF, le compteur publié `nepochs` dans `n_epochs_raw`, le compte retenu dans `n_epochs` et les identifiants source. Quand `nepochs` diffère de la longueur des listes photométriques livrées, la sélection utilise les listes alignées. [Définitions DR24](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr24/ztf_release_notes_dr24.pdf#page=17) · [Filtrage des époques IRSA](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr24/ztf_release_notes_dr24.pdf#page=10)

Depuis ton checkout sur le **nœud de connexion Rusty**, prépare l’environnement puis soumets les jobs. L’inventaire du miroir, la préparation, l’ingestion et la validation s’exécutent sur les nœuds Slurm.

```bash
(
  set -euo pipefail
  cd ~/MMU-ztf-dr24
  git pull --ff-only origin codex/ztf-dr24

  ZTF_ROOT=/mnt/ceph/users/polymathic/external_data/astro/ZTF_DR24
  MMU_ROOT=/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6
  export ZTF_PYTHON="$ZTF_ROOT/venv/bin/python"
  if [[ ! -x "$ZTF_PYTHON" ]]; then
    uv venv --python 3.11 "$ZTF_ROOT/venv"
  fi
  uv pip install --python "$ZTF_PYTHON" -r hats-requirements.txt 'lsdb==0.9.0'

  bash scripts/ztf_dr24/submit_rusty.sh "$ZTF_ROOT" "$MMU_ROOT"
)
```

La soumission lance trois étapes sur `genx` par défaut. Le plan inventorie le catalogue principal et répartit les Parquet source par taille. La préparation utilise un tableau de **128 tâches, 8 simultanées**, avec des reçus persistants par fichier. Dès que l’ensemble du tableau réussit, l’ingestion HATS démarre sur une allocation de **8 CPU et 128 Gio**, avec **8 workers Dask**. Elle écrit les Parquet ZSTD et une marge de 10″. `ZTF_PREP_CONCURRENCY` règle la concurrence de préparation, `ZTF_HATS_WORKERS` et `ZTF_HATS_MEMORY` règlent les ressources de l’ingestion, et `ZTF_SLURM_PARTITION` permet de choisir la partition Slurm. [Dépendances Slurm pour les tableaux](https://slurm.schedmd.com/job_array.html#dependencies) · [Ingestion MMU](../../docs/hats_integration.md)

Les Parquet préparés, les reçus, les logs et le scratch restent dans `$ZTF_ROOT/runs/mmu-v1.6-clean30/`. Prévois sur Ceph l’espace pour ces fichiers et le HATS en plus du miroir source. Le build vérifie les effectifs d’entrée, les nombres de courbes et d’époques en sortie, le minimum de 30 points et une lecture LSDB. Il déplace ensuite atomiquement la collection validée vers **`$MMU_ROOT/MMU_ZTF_DR24_LightCurves/`** sur le même système de fichiers.

### Suivre les jobs et vérifier la publication

```bash
ZTF_ROOT=/mnt/ceph/users/polymathic/external_data/astro/ZTF_DR24
MMU_ROOT=/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6
RUN="$ZTF_ROOT/runs/mmu-v1.6-clean30"
JOBS=$(paste -d, "$RUN/plan.job.id" "$RUN/prepare.job.id" "$RUN/build.job.id")
sacct -X -j "$JOBS" --format=JobID,JobName%24,State,Elapsed,ExitCode

BUILD=$(cat "$RUN/build.job.id")
tail -F "$RUN/logs/build-$BUILD.log"
```

Le log HATS apparaît après la préparation. Après `COMPLETED` et `0:0` pour le dernier job, le rapport final est dans `$MMU_ROOT/MMU_ZTF_DR24_LightCurves/ztf-dr24-build.json`. Les clés `input_rows`, `output_rows`, `input_epochs`, `output_epochs` et `settings` donnent les effectifs du build et la sélection appliquée. `input_epochs` compte les mesures effectivement livrées. `input_epochs_reported` additionne les `nepochs` publiés et `input_curves_with_count_mismatch` compte les divergences.

### Reprendre un job interrompu

Si le plan ou le tableau échoue, attends que les jobs du run soient terminés, puis répète la commande de soumission. Les tâches réutilisent les Parquet dont le reçu correspond toujours au fichier préparé. Pour reprendre uniquement HATS après une préparation réussie, utilise le même checkout, les mêmes chemins et l’environnement ci-dessus.

```bash
bash scripts/ztf_dr24/submit_rusty.sh "$ZTF_ROOT" "$MMU_ROOT" build-only
```

L’ingestion réutilise son checkpoint quand il existe. Le nombre de workers et la mémoire peuvent changer entre deux tentatives. La taille des partitions, le schéma et les entrées préparées doivent rester identiques. Le writer borne à 16 le nombre de tâches de fichiers en cours et affiche leur progression dans le log. Si le log se termine par un décompte de réductions incomplètes, cherche plus haut la première exception du worker Dask. La soumission refuse un second job actif pour ce run et la publication protège toute collection déjà présente à la destination.

## Choisir une sélection pour un pilote

Après la fin du téléchargement, créer un environnement Python 3.11 ou 3.12 partagé. Les scripts lisent les Parquet du miroir par lots, gardent une ligne par `objectid` et préservent les bandes, identifiants de champ et quadrant, HMJD, magnitudes, erreurs, coefficients de couleur et flags. La sortie contient `n_epochs_raw` et `n_epochs`. Le writer MMU génère `ra`/`dec` indexés spatialement avec une marge de 10″. [Schéma source DR24](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr24/ztf_release_notes_dr24.pdf#page=17) · [Ingestion MMU](../../docs/hats_integration.md)

```bash
uv venv --python 3.11 "$ZTF_ROOT/venv"
export ZTF_PYTHON="$ZTF_ROOT/venv/bin/python"
uv pip install --python "$ZTF_PYTHON" -r hats-requirements.txt 'lsdb==0.9.0'

RUN="$ZTF_ROOT/runs/pilot-all"
"$ZTF_PYTHON" -m scripts.ztf_dr24.build plan \
  --root "$ZTF_ROOT" --run "$RUN" --limit 1
```

Le plan par défaut conserve toutes les époques et toutes les courbes. Pour tester une sélection sur le même miroir, donner un autre `--run` et ajouter `--quality clean --min-points 30` au plan. `clean` exige `catflags == 0`. `usable` rejette le bit 15 et autorise les autres flags. Les deux modes exigent des temps, magnitudes et erreurs finis, avec `magerr > 0`. `--min-points` s’applique après le filtrage des époques. [Notes DR24, §9b](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr24/ztf_release_notes_dr24.pdf#page=10)

```bash
PREP=$(sbatch --parsable --partition=genx --job-name=ztf-dr24-pilot-prep \
  --cpus-per-task=2 --mem=12G --time=04:00:00 \
  --output="$ZTF_ROOT/logs/pilot-prep-%j.log" \
  scripts/ztf_dr24/rusty.sh prepare --run "$RUN")
PREP=${PREP%%;*}
sbatch --partition=genx --job-name=ztf-dr24-pilot-hats \
  --dependency="afterok:$PREP" --kill-on-invalid-dep=yes \
  --cpus-per-task=4 --mem=24G --time=04:00:00 \
  --output="$ZTF_ROOT/logs/pilot-hats-%j.log" \
  scripts/ztf_dr24/rusty.sh build --run "$RUN" --debug
```

## Construire manuellement le tout-ciel sans coupe

Choisir `RUN` selon la sélection souhaitée. La commande ci-dessous prépare le tout-ciel sans coupe. Le nombre de tâches Slurm doit correspondre à `--shards`. Les ressources proposées sont un point de départ à ajuster aux mesures du pilote et aux allocations disponibles. Prévoir sur Ceph l’espace du miroir, des Parquet préparés, du scratch HATS et de la collection finale.

```bash
RUN="$ZTF_ROOT/runs/full-all"
"$ZTF_PYTHON" -m scripts.ztf_dr24.build plan \
  --root "$ZTF_ROOT" --run "$RUN" --shards 64

PREP=$(sbatch --parsable --partition=genx --job-name=ztf-dr24-prep \
  --array=0-63%8 --cpus-per-task=2 --mem=16G --time=1-00:00:00 \
  --output="$ZTF_ROOT/logs/prep-%A_%a.log" \
  scripts/ztf_dr24/rusty.sh prepare --run "$RUN")
PREP=${PREP%%;*}
printf '%s\n' "$PREP" > "$RUN/prepare.job.id"

BUILD=$(sbatch --parsable --partition=genx --job-name=ztf-dr24-hats \
  --dependency="afterok:$PREP" --kill-on-invalid-dep=yes \
  --cpus-per-task=16 --mem=128G --time=2-00:00:00 \
  --output="$ZTF_ROOT/logs/hats-%j.log" \
  scripts/ztf_dr24/rusty.sh build --run "$RUN" --workers 8)
BUILD=${BUILD%%;*}
printf '%s\n' "$BUILD" > "$RUN/build.job.id"
sacct -j "$PREP,$BUILD" --format=JobID,State,Elapsed,ExitCode
```

Relancer les tâches de préparation échouées avec le même `RUN` et les mêmes indices. Les fichiers terminés sont réutilisés à partir de leurs reçus. Après une interruption de l’ingestion, relancer le job `build` sur ce même `RUN` pour reprendre le checkpoint. Le dossier final est `$RUN/hats/MMU_ZTF_DR24_LightCurves/`. `ztf-dr24-build.json` donne les effectifs de courbes et d’époques en entrée et en sortie, ainsi que la sélection. Le job contrôle le nombre de lignes HATS et relit une courbe avec LSDB avant d’écrire le rapport.
