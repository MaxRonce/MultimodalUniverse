# GALAH DR4 sur Rusty pour MMU v1.6

| Contenu | Chemin sur Rusty |
|---|---|
| Catalogue, FITS et journal de téléchargement | `/mnt/ceph/users/polymathic/external_data/astro/GALAH_DR4/` |
| Pilote, Parquet de préparation et journaux SLURM | `/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6/.galah_dr4_work/` |
| Collection HATS finale à téléverser | `/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6/galah_dr4/` |

Cette procédure utilise les spectres normalisés publics du fit individuel GALAH DR4 et le catalogue officiel `allspec`. Le pilote donne un ordre de grandeur de **500 Go pour les FITS de production**, avant les Parquet, les checkpoints et le HATS final. Vérifier l'espace et le quota de projet sur Ceph avant de lancer. [Produits GALAH DR4](https://doi.org/10.1017/pasa.2025.26) · [Guide Rusty](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html)

## 1. Mettre le code sur Rusty

Sur Rusty, cloner la branche du fork ou mettre à jour le clone dédié.

```bash
export GALAH_REPO="$HOME/MultimodalUniverse-galah-dr4"
if [ ! -d "$GALAH_REPO/.git" ]; then
  git clone --branch codex/gaia-dr4-xp --single-branch \
    https://github.com/MaxRonce/MultimodalUniverse.git "$GALAH_REPO"
fi
cd "$GALAH_REPO"
git switch codex/gaia-dr4-xp
git pull --ff-only origin codex/gaia-dr4-xp
test -f scripts/galah_dr4/build.py
```

## 2. Définir les chemins et installer l'environnement

Exécuter le bloc depuis le shell Rusty. Après une reconnexion, réexporter les variables et recharger le module Python. Tous les jobs sont soumis depuis ce shell de connexion.

```bash
export GALAH_REPO="$HOME/MultimodalUniverse-galah-dr4"
export GALAH_RAW=/mnt/ceph/users/polymathic/external_data/astro/GALAH_DR4
export MMU_ROOT=/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6
export GALAH_WORK="$MMU_ROOT/.galah_dr4_work"
export GALAH_PY="$GALAH_REPO/.venv-galah/bin/python"
cd "$GALAH_REPO"
mkdir -p "$GALAH_RAW" "$GALAH_WORK/logs"
df -h "$GALAH_RAW" "$MMU_ROOT"
sinfo -o '%P %l %a'

module load python/3.11
command -v uv >/dev/null || module load uv
test -x "$GALAH_PY" || uv venv --python "$(command -v python3.11)" "$GALAH_REPO/.venv-galah"
uv pip install --python "$GALAH_PY" -r hats-requirements.txt astropy 'lsdb>=0.9,<0.10'
"$GALAH_PY" -m scripts.galah_dr4.download --help
"$GALAH_PY" -m scripts.galah_dr4.build hats --help
```

Les demandes SLURM ci-dessous sont des points de départ. Adapter la partition, le temps ou `--account` à ton allocation si nécessaire. [SLURM sur Rusty](https://sciware.flatironinstitute.org/40_SummerIntro/cluster.html)

## 3. Lancer le pilote

Ce job vérifie l'accès à Data Central depuis un nœud de calcul et construit une collection sur les 16 premières observations. Le téléchargement de production réutilise le catalogue et les FITS du pilote.

```bash
pilot=$(sbatch --parsable --partition=genx --time=02:00:00 \
  --cpus-per-task=2 --mem=12G --job-name=galah-pilot \
  --chdir="$GALAH_REPO" --output="$GALAH_WORK/logs/%x-%j.log" \
  --wrap="set -e
    '$GALAH_PY' -m scripts.galah_dr4.download --root '$GALAH_RAW' --limit 16
    '$GALAH_PY' -m scripts.galah_dr4.build prepare --root '$GALAH_RAW' --limit 16 --shards '$GALAH_WORK/pilot/prepared'
    '$GALAH_PY' -m scripts.galah_dr4.build hats --shards '$GALAH_WORK/pilot/prepared' --output '$GALAH_WORK/pilot/hats' --name galah_dr4_pilot --debug")
echo "$pilot"
sacct -X -j "${pilot%%;*}" --format=JobID,State,ExitCode,Elapsed
```

Une fois le job `COMPLETED` avec `0:0`, lire le rapport.

```bash
cat "$GALAH_WORK/pilot/hats/galah_dr4_pilot/galah-dr4-build.json"
```

## 4. Télécharger les données complètes

```bash
dl=$(sbatch --parsable --partition=genx --time=1-00:00:00 \
  --cpus-per-task=4 --mem=8G --job-name=galah-download \
  --chdir="$GALAH_REPO" --output="$GALAH_WORK/logs/%x-%j.log" \
  --wrap="'$GALAH_PY' -m scripts.galah_dr4.download --root '$GALAH_RAW' --workers 24")
echo "$dl"
sacct -X -j "${dl%%;*}" --format=JobID,State,ExitCode,Elapsed
```

Le job fait une requête par observation avec jusqu'à 24 téléchargements simultanés et affiche le débit en observations par seconde. Si Data Central répond régulièrement avec des limitations HTTP 429, relancer avec `--workers 12`. Après un `TIMEOUT` ou une erreur réseau, vérifier le log et resoumettre la commande une fois le job terminé. Les FITS validés et les réponses 404 sont repris depuis `GALAH_DR4/`. Attendre le premier `COMPLETED` avec `0:0` avant de préparer les Parquet.

## 5. Préparer les Parquet puis construire HATS

Soumettre la préparation après la fin du téléchargement.

```bash
prep=$(sbatch --parsable --partition=genx --time=1-00:00:00 \
  --cpus-per-task=2 --mem=16G --job-name=galah-prepare \
  --chdir="$GALAH_REPO" --output="$GALAH_WORK/logs/%x-%j.log" \
  --wrap="'$GALAH_PY' -m scripts.galah_dr4.build prepare --root '$GALAH_RAW' --shards '$GALAH_WORK/prepared'")
echo "$prep"
```

Attendre `COMPLETED` avec `0:0`. Comparer dans le rapport `selected_observations`, `missing_single_fit` et `rows`. La sélection complète doit indiquer 1 085 520 observations. `rows` correspond aux produits disponibles.

```bash
sacct -X -j "${prep%%;*}" --format=JobID,State,ExitCode,Elapsed
cat "$GALAH_WORK/prepared/galah-dr4-build.json"
```

Soumettre ensuite l'ingestion HATS. `--output` désigne la racine MMU puisque le writer ajoute lui-même le dossier `galah_dr4`.

```bash
hats_options=()  # Pour reprendre une ingestion interrompue, utiliser (--resume).
hats=$(sbatch --parsable --partition=gen --time=1-00:00:00 \
  --cpus-per-task=8 --mem=96G --job-name=galah-hats \
  --chdir="$GALAH_REPO" --output="$GALAH_WORK/logs/%x-%j.log" \
  --wrap="'$GALAH_PY' -m scripts.galah_dr4.build hats --shards '$GALAH_WORK/prepared' --output '$MMU_ROOT' --name galah_dr4 --workers 4 ${hats_options[*]}")
echo "$hats"
sacct -X -j "${hats%%;*}" --format=JobID,State,ExitCode,Elapsed
```

Préserver les Parquet et les checkpoints après une interruption HATS. Si un workspace `$MMU_ROOT/_hats_ingest_scratch/hats_import_galah_dr4` existe pour ce job, reprendre avec `--resume` sur les mêmes chemins. Une interruption de la préparation nécessite de relancer uniquement la préparation depuis les FITS déjà téléchargés. [Reprise HATS dans MMU](../../docs/hats_integration.md#resume-an-interrupted-build)

Pour suivre un job, remplacer `job` par son identifiant ou assigner par exemple `job=${hats%%;*}`.

```bash
squeue --me
sacct -X -j "$job" --format=JobID,State,ExitCode,Elapsed
tail -n 40 "$GALAH_WORK/logs/"*-"$job".log
```

## 6. Vérifier et repérer le dossier final

Après `COMPLETED` avec `0:0`, comparer le nombre de lignes lu par LSDB au rapport de build et vérifier l'ouverture de la marge.

```bash
"$GALAH_PY" - "$MMU_ROOT/galah_dr4" <<'PY'
import json
import sys
from pathlib import Path

import lsdb

root = Path(sys.argv[1])
report = json.loads((root / "galah-dr4-build.json").read_text())
catalog = lsdb.open_catalog(str(root))
assert len(catalog) == report["rows"], (len(catalog), report["rows"])
assert catalog.margin is not None
assert (root / "README.md").is_file()
print(f"{len(catalog):,} observations; HATS et marge lisibles")
print(root)
PY
```

Le dossier à téléverser manuellement est `/mnt/ceph/users/polymathic/MultimodalUniverse_v1.6/galah_dr4/` en entier. Il contient `collection.properties`, `galah_dr4/`, `galah_dr4_10arcs/`, `README.md` et `galah-dr4-build.json`. La fiche configure le lecteur Hugging Face pour lire les Parquet du catalogue principal.
