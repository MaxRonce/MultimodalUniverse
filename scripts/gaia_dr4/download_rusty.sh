#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

root=${GAIA_DR4_ROOT:-/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4}
base=https://xrootd01.desrc.tudastro.de:1095/data-gaia
user_agent=Gaia-DR4-Portal-Client/1.0
rate=${GAIA_DR4_LIMIT_RATE:-25M}
action=${1:-}
selection=${2:-}
xp_urls=()
for part in {01..10}; do
    xp_urls+=("$base/full_tables/XpContinuousMeanSpectrum-part$part.tar")
done
astrometry_url=$base/full_tables/AllSourceAstrometry.tar

usage() {
    printf 'Usage: %s {plan|download|verify} {pilot|xp|astrometry|full|part01..part10}\n' "$0" >&2
    exit 2
}

case "$selection" in
    pilot) urls=("$base/tiles/XpContinuousMeanSpectrum/XpContinuousMeanSpectrum-000.tar") ;;
    astrometry) urls=("$astrometry_url") ;;
    xp) urls=("${xp_urls[@]}") ;;
    full) urls=("${xp_urls[@]}" "$astrometry_url") ;;
    part0[1-9]|part10) urls=("$base/full_tables/XpContinuousMeanSpectrum-$selection.tar") ;;
    *) usage ;;
esac

case "$action" in
    plan|download|verify) ;;
    *) usage ;;
esac

if [[ ! "$rate" =~ ^(0|[1-9][0-9]*[kKmMgGtTpP]?)$ ]]; then
    printf 'GAIA_DR4_LIMIT_RATE must be a curl speed such as 25M or 0 for no client cap\n' >&2
    exit 2
fi

cd -- "$root"
mkdir -p raw/dza manifests
# Share the legacy global lock so an older serial downloader cannot overlap.
exec 9>>manifests/.dza.lock
flock -sn 9 || { printf 'An older Gaia DR4 downloader is still using %s\n' "$root" >&2; exit 1; }
inventory=$(mktemp "manifests/.dza-$selection.XXXXXX")
printf '%s\n' "${urls[@]}" > "$inventory"
mv -- "$inventory" "manifests/dza-$selection.urls"

curl_args=(--fail --location --proto '=https' --proto-redir '=https'
    --retry 5 --retry-delay 10 --connect-timeout 15
    --user-agent "$user_agent" --header 'Accept-Encoding: identity')

remote_size() {
    curl "${curl_args[@]}" --silent --show-error --head "$1" | tr -d '\r' |
        awk 'tolower($0) ~ /^http\// { bytes="" }
             tolower($1) == "content-length:" && $2 ~ /^[0-9]+$/ { bytes=$2 }
             END { if (bytes != "") print bytes }'
}

download_archive() {
    local url=$1 name=$2 bytes=$3
    local file="raw/dza/$name" partial="raw/dza/$name.part"
    local receipt="manifests/$name.sha256" listing="manifests/$name.members"

    if [[ -f "$file" && -f "$receipt" ]]; then
        printf 'Déjà validée  %s\n' "$file"
        return
    fi

    if [[ ! -f "$file" ]]; then
        if [[ -z "$bytes" || ! -f "$partial" || $(stat -c '%s' -- "$partial") != "$bytes" ]]; then
            printf 'Transfer %s (curl --limit-rate %s)\n' "$name" "$rate"
            curl "${curl_args[@]}" --limit-rate "$rate" --speed-limit 10000 --speed-time 30 \
                --continue-at - --output "$partial" "$url"
        fi
        file=$partial
    fi
    if [[ -n "$bytes" && $(stat -c '%s' -- "$file") != "$bytes" ]]; then
        printf 'Taille inattendue  %s, %s octets attendus\n' "$file" "$bytes" >&2
        return 1
    fi

    tar -tf "$file" > "$listing.tmp"
    grep -Eq '\.parquet$' "$listing.tmp" || {
        printf 'Aucun fichier Parquet dans %s\n' "$file" >&2
        return 1
    }
    if [[ "$file" == "$partial" ]]; then
        mv -- "$partial" "raw/dza/$name"
    fi
    mv -- "$listing.tmp" "$listing"
    sha256sum -- "raw/dza/$name" > "$receipt.tmp"
    mv -- "$receipt.tmp" "$receipt"
    printf 'Validée  %s\n' "raw/dza/$name"
}

process_archive() (
    local url=$1 name=${1##*/} bytes

    if [[ "$action" != plan ]]; then
        exec 8>>"manifests/.$name.lock"
        flock -n 8 || { printf 'Another process is using %s\n' "$name" >&2; return 1; }
    fi

    if [[ "$action" == verify ]]; then
        sha256sum --check -- "manifests/$name.sha256"
        return
    fi

    if [[ "$action" == download && -f "raw/dza/$name" && -f "manifests/$name.sha256" ]]; then
        printf 'Déjà validée  %s\n' "raw/dza/$name"
        return
    fi

    bytes=$(remote_size "$url") || bytes=''
    printf '%s\t%s\t%s\n' "$name" "${bytes:-taille distante indisponible}" "$url"
    if [[ "$action" == download ]]; then
        download_archive "$url" "$name" "$bytes"
    fi
)

for url in "${urls[@]}"; do
    process_archive "$url"
done
