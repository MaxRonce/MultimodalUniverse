"""Update the published Roman documentation or the existing W&B gallery on Rusty."""
import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

REPO = "MaxRonce/MMU_Roman_WFI"
URL = "https://huggingface.co/datasets/" + REPO
REV = "a8e94a28e134ae3325f5385df37ccf776ea67134"
WORK = Path("/mnt/ceph/users/polymathic/mronceray/roman/quality")
BANDS = "F062 F087 F106 F129 F146 F158 F184 F213".split()
RIGHTS = """# Data rights and reuse

The Hub metadata for this compilation lists [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
This notice records that existing designation and adds no restrictions. It applies only
to rights the compiler can waive. The source providers retain any applicable rights.

The inputs are Roman WFI mission products from MAST (Level 3 visit coadds and Level 4
catalogs). [MAST's data-use policy](https://archive.stsci.edu/publishing/data-use)
describes CC0 as the general rule for most holdings and identifies exceptions,
including certain community-contributed products. That general policy does not certify
the licence of each individual input. Consult the originating archive for specific
terms using the identifiers in [products.csv](./products.csv).

Scientific credit is separate from the licence. Follow the
[Roman mission acknowledgement guidance](https://archive.stsci.edu/publishing/mission-acknowledgements)
and cite the observing programs used. This notice covers the dataset only.
"""
ACCESS = """## Query the HATS catalog with LSDB

Install `lsdb` and start with scalar columns to avoid loading image cubes.
The primary catalog has 2,955,283 rows. The separate 10″ margin repeats sources
near partition boundaries to support spatial crossmatches.

```python
import lsdb

root = "https://huggingface.co/datasets/MaxRonce/MMU_Roman_WFI/resolve/main/hats"
cols = ["object_id", "ra", "dec", "n_filters", "snr_f158"]
roman = lsdb.open_catalog(f"{root}/roman_wfi", columns=cols)
print(roman.head(5))
```

When Roman is the **right-hand catalog** of a spatial crossmatch, load its margin
and keep the matching radius within 10 arcsec. For example, with an existing LSDB
catalog named `targets`, find the nearest Roman candidate within 1 arcsec.

```python
right = lsdb.open_catalog(
    f"{root}/roman_wfi",
    columns=cols,
    margin_cache=f"{root}/roman_wfi_10arcs",
)
matches = targets.crossmatch(right, radius_arcsec=1.0, n_neighbors=1)
```

"""
CREDIT = """## Credits and acknowledgements

| Contribution | Credit |
|---|---|
| Observations | NASA Nancy Grace Roman Space Telescope, Wide Field Instrument |
| Archive | Mikulski Archive for Space Telescopes (MAST), Space Telescope Science Institute |
| Dataset curation | Maxime Ronceray ([MaxRonce](https://huggingface.co/MaxRonce)) |
| Computing | Rusty cluster, Flatiron Institute |
| Data model | [Multimodal Universe](https://huggingface.co/MultimodalUniverse), HATS and LSDB |

This independent compilation uses Roman commissioning observations retrieved through
MAST at STScI. AURA operates STScI under NASA contract NAS5-26555 for Roman.
In publications, acknowledge the relevant programs and follow the
[official mission guidance](https://archive.stsci.edu/publishing/mission-acknowledgements).

| Field | Roman program |
|---|---|
| COSMOS | 01049 |
| Fornax A | 01060 |
| Abell 3128 | 01061 |
| PFAC deep | 01084 |
| NGC 1433 | 01089 |

## Citation

Please cite [The Multimodal Universe](https://arxiv.org/abs/2412.02527) and
the dataset revision used, alongside the source observations.

```bibtex
@misc{mmu2024,
  author = {{The Multimodal Universe Collaboration}},
  title = {The Multimodal Universe: Enabling Large-Scale Machine Learning with 100TB of Astronomical Scientific Data},
  year = {2024},
  eprint = {2412.02527},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2412.02527}
}

@misc{ronceray2026roman,
  author = {Ronceray, Maxime},
  title = {{Roman WFI} commissioning cutouts for the {Multimodal Universe}},
  year = {2026},
  howpublished = {Hugging Face Datasets},
  url = {https://huggingface.co/datasets/MaxRonce/MMU_Roman_WFI/tree/a8e94a28e134ae3325f5385df37ccf776ea67134}
}
```

## Validation and provenance

The release pipeline checked the primary row count, identifiers and coordinates
against the source build and read a sample locally through LSDB. The upload
checked file sizes and Hub object hashes. These checks cover data integrity.
Evaluate calibration, blending and selection effects for each science application.

[Input products](./products.csv) · [SHA-256 manifest](./SHA256SUMS) ·
[Pipeline snapshot](https://github.com/MaxRonce/MultimodalUniverse/tree/f056dcdf19538af70c244fcc6c61e5f45b57a479/scripts/roman) ·
[Questions and feedback](https://huggingface.co/datasets/MaxRonce/MMU_Roman_WFI/discussions)
"""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def enhance(original):
    if "## Data rights and reuse" in original:
        return original
    anchor = "## Read a cutout without downloading the collection"
    tail = "## Provenance and credit"
    check(original.count(anchor) == original.count(tail) == 1, "Unknown README layout")
    body = original.split(tail)[0].replace(anchor, ACCESS + anchor)
    return body + "#" + RIGHTS + "\n[Reuse notice](./LICENSE)\n\n" + CREDIT


def check_release(card):
    check("2,955,283" in card and "Partial upload" not in card and
          "SHA256SUMS" in card and "## Coverage and depth" in card,
          "Expected a complete Roman release")


def edit_hub(apply):
    from huggingface_hub import HfApi, CommitOperationAdd, get_token, hf_hub_download
    kw = dict(repo_id=REPO, repo_type="dataset")
    token = get_token()
    check(token or not apply, "Run hf auth login with a write token")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    head = api.repo_info(**kw, revision="main").sha

    def read(name, rev):
        return Path(hf_hub_download(**kw, filename=name, revision=rev,
                    endpoint="https://huggingface.co", token=token)).read_bytes()

    base = read("README.md", REV)
    check_release(base.decode())
    new = enhance(base.decode()).encode()
    current = read("README.md", head)
    check(current in (base, new), "README edited since release. Review it before updating.")
    docs = {"README.md": new, "LICENSE": RIGHTS.encode()}
    existing = {p.path for p in api.list_repo_tree(**kw, revision=head)}
    check({"SHA256SUMS", "products.csv", "hats", "gallery"} <= existing, "Missing release files")
    if "LICENSE" in existing:
        check(read("LICENSE", head) == docs["LICENSE"], "Existing LICENSE differs")
    changed = [k for k in docs if k not in existing or read(k, head) != docs[k]]
    print("Documentation changes", changed)
    if not apply:
        print(new.decode())
        return
    if changed:
        head = api.create_commit(**kw, revision="main", parent_commit=head,
            operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=docs[k]) for k in changed],
            commit_message="Document Roman reuse, observing programs, citations and LSDB access").oid
    for name in docs:
        check(read(name, head) == docs[name], "Read-back failed for " + name)
    print("Verified", URL + "/commit/" + head)


def metrics(card):
    check_release(card)
    result = {"roman_release_url": URL, "roman_data_revision": REV,
              "roman_candidates": 2955283, "roman_primary_partitions": 1832,
              "roman_kron_snr_min": 10, "roman_filters": 8}
    for b in BANDS:
        row, = [l for l in card.splitlines() if l.startswith("| " + b + " |")]
        _, covered, _, sn, depth = [v.strip() for v in row.strip("|").split("|")]
        prefix = "roman_" + b.lower()
        result[prefix + "_covered"] = int(covered.replace(",", ""))
        result[prefix + "_aperture_snr_ge10"] = int(sn.replace(",", ""))
        if depth != "—":
            result[prefix + "_depth_5sigma_ab_median"] = float(depth)
    return result


def edit_wandb(apply):
    import wandb
    link = (WORK / "gallery_exports/7752301/wandb-url.txt").read_text().strip()
    url = urlsplit(link)
    check(url.hostname in ("wandb.ai", "forge.coreweave.com"), "Unexpected W&B host")
    match = re.fullmatch(r"/(?:wandb/)?(maxronce-universit-de-tours/MMU-Roman)/runs/([\w-]+)(?:/overview)?/?", url.path)
    check(match, "Unexpected gallery URL. Check wandb-url.txt")
    path = "/".join(match.groups())
    base_url = "https://api.forge.coreweave.com" if url.hostname == "forge.coreweave.com" else "https://api.wandb.ai"
    def fetch():
        return wandb.Api(overrides={"base_url": base_url}).run(path)
    run = fetch()
    check(run.id == match[2] and run.summary.get("n_objects") == 630 and
          run.summary.get("n_overviews") == 7, "Unexpected run or incomplete gallery")
    with urlopen(URL + "/resolve/" + REV + "/README.md", timeout=60) as response:
        values = metrics(response.read().decode())
    begin, end = "[MMU Roman release]", "[/MMU Roman release]"
    block = f"""{begin}
Roman WFI commissioning · 2,955,283 extended-source candidates across 5 fields
160 × 160 pixels · 0.055 arcsec/pixel · up to 8 filters · best L4 Kron S/N ≥ 10
This gallery contains 630 examples. The roman_* summary fields describe the full release.
NASA Roman WFI via MAST/STScI · PIDs 01049, 01060, 01061, 01084, 01089
Curated by Maxime Ronceray · Computed on Rusty at the Flatiron Institute
Dataset, reuse terms and citation — {URL}
MMU paper — https://arxiv.org/abs/2412.02527
{end}"""
    old = run.notes or ""
    check(old.count(begin) == old.count(end) and old.count(begin) <= 1, "Check existing run notes")
    if begin in old:
        left, _, rest = old.partition(begin)
        check(end in rest, "Malformed release notes")
        updated = left + block + rest.partition(end)[2]
    else:
        updated = old + ("\n\n" if old else "") + block
    print(link, block, values, sep="\n")
    if not apply:
        return
    if updated != old:
        run.notes = updated
        run.update()
    delta = {k: v for k, v in values.items() if run.summary.get(k) != v}
    if delta:
        for k, v in delta.items():
            run.summary[k] = v
        run.summary.update()
    fresh = fetch()
    check(fresh.notes == updated and all(fresh.summary.get(k) == v for k, v in values.items())
          and fresh.summary.get("n_objects") == 630, "W&B read-back incomplete")
    print("Verified", link)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["hf", "wandb"])
    parser.add_argument("--apply", action="store_true", help="Write and verify. Default is preview.")
    args = parser.parse_args()
    (edit_hub if args.target == "hf" else edit_wandb)(args.apply)
