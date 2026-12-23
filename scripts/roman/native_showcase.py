"""Re-render the exact associations from a previous Roman showcase job."""
import json
import sys
from pathlib import Path

from roman_showcase import PdfPages, planes, plt, pull, render, COLORS


def main(source, out):
    rows = json.loads(source.read_text())
    out.mkdir(parents=True, exist_ok=False)
    images = [{} for _ in rows]
    for name in dict.fromkeys(n for row in rows for n in row["shown"]):
        paths, requests = [], {}
        for i, row in enumerate(rows):
            if name not in row["shown"]:
                continue
            meta = row[name]
            path = Path(meta["file"])
            if path not in paths:
                paths.append(path)
            requests[i] = paths.index(path), meta["row"], meta["separation_arcsec"]
        print(name, len(requests), flush=True)
        for i, (im, meta) in pull(paths, requests).items():
            if meta["object_id"] != rows[i][name]["object_id"]:
                raise ValueError(f"Changed input for candidate {i+1}, {name}")
            images[i][name] = render(planes(im))

    with PdfPages(out / "native.pdf") as pdf:
        for i, row in enumerate(rows):
            rank = i + 1
            n = len(row["shown"])
            fig = plt.figure(figsize=(3.7*n, 5.2), facecolor="#091221")
            fig.text(.035,.905,f"MMU    /    Candidate {rank:02d}",color="white",weight="bold",fontsize=17)
            ra, dec = row["ra_dec_deg"]
            fig.text(.035,.845,f"ICRS   {ra:.7f}°   {dec:+.7f}°     /     Full cutouts, different angular scales",color="#bad0e4",fontsize=10)
            for j, name in enumerate(row["shown"]):
                rgb, scale, bands = images[i][name]
                h,w = rgb.shape[:2]
                ax = fig.add_axes([(.08+j)/n,.17, .84/n,.60])
                ax.imshow(rgb,origin="lower",interpolation="none")
                ax.axis("off")
                ax.set_title(name,loc="left",color=COLORS[j],weight="bold",fontsize=12)
                ax.text(0,-.083, f"{w*scale:.2f}″ × {h*scale:.2f}″    /    {w} × {h} px", transform=ax.transAxes,color="white",fontsize=10)
                ax.text(0,-.15,bands,transform=ax.transAxes,color="#bad0e4",fontsize=9)
                ax.plot([.055,.055+1/(w*scale)],[.065]*2,transform=ax.transAxes,c="white",lw=2)
                ax.text(.08+1/(w*scale),.05,"1″",transform=ax.transAxes,color="white",fontsize=9)
                plt.imsave(out/f"{rank:02d}-{name.replace(' ','-')}.png",rgb,origin="lower")
            fig.text(.035,.018,"Independent asinh stretches   /   Native orientations   /   Display colours",color="#bad0e4",fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
    print(out / "native.pdf", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
