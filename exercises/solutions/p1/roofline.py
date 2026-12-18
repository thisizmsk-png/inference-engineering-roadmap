"""roofline.py - draw a log-log roofline chart as SVG, standard library only (MIT).

Input CSV (header required): name,intensity,gflops
  intensity = FLOPs per byte of DRAM traffic you assume or measured; gflops = achieved rate.
Run:
  python3 roofline.py points.csv --peak-gflops 200 --peak-gbs 100 -o roofline.svg
"""
import argparse
import csv
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--peak-gflops", type=float, required=True)
    ap.add_argument("--peak-gbs", type=float, required=True)
    ap.add_argument("-o", "--out", default="roofline.svg")
    a = ap.parse_args()
    pts = [(r["name"], float(r["intensity"]), float(r["gflops"])) for r in csv.DictReader(open(a.csv))]

    W, H, L, B = 720, 480, 70, 50                    # size and left/bottom margins
    xmin, xmax = 1 / 16, 256
    ymin = min([p[2] for p in pts] + [a.peak_gflops / 1000]) / 2
    ymax = a.peak_gflops * 2

    def X(v):
        return L + (math.log2(v) - math.log2(xmin)) / (math.log2(xmax) - math.log2(xmin)) * (W - L - 20)

    def Y(v):
        return H - B - (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)) * (H - B - 20)

    ridge = a.peak_gflops / a.peak_gbs
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="12">' % (W, H),
         '<rect width="100%" height="100%" fill="white"/>']
    # roof: bandwidth slope up to the ridge point, flat compute ceiling after it
    roof = [(xmin, a.peak_gbs * xmin), (ridge, a.peak_gflops), (xmax, a.peak_gflops)]
    s.append('<polyline fill="none" stroke="black" stroke-width="2" points="%s"/>' %
             " ".join("%.1f,%.1f" % (X(x), Y(max(y, ymin))) for x, y in roof))
    s.append('<text x="%.1f" y="%.1f">ridge %.2f FLOP/B</text>' % (X(ridge) + 4, Y(a.peak_gflops) + 16, ridge))
    s.append('<text x="%.1f" y="%.1f">peak %.0f GFLOP/s, %.0f GB/s</text>' % (X(ridge) + 4, Y(a.peak_gflops) - 6, a.peak_gflops, a.peak_gbs))
    for xt in [1 / 16, 1 / 4, 1, 4, 16, 64, 256]:          # axes ticks
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#ddd"/>' % (X(xt), 20, X(xt), H - B))
        s.append('<text x="%.1f" y="%d" text-anchor="middle">%g</text>' % (X(xt), H - B + 16, xt))
    e = math.floor(math.log10(ymin))
    while 10 ** e <= ymax:
        if 10 ** e >= ymin:
            s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#ddd"/>' % (L, Y(10 ** e), W - 20, Y(10 ** e)))
            s.append('<text x="%d" y="%.1f" text-anchor="end">%g</text>' % (L - 6, Y(10 ** e) + 4, 10 ** e))
        e += 1
    s.append('<text x="%d" y="%d" text-anchor="middle">arithmetic intensity (FLOP/byte, log scale)</text>' % (W // 2, H - 10))
    s.append('<text x="16" y="%d" transform="rotate(-90 16 %d)" text-anchor="middle">GFLOP/s (log scale)</text>' % (H // 2, H // 2))
    for name, ai, g in pts:
        bound = min(a.peak_gflops, a.peak_gbs * ai)
        s.append('<circle cx="%.1f" cy="%.1f" r="5" fill="#1f6feb"/>' % (X(ai), Y(g)))
        right = X(ai) > W - 220                       # keep labels inside the canvas
        s.append('<text x="%.1f" y="%.1f" text-anchor="%s">%s (%.0f%% of roof)</text>' % (
            X(ai) + (-8 if right else 8), Y(g) + 4, "end" if right else "start", name, 100 * g / bound))
    s.append("</svg>")
    open(a.out, "w").write("\n".join(s))
    print("wrote", a.out, "| ridge point %.2f FLOP/byte" % ridge)


if __name__ == "__main__":
    main()
