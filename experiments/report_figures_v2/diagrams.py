"""Hand-specified technical diagrams, written twice from ONE definition:
  * reports/report_figures_v2/diagrams/<name>.drawio  editable in diagrams.net (File > Open), and
  * reports/report_figures_v2/<name>.png              the same layout rendered for the report.
Every box and arrow is placed explicitly below (coordinates in pixels); names and shapes follow the code
(src/wpp/contrastive.py, scripts/train_contrastive.py, scripts/fuse_candidates.py).

  python experiments/report_figures_v2/diagrams.py
"""
from __future__ import annotations

from html import escape

from matplotlib.patches import FancyBboxPatch

from common import OUT, plt

C = {"data": "#24324f", "proc": "#0a8a7b", "model": "#c7682a", "loss": "#b03a48", "out": "#3d6b4a", "grey": "#5b6b82",
     "light": "#e8eef4"}
FONT = 19                                   # px on the canvas; about 9-10 pt when the figure fills the page width


def render(name, W, H, nodes, edges, title=None):
    # ---- PNG -------------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(W / 100, H / 100)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_axis_off()
    pos = {}
    for n in nodes:
        nid, x, y, w, h, text, kind = n[:7]; fs = n[7] if len(n) > 7 else FONT
        fill = C[kind]; tc = "#1b2333" if kind == "light" else "white"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10", fc=fill,
                                    ec="#8899aa" if kind == "light" else "none", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs * 0.72, color=tc, linespacing=1.25)
        pos[nid] = (x, y, w, h)
    for e in edges:
        a, b = pos[e[0]], pos[e[1]]; lab = e[2] if len(e) > 2 else ""
        ax_, ay, aw, ah = a; bx, by, bw, bh = b
        cl = lambda v, lo, hi: max(lo, min(hi, v))  # noqa: E731
        bcx, bcy = bx + bw / 2, by + bh / 2
        if by >= ay + ah:                                   # target below: straight down where the boxes overlap
            x0 = cl(bcx, ax_ + 15, ax_ + aw - 15); p0 = (x0, ay + ah); p1 = (cl(x0, bx + 15, bx + bw - 15), by)
        elif by + bh <= ay:                                 # target above
            x0 = cl(bcx, ax_ + 15, ax_ + aw - 15); p0 = (x0, ay); p1 = (cl(x0, bx + 15, bx + bw - 15), by + bh)
        else:                                               # side by side
            y0 = cl(bcy, ay + 12, ay + ah - 12); right = bx >= ax_ + aw
            p0 = (ax_ + aw, y0) if right else (ax_, y0)
            p1 = (bx if right else bx + bw, cl(y0, by + 12, by + bh - 12))
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.6, mutation_scale=18))
        if lab:
            ax.text((p0[0] + p1[0]) / 2 + 8, (p0[1] + p1[1]) / 2, lab, fontsize=FONT * 0.62, color="#333", va="center")
    if title:
        ax.text(W / 2, 22, title, ha="center", va="center", fontsize=FONT * 0.8, color="#24324f", fontweight="bold")
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white"); plt.close(fig)
    # ---- draw.io (editable) ----------------------------------------------------------------------------------
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for n in nodes:
        nid, x, y, w, h, text, kind = n[:7]; fs = n[7] if len(n) > 7 else FONT
        val = escape(text).replace("\n", "&lt;br&gt;")
        fc = "#1b2333" if kind == "light" else "#ffffff"
        style = f"rounded=1;whiteSpace=wrap;html=1;fillColor={C[kind]};strokeColor=none;fontColor={fc};fontSize={int(fs * 0.75)};"
        cells.append(f'<mxCell id="{nid}" value="{val}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for i, e in enumerate(edges):
        lab = escape(e[2]) if len(e) > 2 else ""
        cells.append(f'<mxCell id="e{i}" value="{lab}" style="endArrow=block;html=1;rounded=0;strokeColor=#444444;fontSize=12;" '
                     f'edge="1" parent="1" source="{e[0]}" target="{e[1]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    if title:
        cells.append(f'<mxCell id="title" value="{escape(title)}" style="text;html=1;fontSize=16;fontStyle=1;align=center;" vertex="1" parent="1">'
                     f'<mxGeometry x="0" y="5" width="{W}" height="34" as="geometry"/></mxCell>')
    xml = (f'<mxfile host="app.diagrams.net"><diagram name="{name}"><mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" '
           f'pageWidth="{W}" pageHeight="{H}"><root>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    d = OUT / "diagrams"; d.mkdir(exist_ok=True); (d / f"{name}.drawio").write_text(xml, encoding="utf-8")
    print("wrote", name)


def pipeline():
    W, H = 1000, 640; w, h = 290, 96
    x1, x2, x3 = 20, 355, 690
    nodes = [("csv", x1, 60, w, h, "Annotation CSVs\nsentence_id, query_id\n(+ is_present for train)", "data"),
             ("vid", x1, 190, w, h, "Query + sentence videos\n.mp4, 300 x 300", "data"),
             ("mp", x2, 190, w, h, "MediaPipe Holistic\nVIDEO mode, ~15 frames/s\n(wpp.extract)", "proc"),
             ("npz", x2, 320, w, h, "Landmark files (.npz)\npose 33, hands 21+21, face\nNaN = not detected", "out"),
             ("feat", x2, 450, w, h, "featurize()\ntrim idle frames, normalise\n-> 100 numbers per frame", "proc"),
             ("enc", x3, 450, w, h, "4 trained models (seeds)\nshared Transformer encoder\nsigma in 4 mirror views", "model"),
             ("lex", x3, 320, w, h, "Exemplar score\n(training sentences\nof the same query)", "model"),
             ("fuse", x3, 190, w, h, "Fusion: z-mean, percentiles\n0.75 model + 0.25 exemplar", "loss"),
             ("sub", x3, 60, w, h, "Threshold -> is_present\nsubmission CSV", "out"),
             ("split", x1, 450, w, h, "Folds (wpp.splits)\nfit 70% / sel 10% / dev 20%", "grey")]
    edges = [("vid", "mp"), ("mp", "npz"), ("npz", "feat"), ("feat", "enc"), ("enc", "lex"), ("lex", "fuse"),
             ("fuse", "sub"), ("csv", "vid"), ("split", "feat")]
    render("D1_pipeline", W, H, nodes, edges, "System pipeline: from videos to the submission file")


def encoder():
    W, H = 1000, 960; x = 170; w = 660; h = 78
    nodes = [("in", x, 55, w, h, "Input sequence X: T frames x 100 numbers (standardised)", "data"),
             ("stem", x, 160, w, h, "Stem: Linear 100 -> 256, GELU, Dropout 0.1,\nLinear 256 -> 256", "proc"),
             ("conv", x, 265, w, h, "Temporal Conv1d (kernel 5, 8 groups) + GELU\n+ LayerNorm, added back (residual)", "proc"),
             ("pos", x, 370, w, h, "+ learned position embedding (frame index)\n+ domain embedding (0 = sentence, 1 = query)", "proc"),
             ("tf", x - 50, 475, w + 100, 250, "", "light"),
             ("tfl", x, 485, w, 40, "Transformer encoder layer, repeated 4 times (nn.TransformerEncoder)", "light", 17),
             ("ln1", x, 535, w, 70, "LayerNorm -> multi-head self-attention\n(8 heads x 32 dims) -> add", "model", 18),
             ("ln2", x, 640, w, 70, "LayerNorm -> feed-forward 256 -> 1024 -> 256\n(GELU) -> add", "model", 18),
             ("norm", x, 760, w, h - 10, "Final LayerNorm -> h  (T x 256)", "grey"),
             ("z", 40, 860, 440, 85, "Frame embeddings z = normalise(h)\nT x 256, each of length 1", "out"),
             ("v", 520, 860, 440, 85, "Pooled vector v = normalise(sum w_t h_t)\nw = softmax(Linear(h)); 256 numbers", "out")]
    edges = [("in", "stem"), ("stem", "conv"), ("conv", "pos"), ("pos", "tfl"), ("tfl", "ln1"), ("ln1", "ln2"), ("ln2", "norm"),
             ("norm", "z"), ("norm", "v")]
    render("D2_encoder", W, H, nodes, edges, "SpotEncoder: the same weights encode query and sentence videos")


def matching():
    W, H = 1000, 760; w = 290; h = 92
    nodes = [("zs", 20, 60, w, h, "Sentence frames z_s\n(Ts x 256)", "out"), ("zq", 355, 60, w, h, "Query frames z_q (Tq x 256)\npooled query v_q (256)", "out"),
             ("A", 20, 200, w, h, "Similarity matrix\nA = z_s z_q^T  (Ts x Tq)\ncosine of every frame pair", "proc"),
             ("tr", 20, 340, w, h, "Soft alignment trace a[t]\nsoftmax over query frames,\nweighted similarity (Ts)", "proc"),
             ("mil", 20, 480, w, h, "MIL pooling of a: means over\nwindows 1,5,9,17,33 -> max;\ntop-5, mean, max of A", "proc"),
             ("xa", 355, 340, w, h, "Cross-attention\nv_q attends over z_s\n-> c (256)", "proc"),
             ("head", 355, 480, w, h, "Head MLP (1032 -> 256 -> 1)\nlogit, trained with BCE", "grey"),
             ("sig", 690, 200, w, h, "Deployed score\nsigma = max_t <z_s[t], v_q>", "model"),
             ("hm", 690, 340, w, h, "4 mirror views\nmax((plain + both)/2,\n(q-mirror + s-mirror)/2)", "model"),
             ("use", 690, 480, w, h, "-> seed ensemble,\nfusion, threshold", "loss"),
             ("note", 20, 625, 960, 100, "Training uses the head (BCE) and MIL-NCE; inference uses sigma, which scored higher on sel\n"
              "(P1b_pair_s0_e40: head 0.764, sigma with mirror views 0.791 sel AUC).", "light", 18)]
    edges = [("zs", "A"), ("A", "tr"), ("tr", "mil"), ("mil", "head"), ("zq", "xa"), ("xa", "head"), ("zq", "sig"),
             ("sig", "hm"), ("hm", "use")]
    render("D3_matching", W, H, nodes, edges, "After encoding: matching head (training) and the deployed score sigma")


def milnce():
    W, H = 1000, 720; w = 440; h = 86
    L, R = 30, 530
    nodes = [("b", L, 60, w, h, "Mini-batch of 32 (sentence, query) pairs\nwith labels y", "data"),
             ("p", L, 190, w, h, "Keep the positive pairs (y = 1)\nfewer than 2 -> MIL-NCE = 0", "proc"),
             ("e", L, 320, w, h, "Encode: sentence frames z_s,i\nand pooled query vectors v_q,j", "model"),
             ("s", L, 450, w, h, "sigma_ij = max over t of <z_s,i[t], v_q,j>\n(the best frame: multiple-instance step)", "proc"),
             ("m", R, 450, w, h, "Mask cell (i, j) if same query sign\nor a known positive in the fit labels", "loss"),
             ("t", R, 320, w, h, "Divide by temperature tau = 0.07", "proc"),
             ("ce", R, 190, w, h, "Cross-entropy, target = diagonal\nrows (sentence->query) + columns", "loss"),
             ("l", R, 60, w, h, "L_NCE = 1/2 (CE_rows + CE_cols)", "loss"),
             ("bce", L, 600, w, h, "BCE on the head logit\n(label smoothing 0.1), all 32 pairs", "grey"),
             ("tot", R, 600, w, h, "Total loss  L = BCE + 0.3 x L_NCE\n(AdamW, 40 epochs)", "out")]
    edges = [("b", "p"), ("p", "e"), ("e", "s"), ("s", "m"), ("m", "t"), ("t", "ce"), ("ce", "l"), ("bce", "tot")]
    render("D4_milnce", W, H, nodes, edges, "MIL-NCE workflow in one training step (wpp.contrastive.mil_nce)")


if __name__ == "__main__":
    pipeline(); encoder(); matching(); milnce()
