"""Figures of the sentence segmentation report, in English and Thai.

python docs/report/figures.py   # writes docs/report/fig/{en,th}/*.pdf (needs matplotlib, a Thai font)

Our scores come from bench/README.md; OpenThai2.0-NLP-Core-Lite and SaT come from the per-set results of
OpenThai2.0-NLP-Core-Benchmark 1.0 (results/expected.json).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ["alt", "pud", "sukity", "opus100"]
FORMS = ["", "-nospace", "-asr"]

PER_SET = {  # boundary F1, test
    "large": dict(zip([s + f for s in SETS for f in FORMS],
                      [91.9, 90.0, 87.0, 90.7, 86.7, 85.7, 79.8, 79.5, 78.8, 75.1, 68.2, 67.3])),
    "base": dict(zip([s + f for s in SETS for f in FORMS],
                     [92.0, 88.3, 85.1, 89.2, 83.2, 82.4, 78.8, 74.2, 72.6, 74.8, 64.0, 64.6])),
    "small": dict(zip([s + f for s in SETS for f in FORMS],
                      [90.6, 85.4, 83.1, 88.1, 79.0, 77.5, 78.9, 72.5, 70.4, 73.2, 64.2, 64.5])),
    "corelite": {"alt": 87.13, "alt-nospace": 81.92, "alt-asr": 79.28, "pud": 87.6, "pud-nospace": 78.02,
                 "pud-asr": 76.21, "sukity": 88.68, "sukity-nospace": 80.76, "sukity-asr": 79.19,
                 "opus100": 73.23, "opus100-nospace": 65.58, "opus100-asr": 65.52},
    "sat": {"alt": 89.09, "alt-nospace": 79.25, "alt-asr": 75.97, "pud": 88.12, "pud-nospace": 78.03,
            "pud-asr": 76.13, "sukity": 86.42, "sukity-nospace": 76.77, "sukity-asr": 74.58,
            "opus100": 74.85, "opus100-nospace": 64.21, "opus100-asr": 66.05},
}
PARAMS = {"large": 353, "base": 122, "small": 40, "corelite": 26.5, "sat": 277}  # millions, as shipped
COLORS = {"large": "#1f4e79", "base": "#2e75b6", "small": "#9dc3e6", "corelite": "#c55a11", "sat": "#7f7f7f"}

TEXT = {
    "en": {
        "large": "thai-nlp-sent-large", "base": "thai-nlp-sent-base", "small": "thai-nlp-sent-small",
        "corelite": "OpenThai2.0-NLP-Core-Lite", "sat": "SaT-12l-sm (tuned)",
        "params": "parameters (millions, log scale)", "f1": "boundary F1, mean of 12 sets",
        "f1set": "boundary F1", "forms": ["as written", "no spaces", "no spaces or punctuation"],
        "dev": "development (9 sets)", "test": "test (12 sets)", "score": "boundary F1",
        "runs": ["g2\nbase", "g3\nbase", "L1\nlarge", "b1\nbase", "s2\nsmall", "s3\nsmall"],
        "sets": {"alt": "ALT", "pud": "PUD", "sukity": "sukity", "opus100": "OPUS"},
    },
    "th": {
        "large": "thai-nlp-sent-large", "base": "thai-nlp-sent-base", "small": "thai-nlp-sent-small",
        "corelite": "OpenThai2.0-NLP-Core-Lite", "sat": "SaT-12l-sm (ปรับแล้ว)",
        "params": "จำนวนพารามิเตอร์ (ล้าน, สเกลลอการิทึม)", "f1": "Boundary F1 เฉลี่ย 12 ชุด",
        "f1set": "Boundary F1", "forms": ["เขียนปกติ", "ไม่มีช่องว่าง", "ไม่มีช่องว่างและเครื่องหมายวรรคตอน"],
        "dev": "ชุดพัฒนา (9 ชุด)", "test": "ชุดทดสอบ (12 ชุด)", "score": "Boundary F1",
        "runs": ["g2\nbase", "g3\nbase", "L1\nlarge", "b1\nbase", "s2\nsmall", "s3\nsmall"],
        "sets": {"alt": "ALT", "pud": "PUD", "sukity": "sukity", "opus100": "OPUS"},
    },
}


def mean12(name):
    return sum(PER_SET[name].values()) / 12


def setup(lang):
    fam = "Noto Sans Thai" if lang == "th" else "DejaVu Sans"
    names = {f.name for f in font_manager.fontManager.ttflist}
    if fam not in names:
        raise SystemExit(f"font {fam!r} not found")
    plt.rcParams.update({"font.family": ["DejaVu Sans", fam], "mathtext.fontset": "dejavusans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})


def size_vs_f1(t, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    offsets = {"large": (-8, 2, "right"), "base": (-8, 6, "right"), "small": (8, -6, "left"),
               "corelite": (0, 10, "center"), "sat": (8, -8, "left")}
    for k in ["large", "base", "small", "corelite", "sat"]:
        ax.scatter(PARAMS[k], mean12(k), s=46, color=COLORS[k], zorder=3)
        dx, dy, ha = offsets[k]
        ax.annotate(f"{t[k]}\n{mean12(k):.1f}", (PARAMS[k], mean12(k)), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.5, va="center", ha=ha)
    ax.plot([PARAMS[k] for k in ["small", "base", "large"]], [mean12(k) for k in ["small", "base", "large"]],
            color=COLORS["base"], lw=1, zorder=2)
    ax.axhline(mean12("corelite"), color=COLORS["corelite"], lw=0.8, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(12, 1200); ax.set_ylim(76.5, 82.8)
    ax.set_xlabel(t["params"]); ax.set_ylabel(t["f1"])
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def per_set(t, out):
    systems = ["large", "base", "small", "corelite", "sat"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    w = 0.16
    for ax, form, title in zip(axes, FORMS, t["forms"]):
        for j, k in enumerate(systems):
            xs = [i + (j - 2) * w for i in range(4)]
            ax.bar(xs, [PER_SET[k][s + form] for s in SETS], w, color=COLORS[k], label=t[k])
        ax.set_xticks(range(4)); ax.set_xticklabels([t["sets"][s] for s in SETS], fontsize=8)
        ax.set_title(title, fontsize=9); ax.set_ylim(55, 95)
    axes[0].set_ylabel(t["f1set"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out); plt.close(fig)


def dev_test(t, out):
    dev = [79.2, 79.4, 83.0, 80.9, 79.2, 79.7]
    test = [77.07, 77.62, 81.73, 79.10, 77.28, 77.51]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    xs = range(len(dev)); w = 0.38
    ax.bar([x - w / 2 for x in xs], dev, w, color="#bdd7ee", label=t["dev"])
    ax.bar([x + w / 2 for x in xs], test, w, color=COLORS["large"], label=t["test"])
    ax.axhline(mean12("corelite"), color=COLORS["corelite"], lw=0.9, ls="--", label=t["corelite"])
    for x, v in zip(xs, test):
        ax.text(x + w / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(list(xs)); ax.set_xticklabels(t["runs"], fontsize=7.5)
    ax.set_ylim(74, 84.5); ax.set_ylabel(t["score"]); ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


for lang in ("en", "th"):
    setup(lang)
    d = os.path.join(HERE, "fig", lang); os.makedirs(d, exist_ok=True)
    size_vs_f1(TEXT[lang], os.path.join(d, "size_vs_f1.pdf"))
    per_set(TEXT[lang], os.path.join(d, "per_set.pdf"))
    dev_test(TEXT[lang], os.path.join(d, "dev_test.pdf"))
    print("wrote", d)
