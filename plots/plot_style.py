"""Four-column, fully boxed layouts adapted from the downloaded oral papers."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#2166ac"
ORANGE = "#d95f02"
GREEN = "#238b45"
PURPLE = "#7a5195"
GREY = "#737373"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, GREY]
# Light-to-dark precision palette follows Kumar et al., Fig. 2.
BITS = {16: "#858585", 8: "#b8d6ee", 4: "#58a5d6", 3: "#2166ac", 2: "#08306b"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.3,
    "axes.labelsize": 7.3, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5, "axes.linewidth": 0.65,
    "lines.linewidth": 1.15, "lines.markersize": 3.2,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "stix", "savefig.dpi": 300,
})


def panels(rows=1, height=2.02, top=0.80, bottom=0.25, wspace=0.43):
    fig, axs = plt.subplots(rows, 4, figsize=(7.1, height), squeeze=False)
    fig.subplots_adjust(left=0.069, right=0.995, bottom=bottom, top=top,
                        wspace=wspace, hspace=0.32)
    for ax in axs.flat:
        ax.grid(True, color="#cecece", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    return fig, axs


def tag(ax, letter, text):
    ax.text(0.0, 1.045, f"({letter}) {text}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.3)


def ticks(ax, axis, vals, labels=None):
    getattr(ax, f"set_{axis}ticks")(vals)
    getattr(ax, f"set_{axis}ticklabels")(labels or [str(x) for x in vals])


def legend(fig, handles, labels, ncol=4, y=0.995):
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, y),
                      ncol=ncol, frameon=True, fancybox=False, edgecolor="#cccccc",
                      borderpad=0.25, handlelength=1.8, columnspacing=1.0)


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(ROOT / f"figures/{name}.svg", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
