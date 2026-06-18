from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


COLORS = {
    "seq": "#E5E7EB",
    "gt": "#16A34A",
    "direct": "#F59E0B",
    "af": "#7C3AED",
    "text": "#111827",
    "muted": "#6B7280",
    "grid": "#D1D5DB",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def wrap_label(text: str | None, width: int = 42) -> str:
    if not text:
        return "unknown function"
    return "\n".join(textwrap.wrap(text, width=width))


def span_xy(span: list[Any]) -> tuple[int, int]:
    return int(span[0]), int(span[1])


def span_label(span: list[Any]) -> str:
    s, e = span_xy(span)
    return f"[{s},{e})"


def add_sequence_axis(ax: plt.Axes, seq_len: int, y: float, xlim: tuple[int, int]) -> None:
    left, right = xlim
    ax.add_patch(
        Rectangle(
            (left, y - 0.045),
            right - left,
            0.09,
            facecolor=COLORS["seq"],
            edgecolor="none",
            zorder=0,
        )
    )
    ax.text(
        right,
        y + 0.12,
        f"L={seq_len}",
        ha="right",
        va="bottom",
        fontsize=7,
        color=COLORS["muted"],
    )


def add_span(
    ax: plt.Axes,
    span: list[Any],
    y: float,
    height: float,
    color: str,
    *,
    alpha: float = 0.85,
    edge: str | None = None,
    lw: float = 0.8,
    label_text: str | None = None,
    zorder: int = 3,
) -> None:
    s, e = span_xy(span)
    if e <= s:
        return
    ax.add_patch(
        Rectangle(
            (s, y - height / 2),
            e - s,
            height,
            facecolor=color,
            edgecolor=edge if edge is not None else color,
            linewidth=lw,
            alpha=alpha,
            zorder=zorder,
        )
    )
    if label_text:
        ax.text(
            (s + e) / 2,
            y,
            label_text,
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if alpha > 0.35 else COLORS["text"],
            zorder=zorder + 1,
        )


def draw_single_case(
    ax: plt.Axes,
    case: dict[str, Any],
    title: str,
    *,
    xlim: tuple[int, int] | None = None,
    af_top_n: int = 4,
) -> None:
    seq_len = int(case["sequence_length"])
    gt_spans = case.get("all_gold_spans_0based") or [case["gold_span_0based"]]
    direct_spans = case.get("proloc_direct_topk_spans", [])[:3]
    af_spans = case.get("proloc_af_topk_spans", [])[:af_top_n]

    if xlim is None:
        xlim = (0, seq_len)
    xlim = (max(0, xlim[0]), min(seq_len, xlim[1]))

    rows = [("Ground truth", 2.4), ("ProLoc-Direct", 1.35), ("ProLoc-AF top-K", 0.3)]
    for _, y in rows:
        add_sequence_axis(ax, seq_len, y, xlim)

    for span in gt_spans:
        add_span(ax, span, 2.4, 0.42, COLORS["gt"], alpha=0.9, label_text=span_label(span))

    for idx, span in enumerate(direct_spans):
        add_span(
            ax,
            span,
            1.35,
            0.38,
            COLORS["direct"],
            alpha=0.88 if idx == 0 else 0.28,
            label_text=span_label(span) if idx == 0 else None,
        )

    for idx, span in enumerate(af_spans):
        add_span(
            ax,
            span,
            0.3,
            0.34,
            COLORS["af"],
            alpha=max(0.18, 0.82 - 0.16 * idx),
            label_text=span_label(span) if idx < 2 else None,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(-0.25, 2.9)
    ax.set_yticks([y for _, y in rows])
    ax.set_yticklabels([label for label, _ in rows], fontsize=8)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.45, linewidth=0.6)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9CA3AF")


def draw_multi_function_case(ax: plt.Axes, protein_case: dict[str, Any], title: str) -> None:
    seq_len = int(protein_case["sequence_length"])
    functions = protein_case["functions"][:4]
    xlim = (0, seq_len)
    y_positions = list(range(len(functions)))[::-1]

    for y, func in zip(y_positions, functions):
        add_sequence_axis(ax, seq_len, y, xlim)
        gt = func["gold_span_0based"]
        direct = func.get("proloc_direct_topk_spans", [])[:1]
        af = func.get("proloc_af_topk_spans", [])[:1]

        # Three thin sub-tracks within one function row: GT, Direct, AF.
        add_span(ax, gt, y + 0.18, 0.16, COLORS["gt"], alpha=0.9)
        if direct:
            add_span(ax, direct[0], y, 0.16, COLORS["direct"], alpha=0.82)
        if af:
            add_span(ax, af[0], y - 0.18, 0.16, COLORS["af"], alpha=0.76)

        label = f"{func['interpro_id']} | {func.get('kind')}\n{wrap_label(func.get('function_text'), 34)}"
        ax.text(
            -0.015,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.2,
            color=COLORS["text"],
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, len(functions) - 0.35)
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.45, linewidth=0.6)
    ax.tick_params(axis="x", labelsize=8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9CA3AF")


def find_case(items: list[dict[str, Any]], protein_id: str, interpro_id: str | None = None) -> dict[str, Any]:
    for item in items:
        if item.get("protein_id") == protein_id and (interpro_id is None or item.get("interpro_id") == interpro_id):
            return item
    raise KeyError(f"Case not found: {protein_id} {interpro_id}")


def choose_xlim(case: dict[str, Any], pad: int = 55) -> tuple[int, int]:
    spans = case.get("all_gold_spans_0based") or [case["gold_span_0based"]]
    seq_len = int(case["sequence_length"])
    left = max(0, min(s[0] for s in spans) - pad)
    right = min(seq_len, max(s[1] for s in spans) + pad)
    return left, right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("/home/zfs01/liups/ProtST-main/paper_eval/case_selection"),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("/home/zfs01/liups/ProtST-main/paper_eval/case_selection/proloc_case_figure"),
    )
    args = parser.parse_args()

    recommended = load_json(args.case_dir / "recommended_cases.json")
    visible = load_json(args.case_dir / "visible_multi_toprank_recommended.json")
    multi_func = load_json(args.case_dir / "multi_function_protein_cases.json")

    domain_case = find_case(recommended["domain_recommended"], "A0A022QBM4", "IPR001305")
    short_site_case = find_case(recommended["short_site_recommended"], "A0A023EMN4", "IPR018114")
    visible_case = find_case(visible, "A0A023DAR9", "IPR018225")
    multi_function_case = next(item for item in multi_func if item["protein_id"] == "A0A015JVF1")

    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(9.2, 8.8), constrained_layout=False)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.05, 1.05, 1.15, 1.75], hspace=0.65)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]

    draw_single_case(
        axes[0],
        domain_case,
        "A  Long domain localization: DnaJ cysteine-rich domain",
        xlim=(0, domain_case["sequence_length"]),
        af_top_n=3,
    )
    draw_single_case(
        axes[1],
        short_site_case,
        "B  Short active-site localization: trypsin-family histidine active site",
        xlim=choose_xlim(short_site_case, pad=55),
        af_top_n=2,
    )
    draw_single_case(
        axes[2],
        visible_case,
        "C  Visible multi-site recovery: transaldolase active sites",
        xlim=choose_xlim(visible_case, pad=45),
        af_top_n=2,
    )
    draw_multi_function_case(
        axes[3],
        multi_function_case,
        "D  Same protein, different functional queries: Thiolase protein A0A015JVF1",
    )

    legend_handles = [
        Line2D([0], [0], color=COLORS["gt"], lw=7, label="Ground truth"),
        Line2D([0], [0], color=COLORS["direct"], lw=7, label="ProLoc-Direct"),
        Line2D([0], [0], color=COLORS["af"], lw=7, label="ProLoc-AF proposal"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.56, 0.995),
        fontsize=8.5,
    )
    fig.suptitle(
        "Representative text-guided protein functional-region localization cases",
        x=0.53,
        y=1.025,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.52,
        0.012,
        "Residue coordinate (0-based). Rectangles denote predicted or annotated spans; multiple AF proposals are shown with decreasing opacity.",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=COLORS["muted"],
    )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = args.output_prefix.with_suffix(".png")
    pdf_path = args.output_prefix.with_suffix(".pdf")
    svg_path = args.output_prefix.with_suffix(".svg")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    print(f"saved {png_path}")
    print(f"saved {pdf_path}")
    print(f"saved {svg_path}")


if __name__ == "__main__":
    main()
