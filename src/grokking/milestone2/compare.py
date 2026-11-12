"""Stack the paper's Figure 2 above our Milestone 2 accuracy curve.

The default source is the bundled 600-dpi rendering of page 3 of
arXiv:2301.05217, under references/figures/.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from grokking.paths import PAPER_PAGE, REPORTS, MILESTONE2


# Figure 2 and its full caption on the 5100 x 6600, 600-dpi PDF page.
PAPER_FIGURE_BOUNDS = (870, 450, 4230, 1605)


def create_comparison(paper_page: Path, ours: Path, output: Path) -> Path:
    paper_page_image = Image.open(paper_page).convert("RGB")
    if paper_page_image.size != (5100, 6600):
        raise ValueError("paper page must be rendered at 600 dpi (5100 x 6600 pixels)")
    paper = paper_page_image.crop(PAPER_FIGURE_BOUNDS)
    our_plot = Image.open(ours).convert("RGB")
    our_plot = our_plot.resize((paper.width, round(our_plot.height * paper.width / our_plot.width)),
                               Image.Resampling.LANCZOS)

    margin = 120
    title_height = 95
    gap = 70
    footer_height = 95
    width = paper.width + 2 * margin
    height = (margin + title_height + paper.height + gap + title_height
              + our_plot.height + footer_height + margin)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 52)
    regular = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)

    draw.text((margin, margin), "Paper: Nanda et al. (2023), Figure 2 — five seeds",
              fill="#111827", font=bold)
    paper_y = margin + title_height
    canvas.paste(paper, (margin, paper_y))
    second_title_y = paper_y + paper.height + gap
    draw.text((margin, second_title_y), "Our Milestone 2 run — initialization seed 0",
              fill="#111827", font=bold)
    our_y = second_title_y + title_height
    canvas.paste(our_plot, (margin, our_y))
    draw.text((margin, our_y + our_plot.height + 30),
              "Paper source: arxiv.org/pdf/2301.05217, p. 3. Original paper figure preserved above.",
              fill="#374151", font=regular)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-page", type=Path,
                        default=PAPER_PAGE)
    parser.add_argument("--ours", type=Path, default=REPORTS / "milestone2/accuracy_seed0.png")
    parser.add_argument("--output", type=Path,
                        default=MILESTONE2 / "assets/paper_vs_ours_stacked.png")
    args = parser.parse_args()
    output = create_comparison(args.paper_page, args.ours, args.output)
    print(output)


if __name__ == "__main__":
    main()
