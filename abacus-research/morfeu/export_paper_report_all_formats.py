# -*- coding: utf-8 -*-
import os, re, io, base64, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from markdown_it import MarkdownIt
import weasyprint


# =============================================================================
# 1. HIGH-DPI FLOWCHART (WITH LATENCY-AWARE FUTILITY TIE-BREAKING)
# =============================================================================
def render_flowchart_png_b64():
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 112)
    ax.axis("off")

    box_main = dict(boxstyle="round,pad=0.48", facecolor="#eef4fb", edgecolor="#2b5c8f", linewidth=1.6)
    box_gate = dict(boxstyle="round,pad=0.48", facecolor="#fff8e7", edgecolor="#c87f0a", linewidth=1.6)
    box_warm = dict(boxstyle="round,pad=0.48", facecolor="#f3f4f6", edgecolor="#6b7280", linewidth=1.4)
    box_eff  = dict(boxstyle="round,pad=0.52", facecolor="#e6f6ec", edgecolor="#1b7f46", linewidth=1.8)
    box_gray = dict(boxstyle="round,pad=0.52", facecolor="#fff4db", edgecolor="#d97706", linewidth=1.8)
    box_fut  = dict(boxstyle="round,pad=0.52", facecolor="#fdecec", edgecolor="#b91c1c", linewidth=1.8)
    box_tb   = dict(boxstyle="round,pad=0.52", facecolor="#ede9fe", edgecolor="#6d28d9", linewidth=1.8)

    ax.text(50, 105, "Fim da Rodada t do MAB", ha="center", va="center", fontsize=10, fontweight="bold", bbox=box_main)
    ax.text(50, 88, "Portão de Entrada (Limite Inferior Estrito):\nt >= 1   e   n_L >= 4   e   n_R >= 4 ?", ha="center", va="center", fontsize=9.2, fontweight="bold", bbox=box_gate)

    ax.text(17, 65, "Zona: warmup_ineligible\n(n_L < 4 ou n_R < 4)\nContinua amostrando obrigatoriamente", ha="center", va="center", fontsize=8.3, bbox=box_warm)
    ax.text(66, 65, "Calcula Variância Pareada Intra-Documento:\nsigma_paired = (sigma_within + sigma_LR)/2,\nDelta = mu_L - mu_R,  SE_atual (z=1,645)  e  SE_futuro (gamma=0,5)", ha="center", va="center", fontsize=8.4, fontweight="bold", bbox=box_main)

    ax.text(17, 36, "ZONA DE EFICÁCIA (Para!)\nDelta >= SE_atual\nLíder L supera Vice-Líder com\n95% de confiança estatística", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#114f2b", bbox=box_eff)
    ax.text(49, 36, "ZONA CINZA (Continua!)\nSE_futuro <= Delta < SE_atual\nDisputa aberta: coleta novas amostras\naté a incerteza se resolver", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7c4200", bbox=box_gray)
    ax.text(82, 36, "ZONA DE FUTILIDADE (Para!)\nDelta < SE_futuro\nEmpate estatístico comprovado:\ndiferença abaixo da resolução futura", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7f1d1d", bbox=box_fut)

    ax.text(68, 10, "DESEMPATE CONSCIENTE DE LATÊNCIA (Latency-Aware Tie-Breaking)\nBanda de Equivalência E = { o elegível : mu_L - mu_o <= SE_futuro }\nSeleciona o* = argmin_{o in E} mean_time(o) e equaliza qualidade de E no SampleBasedCostModel (Fase 2)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#4c1d95", bbox=box_tb)

    arrow_kw = dict(arrowstyle="-|>", color="#374151", lw=1.5, mutation_scale=13)
    ax.annotate("", xy=(50, 96), xytext=(50, 100.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(17, 74), xytext=(38, 81), arrowprops=arrow_kw)
    ax.text(23, 79, "Não", fontsize=8.4, fontweight="bold", color="#4b5563")
    ax.annotate("", xy=(66, 74), xytext=(58, 81), arrowprops=arrow_kw)
    ax.text(63, 78.5, "Sim (Habilita Teste)", fontsize=8.4, fontweight="bold", color="#1e40af")

    ax.annotate("", xy=(17, 47.5), xytext=(52, 56), arrowprops=arrow_kw)
    ax.annotate("", xy=(49, 47.5), xytext=(63, 56), arrowprops=arrow_kw)
    ax.annotate("", xy=(82, 47.5), xytext=(75, 56), arrowprops=arrow_kw)
    ax.annotate("", xy=(77, 19.5), xytext=(82, 25), arrowprops=dict(arrowstyle="-|>", color="#6d28d9", lw=1.8, mutation_scale=14))

    buf = io.BytesIO()
    plt.tight_layout(pad=0.25)
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# =============================================================================
# 2. MARKDOWN -> HTML -> PDF (WEASYPRINT)
# =============================================================================
def latex_to_html_block(tex: str) -> str:
    s = tex.strip()
    replacements = [
        (r"\left(", "("), (r"\right)", ")"),
        (r"\left[", "["), (r"\right]", "]"),
        (r"\left\{", "{"), (r"\right\}", "}"),
        (r"\left|", "|"), (r"\right|", "|"),
        (r"\middle|", "|"),
        (r"\text{--}", "–"),
        (r"\text{Var}", "Var"),
        (r"\text{com }", "com "),
        (r"\text{elegíveis}", "elegíveis"),
        (r"\text{Se Futilidade }", "Se Futilidade "),
        (r"\text{SE}_{\text{atual}}", "SE<sub>atual</sub>"),
        (r"\text{SE}_{\text{futuro}}", "SE<sub>futuro</sub>"),
        (r"\text{SE}_{\text{fut}}", "SE<sub>fut</sub>"),
        (r"\text{SE}_{\text{band}}", "SE<sub>band</sub>"),
        (r"\text{dof}_{\text{within}}", "dof<sub>within</sub>"),
        (r"\text{dof}", "dof"),
        (r"\text{UCB}_i", "UCB<sub>i</sub>"),
        (r"\text{LCB}_L", "LCB<sub>L</sub>"),
        (r"\overline{\text{time}}(o)", "time&#772;(o)"),
        (r"\overline{\text{time}}", "time&#772;"),
        (r"\hat{\sigma}_{\text{paired}}", "&sigma;&#770;<sub>paired</sub>"),
        (r"\hat{\sigma}_{\text{within}}", "&sigma;&#770;<sub>within</sub>"),
        (r"\hat{\sigma}_{LR}", "&sigma;&#770;<sub>LR</sub>"),
        (r"\hat{\sigma}_p", "&sigma;&#770;<sub>paired</sub>"),
        (r"\hat{\sigma}", "&sigma;&#770;"),
        (r"\bar{y}_{\cdot,d}", "y&#772;<sub>&middot;,d</sub>"),
        (r"\bar{d}_{LR}", "d&#772;<sub>LR</sub>"),
        (r"\bar{c}_i", "c&#772;<sub>i</sub>"),
        (r"\hat{\mu}_L", "&mu;&#770;<sub>L</sub>"),
        (r"\hat{\mu}_R", "&mu;&#770;<sub>R</sub>"),
        (r"\hat{\mu}_o", "&mu;&#770;<sub>o</sub>"),
        (r"\hat{\mu}_i", "&mu;&#770;<sub>i</sub>"),
        (r"\hat{\mu}", "&mu;&#770;"),
        (r"\tilde{q}", "q&#771;"),
        (r"q_{\text{eq}}", "q<sub>eq</sub>"),
        (r"\mu_i", "&mu;<sub>i</sub>"),
        (r"\mu_L", "&mu;<sub>L</sub>"),
        (r"\mu_R", "&mu;<sub>R</sub>"),
        (r"\beta_d", "&beta;<sub>d</sub>"),
        (r"\epsilon_{i,d}", "&epsilon;<sub>i,d</sub>"),
        (r"\epsilon_{L,d}", "&epsilon;<sub>L,d</sub>"),
        (r"\epsilon_{R,d}", "&epsilon;<sub>R,d</sub>"),
        (r"\sigma_{\epsilon}^2", "&sigma;<sub>&epsilon;</sub><sup>2</sup>"),
        (r"\tau_{\text{band}}", "&tau;<sub>band</sub>"),
        (r"\mathcal{O}_{\text{elig}}", "O<sub>elig</sub>"),
        (r"\mathcal{O}_d", "O<sub>d</sub>"),
        (r"\mathcal{E}", "E"),
        (r"N_{\text{val}}", "N<sub>val</sub>"),
        (r"N_{\text{test}}", "N<sub>test</sub>"),
        (r"N_{\text{break}}", "N<sub>break</sub>"),
        (r"B_{\text{rem}}", "B<sub>rem</sub>"),
        (r"D_{\text{shared}}", "D<sub>shared</sub>"),
        (r"D_{L \cap R}", "D<sub>L&cap;R</sub>"),
        (r"D_{L\cap R}", "D<sub>L&cap;R</sub>"),
        (r"D_i", "D<sub>i</sub>"),
        (r"T_{\text{opt}}^{\text{base}}", "T<sub>opt</sub><sup>base</sup>"),
        (r"T_{\text{opt}}^{\text{ES}}", "T<sub>opt</sub><sup>ES</sup>"),
        (r"T_{\text{opt}}", "T<sub>opt</sub>"),
        (r"t_{\text{doc}}^{\text{ES}}", "t<sub>doc</sub><sup>ES</sup>"),
        (r"t_{\text{doc}}^{\text{base}}", "t<sub>doc</sub><sup>base</sup>"),
        (r"t_{\text{doc}}", "t<sub>doc</sub>"),
        (r"d_{LR}(d)", "d<sub>LR</sub>(d)"),
        (r"y_{i,d}", "y<sub>i,d</sub>"),
        (r"y_{j,d}", "y<sub>j,d</sub>"),
        (r"y_{L,d}", "y<sub>L,d</sub>"),
        (r"y_{R,d}", "y<sub>R,d</sub>"),
        (r"c_{i,d}", "c<sub>i,d</sub>"),
        (r"r_{i,d}", "r<sub>i,d</sub>"),
        (r"t_{\min}", "t<sub>min</sub>"),
        (r"n_{\min}", "n<sub>min</sub>"),
        (r"n_L^+", "n<sub>L</sub><sup>+</sup>"),
        (r"n_R^+", "n<sub>R</sub><sup>+</sup>"),
        (r"n_i^+", "n<sub>i</sub><sup>+</sup>"),
        (r"n_L", "n<sub>L</sub>"),
        (r"n_R", "n<sub>R</sub>"),
        (r"n_i", "n<sub>i</sub>"),
        (r"n_o", "n<sub>o</sub>"),
        (r"m_d", "m<sub>d</sub>"),
        (r"F_1", "F<sub>1</sub>"),
        (r"o^*", "o<sup>*</sup>"),
        (r"\arg\min", "arg min"),
        (r"\arg\max", "arg max"),
        (r"\qquad", " &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; "),
        (r"\quad", " &nbsp;&nbsp;&nbsp; "),
        (r"\;", " "), (r"\,", " "), (r"\!", ""),
        (r"\implies", " &rArr; "),
        (r"\to", " &rarr; "),
        (r"\ge", " &ge; "),
        (r"\le", " &le; "),
        (r"\in", " &isin; "),
        (r"\cap", " &cap; "),
        (r"\cdot", " &middot; "),
        (r"\approx", " &approx; "),
        (r"\neq", " &ne; "),
        (r"\infty", "&infin;"),
        (r"\checkmark", "&#10003;"),
        (r"\Delta", "&Delta;"),
        (r"\Phi", "&Phi;"),
        (r"\alpha", "&alpha;"),
        (r"\gamma", "&gamma;"),
        (r"\min", "min"),
        (r"\max", "max"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\sum_\{([^{}]+)\}", r"&Sigma;<sub>\1</sub> ", s)
    s = re.sub(r"\\sum_([a-zA-Z0-9]+)", r"&Sigma;<sub>\1</sub> ", s)
    for _ in range(5):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
    for _ in range(4):
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;[\1]", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^2", r"<sup>2</sup>", s)
    return s


def preprocess_markdown(md_text: str, flowchart_b64: str) -> str:
    md_text = re.sub(r"\[([^\]]+)\]\(file:///[^\)]+\)", r"<code>\1</code>", md_text)
    md_text = re.sub(
        r"```mermaid\s+.*?```",
        lambda m: f'\n<div class="diagram-box"><img src="data:image/png;base64,{flowchart_b64}" alt="Fluxograma Paired ES + Tiebreak"/></div>\n',
        md_text, flags=re.DOTALL,
    )
    md_text = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: f'\n<div class="math-block">{latex_to_html_block(m.group(1))}</div>\n',
        md_text, flags=re.DOTALL,
    )
    md_text = re.sub(
        r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)",
        lambda m: f'<span class="math-inline">{latex_to_html_block(m.group(1))}</span>',
        md_text,
    )
    return md_text


CSS = """
@page {
    size: A4 landscape;
    margin: 10mm 11mm 12mm 11mm;
    @bottom-right {
        content: "Página " counter(page) " de " counter(pages);
        font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
        font-size: 7.5pt;
        color: #6b7280;
    }
    @bottom-left {
        content: "Relatório Técnico Completo (Base para Artigo) — Paired ES + Latency-Aware Tie-Breaking vs. Baseline Abacus (0s) na Axia (2x NVIDIA H200)";
        font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
        font-size: 7.4pt;
        color: #6b7280;
    }
}
body { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 8.5pt; line-height: 1.40; color: #111827; }
h1 { font-size: 13.8pt; color: #0f2942; border-bottom: 2.2px solid #1d4ed8; padding-bottom: 5px; margin-top: 0; margin-bottom: 8px; }
h2 { font-size: 11.4pt; color: #1e3a8a; border-bottom: 1.2px solid #93c5fd; padding-bottom: 3px; margin-top: 12px; margin-bottom: 6px; page-break-after: avoid; }
h3 { font-size: 9.8pt; color: #1e40af; margin-top: 9px; margin-bottom: 4px; page-break-after: avoid; }
h4 { font-size: 9.0pt; color: #1d4ed8; margin-top: 7px; margin-bottom: 3px; page-break-after: avoid; }
p, li { margin-top: 2.5px; margin-bottom: 3.5px; }
ul, ol { margin-top: 2.5px; margin-bottom: 5px; padding-left: 17px; }
blockquote { background: #eff6ff; border-left: 4px solid #2563eb; padding: 6.5px 10px; margin: 6px 0 9px 0; border-radius: 4px; font-size: 8.2pt; color: #1e3a8a; }
code { font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; font-size: 7.4pt; background-color: #f1f5f9; padding: 1px 3px; border-radius: 3px; color: #0f172a; }
.math-block { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 3.5px solid #2563eb; padding: 6.5px 11px; margin: 6px 0; border-radius: 4px; font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif; font-size: 9.2pt; text-align: center; color: #0f172a; page-break-inside: avoid; }
.math-inline { font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif; font-size: 8.6pt; color: inherit; }
pre { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 3.5px solid #6d28d9; padding: 7px 10px; margin: 6px 0 9px 0; border-radius: 4px; font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; font-size: 7.4pt; line-height: 1.38; color: #0f172a; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: transparent; padding: 0; font-size: inherit; color: inherit; }
.diagram-box { text-align: center; margin: 7px 0; page-break-inside: avoid; }
.diagram-box img { max-width: 88%; height: auto; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; background: #ffffff; }
table { width: 100%; border-collapse: collapse; margin: 6px 0 10px 0; font-size: 6.8pt; table-layout: auto; page-break-inside: auto; }
tr { page-break-inside: avoid; page-break-after: auto; }
thead { display: table-header-group; }
th { background-color: #1e3a8a; color: #ffffff; font-weight: bold; padding: 4px 4px; border: 1px solid #1e3a8a; text-align: center; vertical-align: middle; line-height: 1.20; }
th code { background-color: rgba(255, 255, 255, 0.18); color: #ffffff; }
th .math-inline { color: #ffffff; }
td { padding: 3.5px 4px; border: 1px solid #cbd5e1; vertical-align: middle; line-height: 1.22; word-wrap: break-word; }
tbody tr:nth-child(even) { background-color: #f8fafc; }
hr { border: none; border-top: 1px solid #cbd5e1; margin: 9px 0; }
"""


def convert_md_to_pdf(md_path: str, pdf_paths: list, html_path: str):
    raw_md = open(md_path, encoding="utf-8").read()
    flow_b64 = render_flowchart_png_b64()
    processed_md = preprocess_markdown(raw_md, flow_b64)
    md = MarkdownIt("commonmark", {"html": True, "typographer": True}).enable("table")
    body_html = md.render(processed_md)
    full_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head><meta charset="utf-8"/><title>Relatório Completo — Paired ES + Latency-Aware Tie-Breaking</title><style>{CSS}</style></head>
<body>{body_html}</body></html>"""
    open(html_path, "w", encoding="utf-8").write(full_html)
    doc = weasyprint.HTML(string=full_html).render()
    print(f"[PDF] {os.path.basename(md_path)} -> {len(doc.pages)} pages")
    for p in pdf_paths:
        doc.write_pdf(p)
        print(f"  Saved: {p} ({os.path.getsize(p):,} bytes)")


# =============================================================================
# 3. MARKDOWN -> CLEAN OVERLEAF-READY LATEX (.tex) WITH EXACT PDF LAYOUT
# =============================================================================
LATEX_PREAMBLE = r"""\documentclass[10pt,a4paper,landscape]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[brazil]{babel}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[a4paper,landscape,top=10mm,bottom=13mm,left=11mm,right=11mm]{geometry}

\usepackage{amsmath,amssymb,amsfonts}
\usepackage[table]{xcolor}
\usepackage{array,tabularx,longtable,booktabs,multirow}
\usepackage{tcolorbox}
\tcbuselibrary{skins,breakable}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric,arrows.meta,positioning,calc}
\usepackage{fancyhdr}
\usepackage{lastpage}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{hyperref}

\definecolor{navytitle}{HTML}{0F2942}
\definecolor{navyheader}{HTML}{1E3A8A}
\definecolor{navysec}{HTML}{1E40AF}
\definecolor{blueborder}{HTML}{1D4ED8}
\definecolor{lightblueborder}{HTML}{93C5FD}
\definecolor{calloutbg}{HTML}{EFF6FF}
\definecolor{calloutborder}{HTML}{2563EB}
\definecolor{mathbg}{HTML}{F8FAFC}
\definecolor{gridborder}{HTML}{CBD5E1}
\definecolor{roweven}{HTML}{F8FAFC}
\definecolor{codebg}{HTML}{F1F5F9}
\definecolor{textdark}{HTML}{111827}
\definecolor{textmuted}{HTML}{6B7280}

\definecolor{mainboxbg}{HTML}{EEF4FB}
\definecolor{mainboxfg}{HTML}{2B5C8F}
\definecolor{gateboxbg}{HTML}{FFF8E7}
\definecolor{gateboxfg}{HTML}{C87F0A}
\definecolor{warmboxbg}{HTML}{F3F4F6}
\definecolor{warmboxfg}{HTML}{6B7280}
\definecolor{effboxbg}{HTML}{E6F6EC}
\definecolor{effboxfg}{HTML}{1B7F46}
\definecolor{efftext}{HTML}{114F2B}
\definecolor{grayboxbg}{HTML}{FFF4DB}
\definecolor{grayboxfg}{HTML}{D97706}
\definecolor{graytext}{HTML}{7C4200}
\definecolor{futboxbg}{HTML}{FDECEC}
\definecolor{futboxfg}{HTML}{B91C1C}
\definecolor{futtext}{HTML}{7F1D1D}
\definecolor{tbboxbg}{HTML}{EDE9FE}
\definecolor{tbboxfg}{HTML}{6D28D9}
\definecolor{tbtext}{HTML}{4C1D95}

\hypersetup{colorlinks=true,linkcolor=blueborder,urlcolor=blueborder}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0.4pt}
\renewcommand{\footrule}{\hbox to\headwidth{\color{gridborder}\leaders\hrule height \footrulewidth\hfill}}
\fancyfoot[L]{\scriptsize\color{textmuted}Relat\'{o}rio T\'{e}cnico Completo (Base para Artigo) --- \texttt{Paired ES + Latency-Aware Tie-Breaking} vs.\ \texttt{Baseline Abacus (0s)} na Axia (2$\times$ NVIDIA H200)}
\fancyfoot[R]{\scriptsize\color{textmuted}P\'{a}gina \thepage\ de \pageref*{LastPage}}

\titleformat{\section}{\large\bfseries\color{navyheader}}{}{0em}{}[\vspace{-0.6em}{\color{lightblueborder}\titlerule[1.1pt]}]
\titlespacing*{\section}{0pt}{10pt}{5pt}
\titleformat{\subsection}{\normalsize\bfseries\color{navysec}}{}{0em}{}
\titlespacing*{\subsection}{0pt}{7pt}{3pt}
\titleformat{\subsubsection}{\small\bfseries\color{blueborder}}{}{0em}{}
\titlespacing*{\subsubsection}{0pt}{6pt}{2pt}

\newtcolorbox{calloutbox}{
  enhanced, breakable, colback=calloutbg, colframe=calloutborder,
  boxrule=0pt, leftrule=3.5pt, arc=3pt, outer arc=3pt,
  left=8pt, right=8pt, top=5pt, bottom=5pt, fontupper=\footnotesize\color{navyheader}
}
\newtcolorbox{mathbox}{
  enhanced, colback=mathbg, colframe=gridborder,
  borderline west={3.2pt}{0pt}{calloutborder},
  boxrule=0.6pt, arc=3pt, outer arc=3pt, left=8pt, right=8pt, top=3pt, bottom=3pt
}
\newtcolorbox{algobox}{
  enhanced, breakable, colback=mathbg, colframe=gridborder,
  borderline west={3.2pt}{0pt}{tbboxfg},
  boxrule=0.6pt, arc=3pt, outer arc=3pt, left=8pt, right=8pt, top=4pt, bottom=4pt
}

\newcommand{\code}[1]{\colorbox{codebg}{\texttt{\scriptsize\color{textdark}#1}}}
\newcommand{\hcode}[1]{\texttt{\scriptsize\color{white}#1}}

\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.22}
\arrayrulecolor{gridborder}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{Z}{>{\centering\arraybackslash}X}

\setlist[itemize]{topsep=2pt,itemsep=2pt,parsep=0pt,leftmargin=15pt}
\setlist[enumerate]{topsep=2pt,itemsep=2pt,parsep=0pt,leftmargin=16pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}

\begin{document}
\color{textdark}
"""

TIKZ_FLOWCHART = r"""
\begin{center}
\begin{tikzpicture}[
    >={Latex[length=2.2mm,width=1.6mm]},
    mainbox/.style={rectangle, rounded corners=4pt, draw=mainboxfg, fill=mainboxbg, line width=1.1pt, align=center, font=\footnotesize\bfseries, inner sep=5pt},
    gatebox/.style={rectangle, rounded corners=4pt, draw=gateboxfg, fill=gateboxbg, line width=1.1pt, align=center, font=\footnotesize\bfseries, inner sep=5pt},
    warmbox/.style={rectangle, rounded corners=4pt, draw=warmboxfg, fill=warmboxbg, line width=1.0pt, align=center, font=\scriptsize, inner sep=5pt, text width=6.0cm},
    effbox/.style={rectangle, rounded corners=4pt, draw=effboxfg, fill=effboxbg, line width=1.2pt, align=center, font=\scriptsize\bfseries, text=efftext, inner sep=5pt, text width=7.2cm},
    graybox/.style={rectangle, rounded corners=4pt, draw=grayboxfg, fill=grayboxbg, line width=1.2pt, align=center, font=\scriptsize\bfseries, text=graytext, inner sep=5pt, text width=7.6cm},
    futbox/.style={rectangle, rounded corners=4pt, draw=futboxfg, fill=futboxbg, line width=1.2pt, align=center, font=\scriptsize\bfseries, text=futtext, inner sep=5pt, text width=7.4cm},
    tbbox/.style={rectangle, rounded corners=4pt, draw=tbboxfg, fill=tbboxbg, line width=1.2pt, align=center, font=\scriptsize\bfseries, text=tbtext, inner sep=6pt, text width=16.5cm},
    arrow/.style={->, draw=textdark, line width=1.0pt}
]
  \node[mainbox] (start) at (0, 0) {Fim da Rodada $t$ do MAB};
  \node[gatebox] (gate) at (0, -1.25) {Port\~{a}o de Entrada (Limite Inferior Estrito): $t \ge 1$, $n_L \ge 4$ e $n_R \ge 4$?};
  \node[warmbox] (warm) at (-7.2, -2.9) {\textbf{Zona: \texttt{warmup\_ineligible}} ($n_L < 4$ ou $n_R < 4$)\\Continua amostrando obrigatoriamente};
  \node[mainbox, text width=10.5cm, font=\scriptsize\bfseries] (calc) at (4.4, -2.9) {Calcula Vari\^{a}ncia Pareada Intra-Documento: $\hat{\sigma}_{\text{paired}} = (\hat{\sigma}_{\text{within}} + \hat{\sigma}_{LR})/2$,\\$\Delta = \hat{\mu}_L - \hat{\mu}_R$, $\text{SE}_{\text{atual}}\ (z=1{,}645)$ e $\text{SE}_{\text{futuro}}\ (\gamma=0{,}5)$};
  \node[effbox] (eff) at (-8.5, -5.0) {ZONA DE EFIC\'{A}CIA (Para!)\\$\Delta \ge \text{SE}_{\text{atual}}$\\Fixa L\'{\i}der $L$ com 95\% de confian\c{c}a};
  \node[graybox] (gray) at (0.0, -5.0) {ZONA CINZA (Continua Amostrando!)\\$\text{SE}_{\text{futuro}} \le \Delta < \text{SE}_{\text{atual}}$\\Disputa aberta: coleta novas amostras};
  \node[futbox] (fut) at (8.5, -5.0) {ZONA DE FUTILIDADE (Para!)\\$\Delta < \text{SE}_{\text{futuro}}$\\Empate estat\'{\i}stico comprovado};
  \node[tbbox] (tb) at (3.8, -7.0) {DESEMPATE CONSCIENTE DE LAT\^{E}NCIA (\texttt{Latency-Aware Tie-Breaking})\\Banda $\mathcal{E} = \{o \in \mathcal{O}_{\text{elig}} \mid \hat{\mu}_L - \hat{\mu}_o \le \text{SE}_{\text{futuro}}\} \implies o^* = \arg\min_{o \in \mathcal{E}} \overline{\text{time}}(o)$\\Propaga equaliza\c{c}\~{a}o de qualidade de $\mathcal{E}$ ao \texttt{SampleBasedCostModel} (Fase 2)};

  \draw[arrow] (start) -- (gate);
  \draw[arrow] (gate.south west) -- node[above left, font=\scriptsize\bfseries, text=textmuted] {N\~{a}o} (warm.north);
  \draw[arrow] (gate.south east) -- node[above right, font=\scriptsize\bfseries, text=navysec] {Sim (Habilita Teste)} (calc.north);
  \draw[arrow] (calc.south west) -- (eff.north);
  \draw[arrow] (calc.south) -- (gray.north);
  \draw[arrow] (calc.south east) -- (fut.north);
  \draw[->, draw=tbboxfg, line width=1.3pt] (fut.south) -- (tb.north east);
\end{tikzpicture}
\end{center}
"""


def escape_tex_text(s: str, escape_braces: bool = False) -> str:
    # Escape LaTeX specials outside math/code
    s = s.replace("\\", r"\textbackslash{}")
    if escape_braces:
        s = s.replace("{", r"\{").replace("}", r"\}")
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(ch, rep)
    s = s.replace("×", r"$\times$")
    s = s.replace("–", "--").replace("—", "---")
    s = s.replace("→", r"$\to$").replace("≤", r"$\le$").replace("≥", r"$\ge$").replace("≈", r"$\approx$").replace("✓", r"$\checkmark$")
    return s


def md_inline_to_tex(s: str, in_header: bool = False) -> str:
    # Strip markdown file links [label](file:///...) -> `label`
    s = re.sub(r"\[([^\]]+)\]\(file:///[^\)]+\)", r"`\1`", s)
    # Tokenize math ($...$), code (`...`), and <br> first so we don't escape inside them
    tokens = []
    def hold(val):
        idx = len(tokens)
        tokens.append(val)
        return f"@@TOK{idx}@@"

    s = re.sub(r"<br\s*/?>", lambda m: hold(r" \newline "), s)

    def repl_math(m):
        inner = m.group(1).replace(r"\|", "|")
        return hold(f"${inner}$")
    s = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)", repl_math, s)

    def repl_code(m):
        inner = escape_tex_text(m.group(1))
        cmd = r"\hcode" if in_header else r"\texttt"
        return hold(f"{cmd}{{{inner}}}")
    s = re.sub(r"`([^`]+)`", repl_code, s)

    # Escape plain text
    s = escape_tex_text(s)

    # Bold & Italic (**...**, *...*) — handle nested italic inside bold cleanly
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", s)

    # Restore tokens
    for idx, val in enumerate(tokens):
        s = s.replace(f"@@TOK{idx}@@", val)
    return s


def md_to_latex(md_text: str) -> str:
    lines = md_text.splitlines()
    out = [LATEX_PREAMBLE]
    i = 0
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append(r"\end{itemize}")
            in_ul = False
        if in_ol:
            out.append(r"\end{enumerate}")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            close_lists()
            i += 1
            continue

        # Mermaid block -> TikZ flowchart
        if stripped.startswith("```mermaid"):
            close_lists()
            while i < len(lines) and (not lines[i].strip().startswith("```") or lines[i].strip().startswith("```mermaid")):
                i += 1
            i += 1
            out.append(TIKZ_FLOWCHART)
            continue

        # General fenced code / pseudocode block -> algobox with ttfamily lines
        if stripped.startswith("```"):
            close_lists()
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append(r"\begin{algobox}{\ttfamily\scriptsize")
            for cl in code_lines:
                lead = len(cl) - len(cl.lstrip(" "))
                indent = r"\hspace*{" + f"{lead * 0.45:.2f}" + "em}" if lead > 0 else ""
                out.append(indent + escape_tex_text(cl.lstrip(" "), escape_braces=True) + r"\\")
            out.append(r"}\end{algobox}")
            continue

        # Display math $$...$$
        if stripped.startswith("$$"):
            close_lists()
            math_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                math_lines.append(stripped[2:-2].strip())
            else:
                math_lines.append(stripped[2:].strip())
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    math_lines.append(lines[i].strip()[:-2].strip())
            expr = " ".join(x for x in math_lines if x)
            out.append(r"\begin{mathbox}\vspace{-4pt}\[" + "\n  " + expr + "\n" + r"\]\vspace{-6pt}\end{mathbox}")
            i += 1
            continue

        # Blockquote -> calloutbox
        if stripped.startswith(">"):
            close_lists()
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_tex = " \\\\ ".join(md_inline_to_tex(ql) for ql in q_lines if ql)
            out.append(r"\begin{calloutbox}" + "\n" + q_tex + "\n" + r"\end{calloutbox}")
            continue

        # Headings
        if stripped.startswith("# "):
            close_lists()
            title = md_inline_to_tex(stripped[2:].strip())
            out.append(r"{\Large\bfseries\color{navytitle} " + title + r"\par}\vspace{1pt}{\color{blueborder}\rule{\textwidth}{1.8pt}}\vspace{3pt}")
            i += 1
            continue
        if stripped.startswith("## "):
            close_lists()
            out.append(r"\section*{" + md_inline_to_tex(stripped[3:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("### "):
            close_lists()
            out.append(r"\subsection*{" + md_inline_to_tex(stripped[4:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("#### "):
            close_lists()
            out.append(r"\subsubsection*{" + md_inline_to_tex(stripped[5:].strip()) + "}")
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            def split_row(r):
                # split on unescaped |
                parts = re.split(r"(?<!\\)\|", r.strip().strip("|"))
                return [p.strip() for p in parts]
            headers = split_row(stripped)
            aligns = split_row(lines[i + 1])
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            ncols = len(headers)
            col_spec = "|" + "|".join("Y" if (idx == 0 or idx == ncols - 1) else "Z" for idx in range(ncols)) + "|"
            font_sz = r"\tiny" if ncols >= 11 else r"\scriptsize"
            out.append("{" + font_sz)
            out.append(r"\rowcolors{2}{roweven}{white}")
            out.append(r"\begin{tabularx}{\textwidth}{" + col_spec + "}")
            out.append(r"\hline")
            out.append(r"\rowcolor{navyheader}")
            hdr_cells = [r"\textbf{\color{white}" + md_inline_to_tex(h, in_header=True) + "}" for h in headers]
            out.append(" & ".join(hdr_cells) + r" \\")
            out.append(r"\hline")
            for row in rows:
                # Pad/trim to ncols
                row = (row + [""] * ncols)[:ncols]
                cells = [md_inline_to_tex(c) for c in row]
                out.append(" & ".join(cells) + r" \\")
                out.append(r"\hline")
            out.append(r"\end{tabularx}")
            out.append("}\n")
            continue

        # Bullet list
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m_ul:
            if in_ol:
                out.append(r"\end{enumerate}")
                in_ol = False
            if not in_ul:
                out.append(r"\begin{itemize}")
                in_ul = True
            out.append(r"  \item " + md_inline_to_tex(m_ul.group(2).strip()))
            i += 1
            continue

        # Numbered list
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if m_ol:
            if in_ul:
                out.append(r"\end{itemize}")
                in_ul = False
            if not in_ol:
                out.append(r"\begin{enumerate}")
                in_ol = True
            out.append(r"  \item " + md_inline_to_tex(m_ol.group(2).strip()))
            i += 1
            continue

        # Regular paragraph
        close_lists()
        out.append(md_inline_to_tex(stripped) + "\n")
        i += 1

    close_lists()
    out.append(r"\end{document}")
    return "\n".join(out)


def check_tex_balance(tex_str: str, label: str):
    no_esc = re.sub(r"\\[{}]", "", tex_str)
    o, c = no_esc.count("{"), no_esc.count("}")
    begins = re.findall(r"\\begin\{([^}]+)\}", tex_str)
    ends = re.findall(r"\\end\{([^}]+)\}", tex_str)
    assert o == c, f"{label}: brace mismatch {o} != {c}"
    assert len(begins) == len(ends), f"{label}: env mismatch {len(begins)} != {len(ends)}"
    print(f"[TEX-OK] {label}: braces={o}/{c}, envs={len(begins)}/{len(ends)}")


if __name__ == "__main__":
    main_md = "/home/amarante/Jobs/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.md"
    slides_md = "/home/amarante/Jobs/GUIA_SLIDES_AXIA_H200.md"
    art_dir = "/home/amarante/.gemini/antigravity-cli/brain/28289680-fd84-4d57-b823-91b8497b4b2c"
    repo_dir = "/home/amarante/Jobs/Kunumi/palimpzest/abacus-research"

    # 1. Sync Markdown copies
    for dst in [
        "/home/amarante/Jobs/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.md",
        "/home/amarante/Jobs/RELATORIO_RESULTADOS_AXIA_H200.md",
        f"{repo_dir}/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.md",
        f"{repo_dir}/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.md",
        f"{repo_dir}/RELATORIO_RESULTADOS_AXIA_H200.md",
        f"{art_dir}/relatorio_resultados_axia_h200.md",
    ]:
        shutil.copyfile(main_md, dst)
    for dst in [
        f"{repo_dir}/GUIA_SLIDES_AXIA_H200.md",
        f"{art_dir}/guia_slides_axia_h200.md",
    ]:
        shutil.copyfile(slides_md, dst)

    # 2. Render PDFs + HTML
    convert_md_to_pdf(
        main_md,
        [
            "/home/amarante/Jobs/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.pdf",
            "/home/amarante/Jobs/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.pdf",
            "/home/amarante/Jobs/RELATORIO_RESULTADOS_AXIA_H200.pdf",
            f"{repo_dir}/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.pdf",
            f"{repo_dir}/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.pdf",
            f"{repo_dir}/RELATORIO_RESULTADOS_AXIA_H200.pdf",
        ],
        html_path="/home/amarante/Jobs/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.html",
    )
    convert_md_to_pdf(
        slides_md,
        [
            "/home/amarante/Jobs/GUIA_SLIDES_AXIA_H200.pdf",
            f"{repo_dir}/GUIA_SLIDES_AXIA_H200.pdf",
        ],
        html_path="/home/amarante/Jobs/GUIA_SLIDES_AXIA_H200.html",
    )

    # 3. Export LaTeX (.tex)
    main_tex = md_to_latex(open(main_md, encoding="utf-8").read())
    check_tex_balance(main_tex, "RELATORIO_COMPLETO_ARTIGO_AXIA_H200.tex")
    for dst in [
        "/home/amarante/Jobs/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.tex",
        "/home/amarante/Jobs/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.tex",
        "/home/amarante/Jobs/RELATORIO_RESULTADOS_AXIA_H200.tex",
        f"{repo_dir}/RELATORIO_COMPLETO_ARTIGO_AXIA_H200.tex",
        f"{repo_dir}/RELATORIO_ORIENTADOR_BASELINE_VS_PAIRED_ES.tex",
        f"{repo_dir}/RELATORIO_RESULTADOS_AXIA_H200.tex",
    ]:
        open(dst, "w", encoding="utf-8").write(main_tex)

    slides_tex = md_to_latex(open(slides_md, encoding="utf-8").read())
    check_tex_balance(slides_tex, "GUIA_SLIDES_AXIA_H200.tex")
    for dst in [
        "/home/amarante/Jobs/GUIA_SLIDES_AXIA_H200.tex",
        f"{repo_dir}/GUIA_SLIDES_AXIA_H200.tex",
    ]:
        open(dst, "w", encoding="utf-8").write(slides_tex)

    print("ALL EXPORTS COMPLETED SUCCESSFULLY!")
