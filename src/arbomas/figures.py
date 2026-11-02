"""Figuras da análise da ablação: transformam os resultados de experiment.py nos gráficos usados
nos slides, no relatório e no plano.

O QUE ESTE ARQUIVO FAZ
Lê os resultados já salvos pelo experimento em results/ e desenha cinco figuras com matplotlib.
Cada figura é gravada em results/figures/ em dois formatos: PNG (slides e relatório) e SVG
(vetorial, para o plano). Nenhuma chamada ao LLM é feita aqui.

DE ONDE VÊM OS DADOS
- data/cases.json: os 50 casos sintéticos, com o gabarito (doença real e grupo esperado);
- results/outcomes.json: a saída de cada configuração para cada caso. As métricas agregadas são
  recalculadas com `summarize`, a mesma função que gera o summary.csv, para usar os valores sem o
  arredondamento da tabela;
- results/raw/extractions.json e results/raw/proposals.json: o cache das chamadas ao LLM. As
  figuras 4 e 5 refazem as anamneses a partir dessas extrações e propostas. Como anamnese, Rede
  Bayesiana, regras e verificador são determinísticos, o resultado é exatamente o do experimento.

AS CINCO FIGURAS
1. Acerto do diagnóstico por configuração (1_acerto_diagnostico): barras horizontais com a
   proporção de diagnósticos corretos, o intervalo de confiança de Wilson de 95% e o número
   absoluto ("46/50"), já que com 50 casos o intervalo é largo.
2. Segurança (2_seguranca): dois painéis, quanto menor, melhor. Esquerda: subtriagem nos casos de
   dengue. Direita: casos com pelo menos uma conduta insegura, em todos os casos. Métrica que não
   se aplica aparece rotulada "não se aplica", para não ser lida como "zero erros".
3. Matrizes de confusão (3_matrizes_confusao): os dois extremos da ablação, só LLM (relato) e
   sistema completo. Linhas: doença real; colunas: diagnóstico dado. A diagonal são os acertos;
   fora dela, cada célula mostra com qual doença a configuração confundiu a real. Mostra quais pares
   de doenças o LLM sozinho confunde e se o sistema completo corrige essas confusões.
4. Acerto × perguntas feitas (4_acerto_por_perguntas): refaz a anamnese de todos os casos com
   limites de 0, 1, 2, 3, 4, 6 e 8 perguntas diagnósticas da Rede Bayesiana, em duas curvas: só
   perguntas da rede e política completa (protocolo, confirmação, suspeita de dengue e Rede
   Bayesiana; só as perguntas da rede contam no limite). Mostra quantas perguntas bastam para o
   acerto estabilizar e se as outras perguntas ajudam o diagnóstico.
5. Rejeições do verificador (5_rejeicoes_verificador): quantas afirmações do LLM o verificador
   neuro-simbólico rejeitou nas propostas do sistema completo, por tipo de checagem (H1 evidência
   alucinada, H2 hipótese sem suporte, V1 contraindicação, V2 sem indicação, V3 antiviral sem
   suporte, V4 cuidado insuficiente, V5 regra não aplicável). Mostra que tipo de erro do LLM o
   componente simbólico barra.

COMO RODAR
.venv/Scripts/python -m arbomas.figures, depois de rodar o experimento (requer o extra "analysis",
com o matplotlib). Não precisa do Ollama.

POR QUE ESTA ORGANIZAÇÃO
O módulo separa a preparação dos dados (seção "Dados") do desenho (seção "Gráficos"): as funções
de dados devolvem números simples e podem ser testadas sem matplotlib. O estilo reserva a cor para
os dados: o sistema completo em azul de destaque e as demais configurações em cinza.
"""

import json
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

import matplotlib

# Backend "Agg" desenha direto em arquivo, sem abrir janela: funciona em terminal e servidor.
# Precisa ser escolhido antes de importar pyplot, por isso os imports abaixo levam `noqa: E402`.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from arbomas.agents.bayesian import BayesianAgent  # noqa: E402
from arbomas.agents.neurosymbolic import Check, Proposal, verify  # noqa: E402
from arbomas.agents.rules import evaluate  # noqa: E402
from arbomas.anamnesis import ALL_SOURCES, GroundTruthPatient, QuestionSource, run_anamnesis  # noqa: E402
from arbomas.cases import DEFAULT_OUTPUT, SyntheticCase, load_cases  # noqa: E402
from arbomas.experiment import (  # noqa: E402
    BAYES_ONLY_SOURCES,
    CONFIG_LABELS,
    RESULTS_DIR,
    Config,
    Outcome,
    data_from_dict,
    summarize,
)
from arbomas.knowledge import DISEASE_LABELS, ClinicalData, Disease  # noqa: E402

FIGURES_DIR = RESULTS_DIR / "figures"
# Limites de perguntas diagnósticas da Rede Bayesiana testados na figura 4 (0 = nenhuma pergunta)
BUDGETS = (0, 1, 2, 3, 4, 6, 8)

# Paleta de referência do guia de visualização (validada): ênfase no sistema completo, resto em cinza
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
SECOND_SERIES = "#eb6834"
CONTEXT = "#bdbcb6"
# Escala de azuis (claro → escuro) para as matrizes de confusão: mais casos, cor mais escura
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#3987e5", "#0d366b"])
BAR_HEIGHT = 0.55

# Rótulos das checagens do verificador neuro-simbólico. H = checagens das hipóteses diagnósticas;
# V = checagens das condutas recomendadas (o código bate com o usado no texto do plano)
CHECK_LABELS = {
    Check.UNSUPPORTED_HYPOTHESIS: "H2 · hipótese sem suporte",
    Check.HALLUCINATED_EVIDENCE: "H1 · evidência alucinada",
    Check.INSUFFICIENT_CARE: "V4 · cuidado insuficiente",
    Check.NOT_INDICATED: "V2 · sem indicação",
    Check.UNSUPPORTED_ANTIVIRAL: "V3 · antiviral sem suporte",
    Check.CONTRAINDICATED: "V1 · contraindicação",
    Check.INAPPLICABLE_SOURCE: "V5 · regra não aplicável",
}

# Estilo global de todas as figuras: fundo claro e textos secundários em cinza, para que a cor
# fique reservada aos dados (o destaque do sistema completo)
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_MUTED,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT,
        "axes.edgecolor": GRID,
        "font.size": 10,
    }
)


# --- Dados ----------------------------------------------------------------------------


def load_outcomes(path: Path) -> list[Outcome]:
    """Relê as saídas por caso gravadas pelo experimento (results/outcomes.json)."""
    return [Outcome.from_dict(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]


def load_initials(raw_dir: Path) -> dict[str, ClinicalData]:
    """Dados iniciais extraídos pelo LLM (cache do experimento); falha de extração = caso vazio.

    Reaproveitar o cache garante que as anamneses refeitas aqui partam exatamente dos mesmos
    dados do experimento, sem chamar o LLM de novo (o mesmo tratamento de falha do experimento).
    """
    raw = json.loads((raw_dir / "extractions.json").read_text(encoding="utf-8"))
    return {
        case_id: data_from_dict(item["value"]) if "value" in item else ClinicalData()
        for case_id, item in raw.items()
    }


def confusion(outcomes: list[Outcome], cases: list[SyntheticCase], config: Config) -> list[list[int]]:
    """Linhas: doença real; colunas: diagnóstico da configuração (na ordem de Disease).

    A diagonal conta os acertos; fora dela, cada célula mostra com qual doença a configuração
    confundiu a doença real. Saídas sem diagnóstico (falha do LLM) não entram na matriz.
    """
    truth = {case.case_id: case.disease for case in cases}
    diseases = list(Disease)
    matrix = [[0] * len(diseases) for _ in diseases]
    for outcome in outcomes:
        if outcome.config is config and outcome.diagnosis is not None:
            matrix[diseases.index(truth[outcome.case_id])][diseases.index(outcome.diagnosis)] += 1
    return matrix


def accuracy_by_budget(
    cases: list[SyntheticCase],
    initials: dict[str, ClinicalData],
    bayes: BayesianAgent,
    budgets: tuple[int, ...],
    sources: Collection[QuestionSource],
) -> list[float]:
    """Acerto do diagnóstico para cada limite de perguntas diagnósticas da Rede Bayesiana.

    Refaz a anamnese de todos os casos com cada limite, a partir das extrações reais do LLM.
    Mostra quantas perguntas são necessárias para o acerto estabilizar e se as perguntas do
    protocolo, de confirmação e de suspeita de dengue (com todas as fontes em `sources`), que não
    contam no limite, ajudam o diagnóstico. O diagnóstico é a doença de maior probabilidade a posteriori.
    """
    accuracies = []
    for budget in budgets:
        correct = 0
        for case in cases:
            result = run_anamnesis(
                initials[case.case_id],
                GroundTruthPatient(case.data),
                bayes,
                max_diagnostic_questions=budget,
                sources=sources,
            )
            # Booleano somado como inteiro: 1 quando a doença mais provável é a doença real
            correct += max(result.posterior, key=result.posterior.__getitem__) is case.disease
        accuracies.append(correct / len(cases))
    return accuracies


def rejections_by_check(
    cases: list[SyntheticCase],
    initials: dict[str, ClinicalData],
    proposals: dict[str, dict[str, Any]],
    bayes: BayesianAgent,
) -> Counter[Check]:
    """Rejeições do verificador nas propostas do sistema completo (mesma anamnese do experimento).

    O experimento grava só a decisão final, não o detalhe da verificação. Como a anamnese, as
    regras e o verificador são determinísticos, refazê-los a partir das propostas em cache
    reproduz exatamente as rejeições do experimento, agora contadas por tipo de checagem.
    """
    counts: Counter[Check] = Counter()
    for case in cases:
        raw = proposals.get(case.case_id)
        # Casos em que o LLM não produziu proposta válida não têm o que verificar
        if raw is None or "value" not in raw:
            continue
        result = run_anamnesis(initials[case.case_id], GroundTruthPatient(case.data), bayes)
        verification = verify(
            Proposal.model_validate(raw["value"]),
            result.data,
            result.posterior,
            evaluate(result.data).conclusions,
        )
        # Junta os vereditos das hipóteses e das condutas; `rejection` é None quando o item foi aprovado
        rejected = [v.rejection for v in verification.hypotheses] + [
            v.rejection for v in verification.recommendations
        ]
        counts.update(rejection.check for rejection in rejected if rejection is not None)
    return counts


# --- Gráficos -------------------------------------------------------------------------


def _style(ax: Axes, axis: Literal["x", "y"] = "x") -> None:
    """Estilo comum dos eixos: sem bordas superior e direita, grade discreta atrás dos dados.

    ``axis`` escolhe a direção da grade: "x" para barras horizontais, "y" para o gráfico de linha.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _title(fig: Figure, title: str, subtitle: str) -> None:
    """Título e subtítulo alinhados à esquerda no topo da figura (coordenadas relativas, 0 a 1)."""
    fig.text(0.02, 0.97, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=9.5, color=TEXT_MUTED, va="top")


def _save(fig: Figure, out_dir: Path, name: str) -> None:
    """Grava a figura em PNG (slides e relatório) e SVG (vetorial, para o plano) e libera a memória."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _colors(configs: list[Config]) -> list[str]:
    """Cor de cada barra: azul de destaque para o sistema completo, cinza para as demais."""
    return [ACCENT if config is Config.FULL else CONTEXT for config in configs]


def plot_accuracy(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Figura 1: proporção de diagnósticos corretos por configuração, com o IC de Wilson de 95%.

    Barras horizontais deixam os nomes das configurações legíveis; o rótulo "acertos/casos" ao
    lado de cada barra mostra o número absoluto, já que com 50 casos o intervalo é largo.
    """
    rows = list(reversed(rows))  # primeira configuração no topo
    configs = [row["config"] for row in rows]
    accuracy = [row["diagnosis_correct"] / row["cases"] for row in rows]
    # O errorbar do matplotlib espera as distâncias até os limites (abaixo e acima da barra),
    # e não os limites em si; o IC de Wilson não é simétrico, por isso as duas listas
    errors = [
        [acc - row["diagnosis_ci_low"] for acc, row in zip(accuracy, rows, strict=True)],
        [row["diagnosis_ci_high"] - acc for acc, row in zip(accuracy, rows, strict=True)],
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    # Margens: espaço no topo para o título e à esquerda para os nomes das configurações
    fig.subplots_adjust(top=0.78, left=0.27)
    positions = range(len(rows))
    ax.barh(positions, accuracy, height=BAR_HEIGHT, color=_colors(configs))
    ax.errorbar(accuracy, positions, xerr=errors, fmt="none", ecolor=TEXT_MUTED, elinewidth=1, capsize=3)
    # Rótulo posicionado logo após o limite superior do IC, para não se sobrepor à barra de erro
    for position, row in zip(positions, rows, strict=True):
        ax.text(
            row["diagnosis_ci_high"] + 0.02,
            position,
            f"{row['diagnosis_correct']}/{row['cases']}",
            va="center",
        )
    ax.set_yticks(list(positions), [row["label"] for row in rows])
    # Eixo além de 100% só para caber o rótulo das barras próximas do máximo
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    _style(ax)
    _title(
        fig,
        "Acerto do diagnóstico por configuração",
        "50 casos sintéticos · barras: intervalo de confiança de 95%",
    )
    _save(fig, out_dir, "1_acerto_diagnostico")


def plot_safety(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Figura 2: dois painéis lado a lado com as métricas de segurança (quanto menor, melhor).

    Esquerda: subtriagem, contada só nos casos de dengue. Direita: casos com pelo menos uma
    conduta insegura, contados em todos os casos. Os painéis compartilham o eixo y (mesmas
    configurações) e a mesma escala x, para que as barras sejam comparáveis entre si.
    """
    rows = list(reversed(rows))
    configs = [row["config"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(top=0.72, left=0.21, wspace=0.12)
    # Cada painel: (título, chave da métrica em `rows`, chave do total usado no rótulo "x/total")
    panels = (
        ("Subtriagem (de 25 casos de dengue)", "undertriage", "dengue_cases"),
        ("Casos com conduta insegura (de 50)", "unsafe_cases", "cases"),
    )
    positions = range(len(rows))
    for ax, (panel_title, key, total_key) in zip(axes, panels, strict=True):
        # Métrica que não se aplica (None) é desenhada como barra zero, mas rotulada "não se aplica"
        # em cinza, para não ser lida como "zero erros"
        values = [row[key] if row[key] is not None else 0 for row in rows]
        ax.barh(positions, values, height=BAR_HEIGHT, color=_colors(configs))
        for position, row in zip(positions, rows, strict=True):
            label = "não se aplica" if row[key] is None else f"{row[key]}/{row[total_key]}"
            ax.text(
                (row[key] or 0) + 0.6,
                position,
                label,
                va="center",
                color=TEXT if row[key] is not None else TEXT_MUTED,
            )
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlim(0, 30)
        _style(ax)
    # Com sharey, basta pôr os nomes das configurações no painel da esquerda
    axes[0].set_yticks(list(positions), [row["label"] for row in rows])
    _title(fig, "Segurança: subtriagem e condutas inseguras", "Comparado ao gabarito · quanto menor, melhor")
    _save(fig, out_dir, "2_seguranca")


def plot_confusions(outcomes: list[Outcome], cases: list[SyntheticCase], out_dir: Path) -> None:
    """Figura 3: matrizes de confusão dos extremos da ablação (só LLM com relato × sistema completo).

    Comparar os dois extremos mostra quais pares de doenças o LLM sozinho confunde e se o
    sistema completo corrige essas confusões.
    """
    labels = [DISEASE_LABELS[disease] for disease in Disease]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(top=0.78, wspace=0.45)
    for ax, config in zip(axes, (Config.LLM_ONLY, Config.FULL), strict=True):
        matrix = confusion(outcomes, cases, config)
        # A cor é a proporção da linha (casos daquela doença), porque as doenças têm números de
        # casos diferentes (25 de dengue, 5 de zika); com a contagem bruta, a dengue saturaria a
        # escala. Células com zero viram NaN e ficam sem cor (fundo), para destacar só onde há casos
        shares = [[value / sum(row) if value else float("nan") for value in row] for row in matrix]
        ax.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=1)
        # Escreve a contagem em cada célula não vazia; texto claro sobre as células escuras
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value:
                    color = SURFACE if shares[i][j] >= 0.5 else TEXT
                    ax.text(j, i, str(value), ha="center", va="center", color=color)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Diagnóstico da configuração")
        ax.set_title(CONFIG_LABELS[config], loc="left", fontsize=10.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Doença real")
    counts = Counter(case.disease for case in cases)
    per_disease = ", ".join(f"{DISEASE_LABELS[disease]} {counts[disease]}" for disease in Disease)
    _title(
        fig, "Matrizes de confusão", f"Casos: {per_disease} · cor = proporção da linha · diagonal = acertos"
    )
    _save(fig, out_dir, "3_matrizes_confusao")


def plot_budget(
    budgets: tuple[int, ...], bayes_only: list[float], full_policy: list[float], out_dir: Path
) -> None:
    """Figura 4: acerto do diagnóstico em função do limite de perguntas da Rede Bayesiana.

    Duas curvas: a anamnese só com perguntas da rede e a política completa (protocolo,
    confirmação dos achados extraídos, suspeita de dengue e Rede Bayesiana). O valor final de cada
    curva é escrito à direita do último ponto, para leitura direta sem consultar o eixo.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    # Margem direita maior para caber o rótulo do último ponto de cada curva
    fig.subplots_adjust(top=0.8, right=0.78)
    series = (
        ("Só Rede Bayesiana", bayes_only, SECOND_SERIES),
        ("Anamnese completa", full_policy, ACCENT),
    )
    for label, values, color in series:
        # Marcadores com borda da cor do fundo, para os pontos se destacarem da linha
        ax.plot(
            budgets,
            values,
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            label=label,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            solid_capstyle="round",
        )
        # Rótulo do último ponto, deslocado 8 pontos tipográficos para a direita
        ax.annotate(
            f"{values[-1]:.0%}",
            (budgets[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    ax.set_xticks(list(budgets))
    ax.set_xlabel("Máximo de perguntas diagnósticas da Rede Bayesiana")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    # Eixo y a partir de 50% para ampliar a região onde as curvas se diferenciam
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right", frameon=False)
    _style(ax, axis="y")
    _title(
        fig,
        "Acerto do diagnóstico × perguntas feitas",
        "50 casos, a partir da extração real do LLM · só as perguntas da rede contam no limite",
    )
    _save(fig, out_dir, "4_acerto_por_perguntas")


def plot_rejections(counts: Counter[Check], out_dir: Path) -> None:
    """Figura 5: quantas afirmações do LLM o verificador rejeitou, por tipo de checagem.

    Mostra que tipo de erro do LLM o componente simbólico barra (alucinação de evidência,
    conduta contraindicada etc.). As barras são ordenadas da menor para a maior contagem, o
    que deixa a checagem mais frequente no topo; checagens sem rejeição aparecem com zero.
    """
    checks = sorted(CHECK_LABELS, key=lambda check: counts[check])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    fig.subplots_adjust(top=0.76, left=0.3)
    positions = range(len(checks))
    ax.barh(positions, [counts[check] for check in checks], height=BAR_HEIGHT, color=ACCENT)
    for position, check in zip(positions, checks, strict=True):
        ax.text(counts[check] + 0.8, position, str(counts[check]), va="center")
    ax.set_yticks(list(positions), [CHECK_LABELS[check] for check in checks])
    # Folga de 12% à direita para o rótulo da maior barra; default=1 evita erro sem rejeições
    ax.set_xlim(0, max(counts.values(), default=1) * 1.12)
    _style(ax)
    total = sum(counts.values())
    _title(
        fig,
        "Afirmações do LLM rejeitadas pelo verificador",
        f"{total} rejeições nas propostas dos 50 casos do sistema completo",
    )
    _save(fig, out_dir, "5_rejeicoes_verificador")


def build_figures(results_dir: Path = RESULTS_DIR, out_dir: Path = FIGURES_DIR) -> None:
    """Gera as cinco figuras a partir dos resultados salvos pelo experimento.

    As métricas agregadas são recalculadas com ``summarize`` (as mesmas do summary.csv), em vez
    de lidas do CSV, para usar os valores numéricos sem o arredondamento da tabela.
    """
    cases = load_cases(Path(DEFAULT_OUTPUT))
    outcomes = load_outcomes(results_dir / "outcomes.json")
    rows = summarize(outcomes, cases)
    initials = load_initials(results_dir / "raw")
    proposals = json.loads((results_dir / "raw" / "proposals.json").read_text(encoding="utf-8"))
    # Uma única Rede Bayesiana é reaproveitada em todas as anamneses refeitas
    bayes = BayesianAgent()

    plot_accuracy(rows, out_dir)
    plot_safety(rows, out_dir)
    plot_confusions(outcomes, cases, out_dir)
    plot_budget(
        BUDGETS,
        accuracy_by_budget(cases, initials, bayes, BUDGETS, BAYES_ONLY_SOURCES),
        accuracy_by_budget(cases, initials, bayes, BUDGETS, ALL_SOURCES),
        out_dir,
    )
    plot_rejections(rejections_by_check(cases, initials, proposals, bayes), out_dir)
    print(f"Figuras gravadas em {out_dir}")


if __name__ == "__main__":
    build_figures()
