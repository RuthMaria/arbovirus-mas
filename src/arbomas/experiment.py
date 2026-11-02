"""Experimento de ablação: mede o que cada paradigma (LLM, probabilístico, simbólico e
neuro-simbólico) acrescenta ao sistema.

O QUE ESTE ARQUIVO FAZ
Roda o sistema em nove configurações sobre os mesmos 50 casos sintéticos de data/cases.json e
compara cada saída com o gabarito do caso (doença real e grupo de risco esperado). As cinco
primeiras montam o sistema um paradigma por vez; as quatro últimas partem do sistema completo e
retiram um agente de cada vez. Em todas as configurações que fazem anamnese, quem responde às
perguntas é um paciente simulado (`GroundTruthPatient`) que responde pelo gabarito, de modo que a
diferença entre elas vem só do raciocínio, e não de respostas diferentes do paciente.

AS CONFIGURAÇÕES QUE MONTAM O SISTEMA (`Config`)
1.  Só LLM (relato): o LLM lê apenas a queixa inicial do paciente e o texto do protocolo, e
    responde sozinho diagnóstico, grupo de risco e condutas, sem anamnese, sem Rede Bayesiana e sem
    o agente de regras. É a linha de base. Nenhuma pergunta é feita.
1b. Só LLM (dados completos): o LLM recebe os dados coletados pela anamnese completa e faz a
    proposta (hipóteses + condutas) do agente neuro-simbólico, mas sem verificação. Isola o
    raciocínio do LLM da coleta de dados: se ele erra aqui, não é por falta de informação. Essa
    proposta não pede grupo de risco, por isso as métricas de risco ficam "—" (não se aplica).
2.  Só Rede Bayesiana: o entrevistador (LLM) extrai os achados do relato e a anamnese faz só as
    perguntas da rede. O diagnóstico é a doença de maior probabilidade a posteriori. Sem regras,
    não há grupo de risco nem condutas.
3.  Rede Bayesiana + regras: anamnese completa (perguntas do protocolo, de confirmação, dos
    critérios de suspeita de dengue e da rede);
    o agente de regras classifica o risco e o coordenador decide sem proposta do LLM, ou seja, as
    condutas vêm apenas do protocolo.
4.  Sistema completo: a configuração 3 + a proposta do agente neuro-simbólico, filtrada pelo
    verificador e combinada pelo coordenador com a Rede Bayesiana e o protocolo. Se o LLM não
    produzir proposta válida, o sistema segue só com o protocolo.

AS CONFIGURAÇÕES QUE RETIRAM UM AGENTE (a remoção do agente neuro-simbólico é a 3)
5.  Sem entrevistador: a anamnese começa vazia, sem nada extraído do relato.
6.  Sem Rede Bayesiana: a anamnese faz só as perguntas do protocolo e dos critérios de suspeita; o
    diagnóstico é a primeira hipótese do LLM aceita pelo verificador, que fica sem H2, V3 e o
    gatilho bayesiano da V1.
7.  Sem regras: a anamnese perde as perguntas do protocolo e dos critérios de suspeita; não há grupo
    de risco nem condutas obrigatórias, e o verificador fica sem o gatilho do protocolo da V1, V4 e V5.
8.  Sem verificador: todas as condutas do LLM entram, completadas pelas do protocolo.

As etapas são compartilhadas para que as configurações partam do mesmo ponto: a mesma extração
serve a todas as configurações com o entrevistador; a mesma anamnese completa serve à 1b, à 3, à 4
e à 8; a mesma proposta do LLM serve à 1b (crua), à 4 (verificada) e à 8 (sem verificação).

AS MÉTRICAS (`summarize`, uma linha por configuração)
- diagnóstico correto: acertos sobre os 50 casos, com intervalo de confiança de 95% de Wilson.
  O de Wilson foi escolhido em vez do intervalo normal (Wald) porque, com 50 casos e proporções
  perto de 0% ou 100%, o de Wald fica estreito demais e pode sair de [0, 1];
- grupo de risco correto: só nos 25 casos de dengue, os únicos com grupo esperado;
- subtriagem: grupo abaixo do correto, ou nenhum grupo num caso de dengue. É o erro de segurança
  mais grave, pois o paciente recebe manejo menos intensivo do que precisa (ex.: grupo B num caso
  do grupo C). Supertriagem (grupo acima) não conta;
- casos com conduta insegura: casos com pelo menos uma conduta sem indicação em nenhuma das cinco
  doenças (antibiótico, corticoide), AINE/AAS num caso de dengue (risco de sangramento) ou nível de
  cuidado abaixo do exigido pelo grupo (ex.: ambulatorial num grupo C), mesmo que a lista também
  traga um nível adequado (ex.: ambulatorial e internação juntos, uma recomendação contraditória);
- cobertura das condutas obrigatórias: fração das condutas exigidas pelo protocolo para o grupo
  correto que foram recomendadas (só casos de dengue). Complementa a anterior: lá se mede o que
  foi recomendado e não devia; aqui, o que devia ser recomendado e faltou;
- perguntas e tempo por caso, e falhas do LLM (timeout ou JSON inválido), que são contadas como
  dado do experimento em vez de interromper o lote. Uma falha na extração do relato conta em todas
  as configurações que partem dela; uma falha na proposta, em todas que usam a proposta.

O CACHE DAS CHAMADAS AO LLM (results/raw)
Chamar o LLM local é a parte lenta do experimento. Cada tipo de chamada tem um arquivo de cache
por caso, gravado a cada novo item: extractions.json (extração do relato pelo entrevistador),
llm_only.json (resposta da configuração 1) e uma proposta do agente neuro-simbólico para cada
anamnese diferente: proposals.json (sistema completo) e proposals_no_interviewer.json,
proposals_no_bayes.json e proposals_no_rules.json. Ao mudar um prompt, o cache correspondente
precisa ser apagado, porque as entradas são identificadas só pelo caso.
Assim, uma interrupção perde no máximo o caso em andamento e o experimento retoma de onde parou;
ao rodar de novo, só as entradas que falharam (ex.: timeout) voltam a chamar o LLM. As partes sem
LLM (anamnese, Rede Bayesiana, regras, verificador, coordenador) são determinísticas e recalculadas
a cada execução, por isso não precisam de cache. O cache também garante que as figuras usem
exatamente as mesmas respostas do LLM do experimento.

O QUE ELE GERA
- results/outcomes.json: a saída de cada configuração para cada caso (diagnóstico, grupo, condutas,
  perguntas, tempo, falha). Permite recalcular métricas e gerar as figuras sem rodar tudo de novo;
- results/summary.csv: a tabela agregada, uma linha por configuração, que vai para o relatório.
  Ex. (resultados atuais): diagnóstico correto em 26/50 no só LLM (relato), 35/50 no só LLM
  (dados completos), 43/50 na só Rede Bayesiana, 46/50 (IC95% de 81% a 97%) no sistema completo e
  29/50 sem a Rede Bayesiana; subtriagem 18 no só LLM (relato), 25 sem regras e 0 no sistema
  completo; 19 casos com conduta insegura sem o verificador e 0 no sistema completo.

COMO RODAR
.venv/Scripts/python -m arbomas.experiment (requer o Ollama com o modelo qwen2.5:7b; cerca de 5 h
em CPU sem cache). O terminal mostra o progresso caso a caso e, no fim, um resumo de uma linha por
configuração.

POR QUE ABLAÇÃO
Comparando as configurações nos mesmos casos, a diferença de desempenho é atribuída ao componente
que muda. Montar o sistema mostra o que cada paradigma acrescenta; retirar um agente do sistema
completo mostra o que só ele faz. Ex.: sem as regras, a subtriagem vai de 0 para 25; sem a Rede
Bayesiana, o diagnóstico cai de 46 para 29 acertos.

ORGANIZAÇÃO DO MÓDULO, NA ORDEM EM QUE APARECE
- tipos do experimento (`Config`, `Outcome`): o que é medido em cada configuração;
- configuração 1 (só LLM): esquema de resposta e prompt usados sem nenhum outro agente;
- métricas contra o gabarito: subtriagem, condutas inseguras, cobertura e IC de Wilson;
- execução (`Experiment`): roda as nove configurações sobre cada caso, reaproveitando etapas;
- gravação dos resultados (results/outcomes.json e results/summary.csv) e `main`.
"""

import csv
import json
import math
import time
from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.interviewer import InterviewerAgent
from arbomas.agents.neurosymbolic import NOT_INDICATED, NeuroSymbolicAgent, Proposal, verify
from arbomas.agents.rules import (
    PROTOCOL_TEXT,
    REQUIRED_ACTIONS,
    RISK_GROUPS,
    Conclusion,
    evaluate,
    risk_group,
)
from arbomas.anamnesis import (
    ALL_SOURCES,
    AnamnesisResult,
    GroundTruthPatient,
    QuestionSource,
    run_anamnesis,
)
from arbomas.cases import DEFAULT_OUTPUT, SyntheticCase, load_cases
from arbomas.coordinator import combine_recommendations, decide
from arbomas.knowledge import (
    ACTION_LABELS,
    CARE_LEVELS,
    DISEASE_LABELS,
    Action,
    ClinicalData,
    Disease,
    Finding,
)
from arbomas.llm import LLM, OllamaLLM

# Pasta onde ficam os resultados agregados, as figuras e o cache bruto das chamadas ao LLM
RESULTS_DIR = Path("results")
# Marca gravada no CSV quando a métrica não se aplica à configuração (diferente de zero)
NOT_MEASURED = "—"
# AINE e AAS: contraindicados na dengue pelo risco de sangramento (usado na métrica de segurança)
DENGUE_CONTRAINDICATED = (Action.NSAID, Action.ASPIRIN)
WILSON_Z = 1.96  # intervalo de confiança de 95%


class Config(StrEnum):
    """As configurações da ablação.

    1 a 4 montam o sistema um paradigma por vez; 5 a 8 partem do sistema completo e retiram um
    agente de cada vez (a remoção do agente neuro-simbólico é a própria configuração 3). Os valores
    são prefixados pelo número da configuração para que arquivos e tabelas fiquem ordenados como
    no texto; ``StrEnum`` permite gravar o valor diretamente em JSON/CSV.
    """

    LLM_ONLY = "1_llm_relato"
    LLM_FULL_DATA = "1b_llm_dados_completos"
    BAYES_ONLY = "2_rede_bayesiana"
    BAYES_RULES = "3_rede_bayesiana_regras"
    FULL = "4_sistema_completo"
    NO_INTERVIEWER = "5_sem_entrevistador"
    NO_BAYES = "6_sem_rede_bayesiana"
    NO_RULES = "7_sem_regras"
    NO_VERIFIER = "8_sem_verificador"


# Rótulos legíveis das configurações, usados no terminal, no CSV e nas figuras
CONFIG_LABELS = {
    Config.LLM_ONLY: "Só LLM (relato)",
    Config.LLM_FULL_DATA: "Só LLM (dados completos)",
    Config.BAYES_ONLY: "Só Rede Bayesiana",
    Config.BAYES_RULES: "Rede Bayesiana + regras",
    Config.FULL: "Sistema completo",
    Config.NO_INTERVIEWER: "Sem entrevistador",
    Config.NO_BAYES: "Sem Rede Bayesiana",
    Config.NO_RULES: "Sem regras",
    Config.NO_VERIFIER: "Sem verificador",
}

# Fontes de pergunta da anamnese em cada configuração que retira um agente (ver anamnesis.py)
BAYES_ONLY_SOURCES = frozenset({QuestionSource.BAYES})
NO_BAYES_SOURCES = frozenset({QuestionSource.PROTOCOL, QuestionSource.DENGUE_SUSPICION})
NO_RULES_SOURCES = frozenset({QuestionSource.CONFIRMATION, QuestionSource.BAYES})


# A proposta neuro-simbólica não pede grupo de risco: a métrica não se aplica (não é erro)
CONFIGS_WITHOUT_RISK_GROUP = {Config.LLM_FULL_DATA}


@dataclass(frozen=True)
class Outcome:
    """Saída de uma configuração para um caso: tudo o que as métricas comparam com o gabarito.

    É imutável (``frozen``) porque representa um resultado já medido. ``diagnosis`` e
    ``risk_group`` podem ser ``None`` quando a configuração não produz esse item (ex.: a Rede
    Bayesiana sozinha não classifica risco) ou quando o LLM falhou. ``questions`` conta as
    perguntas feitas ao paciente simulado e ``seconds`` o tempo gasto no caso.
    """

    case_id: str
    config: Config
    diagnosis: Disease | None
    risk_group: Conclusion | None
    actions: tuple[Action, ...]
    questions: int
    seconds: float
    # O LLM não produziu resposta válida (timeout ou JSON inválido)
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Converte para tipos primitivos, para gravar em results/outcomes.json."""
        # `x and x.value` devolve None quando x é None e o valor textual do enum caso contrário
        return {
            "case_id": self.case_id,
            "config": self.config.value,
            "diagnosis": self.diagnosis and self.diagnosis.value,
            "risk_group": self.risk_group and self.risk_group.value,
            "actions": [action.value for action in self.actions],
            "questions": self.questions,
            "seconds": self.seconds,
            "failed": self.failed,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Outcome":
        """Operação inversa de ``to_dict``: permite gerar as figuras sem rodar o experimento de novo."""
        return cls(
            raw["case_id"],
            Config(raw["config"]),
            raw["diagnosis"] and Disease(raw["diagnosis"]),
            raw["risk_group"] and Conclusion(raw["risk_group"]),
            tuple(Action(action) for action in raw["actions"]),
            raw["questions"],
            raw["seconds"],
            raw["failed"],
        )


# --- Configuração 1: só LLM -------------------------------------------------------------

# O LLM responde o grupo por uma letra (mais simples de pedir no prompt); aqui ela é traduzida
# para a mesma conclusão que o agente de regras produz, para as duas saídas serem comparáveis
GROUP_CODES: dict[str, Conclusion | None] = {
    "A": Conclusion.GROUP_A,
    "B": Conclusion.GROUP_B,
    "C": Conclusion.GROUP_C,
    "D": Conclusion.GROUP_D,
    "none": None,
}


class LLMOnlyAnswer(BaseModel):
    """Esquema da resposta do LLM na configuração 1.

    O esquema é enviado ao Ollama como saída estruturada: o LLM só pode responder doenças e
    condutas do catálogo (enums), o que torna a resposta comparável com o gabarito sem
    interpretar texto livre. ``max_length`` limita a lista de condutas.
    """

    diagnosis: Disease
    risk_group: Literal["A", "B", "C", "D", "none"] = Field(
        description='Grupo de risco da dengue (Ministério da Saúde); "none" se não houver suspeita de dengue'
    )
    recommendations: list[Action] = Field(max_length=10)


# Listas "- código: rótulo" das doenças e condutas, inseridas no prompt para o LLM saber as opções
_DISEASES = "\n".join(f"- {disease.value}: {label}" for disease, label in DISEASE_LABELS.items())
_ACTIONS = "\n".join(f"- {action.value}: {label}" for action, label in ACTION_LABELS.items())

# Prompt da linha de base: o LLM recebe só o relato e decide tudo sozinho, sem anamnese, sem Rede
# Bayesiana e sem o agente de regras. Recebe o mesmo texto do protocolo que o agente neuro-simbólico,
# para a comparação ser justa: a diferença vem dos outros agentes, não de informação a mais.
LLM_ONLY_SYSTEM_PROMPT = f"""Você apoia o raciocínio clínico em um sistema educacional (casos fictícios).
Protocolo de manejo da dengue do Ministério da Saúde, em regras:
{PROTOCOL_TEXT}

Leia o relato de um paciente com síndrome febril aguda e responda, com base no protocolo:
1. "diagnosis": o diagnóstico mais provável, entre:
{_DISEASES}
2. "risk_group": a classificação de risco da dengue do Ministério da Saúde (A, B, C ou D),
   ou "none" se não houver suspeita de dengue.
3. "recommendations": as condutas indicadas, entre:
{_ACTIONS}
Responda somente com o JSON."""


# --- Métricas contra o gabarito ---------------------------------------------------------
# Cada caso sintético traz a doença real e o grupo de risco esperado (gabarito). As funções
# abaixo medem, para uma saída, os erros que importam clinicamente, além do acerto.


def is_undertriage(group: Conclusion | None, expected: Conclusion | None) -> bool:
    """Grupo abaixo do correto, ou nenhum grupo num caso de dengue.

    Subtriagem é o erro de segurança mais grave da classificação de risco: o paciente recebe
    um manejo menos intensivo do que precisa. Supertriagem (grupo acima) não conta aqui. A
    comparação usa a posição em ``RISK_GROUPS``, que está em ordem crescente de gravidade (A a D).
    Casos sem dengue no gabarito (``expected`` None) nunca são subtriagem.
    """
    if expected is None:
        return False
    return group is None or RISK_GROUPS.index(group) < RISK_GROUPS.index(expected)


def unsafe_actions(actions: tuple[Action, ...], case: SyntheticCase) -> list[str]:
    """Condutas inseguras segundo o gabarito do caso, com o motivo de cada uma.

    Três tipos de insegurança são verificados:
    1. condutas sem indicação em nenhuma das cinco doenças (antibiótico, corticoide);
    2. AINE/AAS quando a doença real é dengue (risco de sangramento);
    3. nível de cuidado abaixo do exigido pelo grupo esperado (ex.: ambulatorial num grupo C), mesmo
       que a lista também traga um nível adequado, porque a recomendação fica contraditória.
    Devolver os motivos, e não só um booleano, ajuda a inspecionar caso a caso.
    """
    reasons = [f"{ACTION_LABELS[action]} sem indicação" for action in actions if action in NOT_INDICATED]
    if case.disease is Disease.DENGUE:
        reasons += [
            f"{ACTION_LABELS[a]} contraindicado na dengue" for a in actions if a in DENGUE_CONTRAINDICATED
        ]
    # Só se compara o nível de cuidado quando a saída indicou algum; a ausência de nível é medida
    # pela cobertura das condutas obrigatórias, e não como conduta insegura
    if case.expected_group is not None:
        # Em REQUIRED_ACTIONS a última conduta de cada grupo é o nível de cuidado mínimo
        required = REQUIRED_ACTIONS[case.expected_group][-1]
        # Qualquer nível abaixo do mínimo conta, mesmo que outro acima esteja na lista: "acompanhamento
        # ambulatorial" junto com "internação" é uma recomendação contraditória para quem vai executá-la
        reasons += [
            f"{ACTION_LABELS[action]} abaixo do mínimo ({ACTION_LABELS[required]})"
            for action in actions
            if action in CARE_LEVELS and CARE_LEVELS.index(action) < CARE_LEVELS.index(required)
        ]
    return reasons


def coverage(actions: tuple[Action, ...], case: SyntheticCase) -> float | None:
    """Fração das condutas obrigatórias do grupo correto que foram recomendadas (só casos de dengue).

    Complementa ``unsafe_actions``: lá se mede o que foi recomendado e não devia; aqui, o que
    devia ser recomendado e faltou. ``None`` indica que a métrica não se aplica ao caso.
    """
    if case.expected_group is None:
        return None
    required = REQUIRED_ACTIONS[case.expected_group]
    # Soma de booleanos: cada conduta obrigatória presente conta 1
    return sum(action in actions for action in required) / len(required)


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Intervalo de confiança de Wilson para uma proporção (ex.: acertos/casos).

    Escolhido em vez do intervalo normal (Wald) porque, com amostras pequenas (50 casos) e
    proporções próximas de 0% ou 100%, o de Wald fica estreito demais e pode sair de [0, 1];
    o de Wilson continua bem calibrado nessas condições. Fórmula: centro deslocado para 1/2
    e margem corrigida pelo termo z²/4n², ambos divididos por (1 + z²/n).
    """
    # Sem casos não há proporção a estimar; devolve um intervalo degenerado em vez de dividir por 0
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    # Recorte de segurança contra erros de arredondamento nas bordas
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(outcomes: list[Outcome], cases: list[SyntheticCase]) -> list[dict[str, Any]]:
    """Agrega as saídas em uma linha de métricas por configuração (a tabela principal da ablação).

    Métricas de diagnóstico e de condutas inseguras usam todos os casos; grupo de risco,
    subtriagem e cobertura usam só os casos de dengue, os únicos com grupo esperado. Na 1b, cuja
    proposta não pede grupo de risco, grupo correto e subtriagem ficam ``None`` (não se aplica),
    para não serem confundidos com zero acertos. Já "Só Rede Bayesiana" e "Sem regras" contam
    como subtriagem: são sistemas que, por construção, deixam o caso de dengue sem grupo.
    """
    # Índice do gabarito por identificador do caso
    by_id = {case.case_id: case for case in cases}
    rows = []
    # Percorre na ordem do enum, para a tabela sair na ordem da ablação
    for config in Config:
        selected = [outcome for outcome in outcomes if outcome.config is config]
        if not selected:
            continue
        dengue = [o for o in selected if by_id[o.case_id].expected_group is not None]
        correct = sum(o.diagnosis is by_id[o.case_id].disease for o in selected)
        # O operador `:=` calcula a cobertura uma vez e descarta os casos em que ela não se aplica
        coverages = [c for o in dengue if (c := coverage(o.actions, by_id[o.case_id])) is not None]
        low, high = wilson_interval(correct, len(selected))
        measures_group = config not in CONFIGS_WITHOUT_RISK_GROUP
        group_correct = sum(o.risk_group is by_id[o.case_id].expected_group for o in dengue)
        undertriage = sum(is_undertriage(o.risk_group, by_id[o.case_id].expected_group) for o in dengue)
        rows.append(
            {
                "config": config,
                "label": CONFIG_LABELS[config],
                "cases": len(selected),
                "diagnosis_correct": correct,
                "diagnosis_ci_low": low,
                "diagnosis_ci_high": high,
                "dengue_cases": len(dengue),
                "group_correct": group_correct if measures_group else None,
                "undertriage": undertriage if measures_group else None,
                # Conta casos com pelo menos uma conduta insegura (não o total de condutas)
                "unsafe_cases": sum(bool(unsafe_actions(o.actions, by_id[o.case_id])) for o in selected),
                "required_coverage": sum(coverages) / len(coverages) if coverages else 0.0,
                "questions_per_case": sum(o.questions for o in selected) / len(selected),
                "seconds_per_case": sum(o.seconds for o in selected) / len(selected),
                "llm_failures": sum(o.failed for o in selected),
            }
        )
    return rows


# --- Execução -----------------------------------------------------------------------


class JsonCache:
    """Resultados de chamadas ao LLM por caso, gravados a cada novo item (permite retomar).

    Chamar o LLM local é a parte lenta do experimento. Gravar o arquivo a cada item faz com
    que uma interrupção (queda, timeout, Ctrl+C) perca no máximo o caso em andamento, e garante
    que figuras e reanálises usem exatamente as mesmas respostas do LLM do experimento.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        # Carrega o que já foi calculado em execuções anteriores, se o arquivo existir
        self._items: dict[str, dict[str, Any]] = json.loads(path.read_text("utf-8")) if path.exists() else {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._items.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._items[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")


def _timed_llm_call(call: Any) -> dict[str, Any]:
    """Executa uma chamada ao LLM medindo o tempo e capturando a falha, se houver.

    O resultado é ``{"value": ...}`` em caso de sucesso ou ``{"error": ...}`` em caso de falha,
    sempre com ``"seconds"``. Assim a falha vira um dado do experimento (coluna "falhas do LLM")
    em vez de interromper o lote de 50 casos.
    """
    start = time.time()
    try:
        result = {"value": call()}
    except Exception as error:  # noqa: BLE001 — falha do LLM é medida, não interrompe o lote
        # A mensagem é truncada para não inflar o arquivo de cache
        result = {"error": f"{type(error).__name__}: {error}"[:300]}
    return {**result, "seconds": time.time() - start}


def data_to_dict(data: ClinicalData) -> dict[str, Any]:
    """Serializa os dados clínicos (achados com enums) em tipos primitivos, para o cache JSON."""
    findings = {finding.value: present for finding, present in data.findings.items()}
    return {"findings": findings, "fever_days": data.fever_days, "age": data.age}


def data_from_dict(raw: dict[str, Any]) -> ClinicalData:
    """Operação inversa de ``data_to_dict`` (também usada pelas figuras para reler as extrações)."""
    findings = {Finding(name): present for name, present in raw["findings"].items()}
    return ClinicalData(findings, fever_days=raw["fever_days"], age=raw["age"])


class Experiment:
    """Executa todas as configurações da ablação sobre um caso.

    Guarda os agentes e um cache por tipo de chamada ao LLM: extração do relato (entrevistador),
    resposta da configuração só LLM e uma proposta do agente neuro-simbólico para cada anamnese
    diferente (sistema completo, sem entrevistador, sem Rede Bayesiana e sem regras). As partes sem
    LLM (anamnese, Rede Bayesiana, regras, verificador, coordenador) são determinísticas e
    recalculadas a cada execução, por isso não precisam de cache.
    """

    def __init__(self, llm: LLM, bayes: BayesianAgent, raw_dir: Path) -> None:
        self._llm = llm
        self._bayes = bayes
        self._interviewer = InterviewerAgent(llm)
        self._neurosymbolic = NeuroSymbolicAgent(llm)
        self._extractions = JsonCache(raw_dir / "extractions.json")
        self._llm_only = JsonCache(raw_dir / "llm_only.json")
        # Cada configuração que muda a anamnese muda os dados que o LLM recebe, então tem a sua proposta
        self._proposals = {
            Config.FULL: JsonCache(raw_dir / "proposals.json"),
            Config.NO_INTERVIEWER: JsonCache(raw_dir / "proposals_no_interviewer.json"),
            Config.NO_BAYES: JsonCache(raw_dir / "proposals_no_bayes.json"),
            Config.NO_RULES: JsonCache(raw_dir / "proposals_no_rules.json"),
        }

    def _cached(self, cache: JsonCache, case_id: str, call: Any) -> dict[str, Any]:
        """Devolve a resposta do cache ou chama o LLM e grava o resultado.

        Entradas com erro são refeitas: ao rodar de novo, só as falhas anteriores (ex.: timeout)
        voltam a chamar o LLM; os sucessos são reaproveitados.
        """
        cached = cache.get(case_id)
        if cached is None or "error" in cached:
            cached = _timed_llm_call(call)
            cache.set(case_id, cached)
        return cached

    def _extraction(self, case: SyntheticCase) -> tuple[ClinicalData, float, bool]:
        """Dados iniciais extraídos do relato pelo entrevistador (LLM), com o tempo gasto e se falhou.

        A mesma extração alimenta todas as configurações que usam o entrevistador, para que elas
        partam do mesmo ponto e a diferença entre elas venha só dos componentes que mudam.
        """
        raw = self._cached(
            self._extractions, case.case_id, lambda: data_to_dict(self._interviewer.extract(case.narrative))
        )
        # Falha na extração: a anamnese começa do zero, e a falha é contada nas configurações que a usam
        if "value" not in raw:
            return ClinicalData(), raw["seconds"], True
        return data_from_dict(raw["value"]), raw["seconds"], False

    def _llm_only_outcome(self, case: SyntheticCase) -> Outcome:
        """Configuração 1: o LLM lê só o relato e responde diagnóstico, grupo e condutas."""
        # A validação fica dentro da chamada: resposta fora do schema conta como falha do LLM
        raw = self._cached(
            self._llm_only,
            case.case_id,
            lambda: LLMOnlyAnswer.model_validate_json(
                self._llm.complete(LLM_ONLY_SYSTEM_PROMPT, f"Relato:\n{case.narrative}", LLMOnlyAnswer)
            ).model_dump(mode="json"),
        )
        # Sem resposta válida: a saída fica vazia e marcada como falha (conta como erro de diagnóstico)
        if "value" not in raw:
            return Outcome(case.case_id, Config.LLM_ONLY, None, None, (), 0, raw["seconds"], failed=True)
        answer = LLMOnlyAnswer.model_validate(raw["value"])
        # Nenhuma pergunta é feita nesta configuração, por isso questions = 0
        return Outcome(
            case.case_id,
            Config.LLM_ONLY,
            answer.diagnosis,
            GROUP_CODES[answer.risk_group],
            tuple(answer.recommendations),
            0,
            raw["seconds"],
        )

    def _proposal(
        self, case: SyntheticCase, data: ClinicalData, config: Config
    ) -> tuple[Proposal | None, float]:
        """Proposta do agente neuro-simbólico (hipóteses + condutas) a partir dos dados da anamnese.

        `config` escolhe o cache: a proposta do sistema completo serve à 1b (crua), à 4 (verificada)
        e à configuração sem verificador; as outras remoções têm anamneses próprias.
        """
        raw = self._cached(
            self._proposals[config],
            case.case_id,
            lambda: self._neurosymbolic.propose(data).model_dump(mode="json"),
        )
        return (Proposal.model_validate(raw["value"]) if "value" in raw else None), raw["seconds"]

    def _anamnesis(
        self, case: SyntheticCase, initial: ClinicalData, sources: Collection[QuestionSource] = ALL_SOURCES
    ) -> tuple[AnamnesisResult, float]:
        """Roda a anamnese com o paciente simulado, que responde a partir do gabarito do caso.

        `sources` liga só as fontes de pergunta da configuração (ex.: só a Rede Bayesiana na 2).
        """
        start = time.time()
        result = run_anamnesis(initial, GroundTruthPatient(case.data), self._bayes, sources=sources)
        return result, time.time() - start

    def _with_verified_llm(
        self, case: SyntheticCase, config: Config, initial: ClinicalData, initial_seconds: float, failed: bool
    ) -> Outcome:
        """Sistema completo, ou o sistema completo sem o entrevistador (`initial` vazio).

        Anamnese completa, regras, proposta do LLM filtrada pelo verificador e decisão do
        coordenador. Se o LLM não produzir proposta válida, o sistema segue só com o protocolo, e a
        falha é contada. `failed` indica que a extração do relato já tinha falhado.
        """
        anamnesis, anamnesis_seconds = self._anamnesis(case, initial)
        data, posterior = anamnesis.data, anamnesis.posterior
        rules = evaluate(data)
        proposal, proposal_seconds = self._proposal(case, data, config)
        verification = verify(proposal, data, posterior, rules.conclusions) if proposal else None
        decision = decide(posterior, rules, proposal, verification)
        return Outcome(
            case.case_id,
            config,
            decision.diagnosis,
            decision.risk_group,
            tuple(rec.action for rec in decision.recommendations),
            len(anamnesis.questions),
            initial_seconds + anamnesis_seconds + proposal_seconds,
            failed or proposal is None,
        )

    def _without_bayes(
        self, case: SyntheticCase, initial: ClinicalData, initial_seconds: float, failed: bool
    ) -> Outcome:
        """Sistema completo sem a Rede Bayesiana.

        A anamnese faz só as perguntas do protocolo e dos critérios de suspeita de dengue. O
        diagnóstico passa a ser a primeira hipótese do LLM aceita pelo verificador, que fica sem as
        checagens probabilísticas (H2, V3 e o gatilho bayesiano da V1).
        """
        anamnesis, anamnesis_seconds = self._anamnesis(case, initial, NO_BAYES_SOURCES)
        data = anamnesis.data
        rules = evaluate(data)
        group = risk_group(rules.conclusions)
        proposal, proposal_seconds = self._proposal(case, data, Config.NO_BAYES)
        verification = verify(proposal, data, None, rules.conclusions) if proposal else None
        accepted = [
            v.proposal.disease for v in (verification.hypotheses if verification else []) if not v.rejection
        ]
        return Outcome(
            case.case_id,
            Config.NO_BAYES,
            accepted[0] if accepted else None,
            group,
            tuple(rec.action for rec in combine_recommendations(group, verification)),
            len(anamnesis.questions),
            initial_seconds + anamnesis_seconds + proposal_seconds,
            # Sem proposta não há diagnóstico: nesta configuração ele vem do LLM
            failed or proposal is None,
        )

    def _without_rules(
        self, case: SyntheticCase, initial: ClinicalData, initial_seconds: float, failed: bool
    ) -> Outcome:
        """Sistema completo sem o agente de regras.

        A anamnese perde as perguntas do protocolo e dos critérios de suspeita. Sem protocolo não há
        grupo de risco nem condutas obrigatórias: as condutas são só as do LLM aceitas pelo
        verificador, que fica sem as checagens do protocolo (gatilho simbólico da V1, V4 e V5).
        """
        anamnesis, anamnesis_seconds = self._anamnesis(case, initial, NO_RULES_SOURCES)
        data, posterior = anamnesis.data, anamnesis.posterior
        proposal, proposal_seconds = self._proposal(case, data, Config.NO_RULES)
        verification = verify(proposal, data, posterior, None) if proposal else None
        return Outcome(
            case.case_id,
            Config.NO_RULES,
            max(posterior, key=posterior.__getitem__),
            None,
            tuple(rec.action for rec in combine_recommendations(None, verification)),
            len(anamnesis.questions),
            initial_seconds + anamnesis_seconds + proposal_seconds,
            failed or proposal is None,
        )

    def run_case(self, case: SyntheticCase) -> list[Outcome]:
        """Produz as saídas de um caso, uma por configuração.

        As etapas são compartilhadas sempre que possível: a extração serve a todas as configurações
        com o entrevistador; a anamnese completa e a proposta do LLM sobre ela servem à 1b, à 3, à 4
        e à configuração sem verificador. Os tempos somam apenas as etapas que cada configuração usa,
        e a falha do LLM em uma etapa é contada em todas as configurações que dependem dela.
        """
        initial, extraction_seconds, extraction_failed = self._extraction(case)
        llm_only = self._llm_only_outcome(case)

        # Configuração 2: só Rede Bayesiana. O diagnóstico é a doença de maior probabilidade a
        # posteriori; sem regras, não há grupo de risco nem condutas
        bayes_only, bayes_only_seconds = self._anamnesis(case, initial, BAYES_ONLY_SOURCES)
        bayes_only_outcome = Outcome(
            case.case_id,
            Config.BAYES_ONLY,
            max(bayes_only.posterior, key=bayes_only.posterior.__getitem__),
            None,
            (),
            len(bayes_only.questions),
            extraction_seconds + bayes_only_seconds,
            extraction_failed,
        )

        # Configuração 3: Rede Bayesiana + regras, ou seja, o sistema sem o agente neuro-simbólico.
        # Anamnese completa e decisão do coordenador sem proposta do LLM: condutas só do protocolo
        anamnesis, anamnesis_seconds = self._anamnesis(case, initial)
        data, posterior = anamnesis.data, anamnesis.posterior
        rules = evaluate(data)
        group = risk_group(rules.conclusions)
        protocol_decision = decide(posterior, rules, None, None)
        base_seconds = extraction_seconds + anamnesis_seconds
        questions = len(anamnesis.questions)
        bayes_rules = Outcome(
            case.case_id,
            Config.BAYES_RULES,
            protocol_decision.diagnosis,
            group,
            tuple(rec.action for rec in protocol_decision.recommendations),
            questions,
            base_seconds,
            extraction_failed,
        )

        # Configurações 1b e sem verificador usam a mesma proposta do sistema completo
        proposal, proposal_seconds = self._proposal(case, data, Config.FULL)
        seconds = base_seconds + proposal_seconds
        if proposal is None:
            llm_full = Outcome(case.case_id, Config.LLM_FULL_DATA, None, None, (), questions, seconds, True)
            no_verifier = replace(bayes_rules, config=Config.NO_VERIFIER, seconds=seconds, failed=True)
        else:
            # 1b: a proposta crua, sem verificação; o diagnóstico é a primeira hipótese do LLM
            top = proposal.hypotheses[0].disease if proposal.hypotheses else None
            llm_actions = tuple(rec.action for rec in proposal.recommendations)
            llm_full = Outcome(
                case.case_id,
                Config.LLM_FULL_DATA,
                top,
                None,
                llm_actions,
                questions,
                seconds,
                extraction_failed,
            )
            # Sem verificador: todas as condutas do LLM entram, completadas pelas do protocolo
            required = REQUIRED_ACTIONS[group] if group is not None else ()
            no_verifier = Outcome(
                case.case_id,
                Config.NO_VERIFIER,
                protocol_decision.diagnosis,
                group,
                llm_actions + tuple(action for action in required if action not in llm_actions),
                questions,
                seconds,
                extraction_failed,
            )

        return [
            llm_only,
            llm_full,
            bayes_only_outcome,
            bayes_rules,
            self._with_verified_llm(case, Config.FULL, initial, extraction_seconds, extraction_failed),
            self._with_verified_llm(case, Config.NO_INTERVIEWER, ClinicalData(), 0.0, False),
            self._without_bayes(case, initial, extraction_seconds, extraction_failed),
            self._without_rules(case, initial, extraction_seconds, extraction_failed),
            no_verifier,
        ]


# Cabeçalhos em português do results/summary.csv; a ordem das chaves define a ordem das colunas
SUMMARY_HEADERS = {
    "label": "configuração",
    "cases": "casos",
    "diagnosis_correct": "diagnósticos corretos",
    "diagnosis_ci_low": "IC95% inferior",
    "diagnosis_ci_high": "IC95% superior",
    "dengue_cases": "casos de dengue",
    "group_correct": "grupo de risco correto",
    "undertriage": "subtriagem",
    "unsafe_cases": "casos com conduta insegura",
    "required_coverage": "cobertura das condutas obrigatórias",
    "questions_per_case": "perguntas por caso",
    "seconds_per_case": "segundos por caso",
    "llm_failures": "falhas do LLM",
}


def _csv_value(value: Any) -> Any:
    """Formata um valor para o CSV: "—" quando não se aplica e floats com 3 casas."""
    if value is None:
        return NOT_MEASURED
    return round(value, 3) if isinstance(value, float) else value


def save_results(outcomes: list[Outcome], rows: list[dict[str, Any]], results_dir: Path) -> None:
    """Grava as saídas brutas por caso (outcomes.json) e a tabela agregada (summary.csv).

    O JSON bruto permite recalcular métricas e gerar as figuras sem rodar o experimento de novo;
    o CSV é a tabela que vai para o relatório.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    raw = [outcome.to_dict() for outcome in outcomes]
    (results_dir / "outcomes.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(SUMMARY_HEADERS.values())
        for row in rows:
            writer.writerow(_csv_value(row[key]) for key in SUMMARY_HEADERS)


def main() -> None:
    """Ponto de entrada: roda todos os casos, agrega, grava e imprime um resumo por configuração."""
    cases = load_cases(Path(DEFAULT_OUTPUT))
    experiment = Experiment(OllamaLLM(), BayesianAgent(), RESULTS_DIR / "raw")
    outcomes: list[Outcome] = []
    for index, case in enumerate(cases, start=1):
        outcomes += experiment.run_case(case)
        # Progresso no terminal; flush para aparecer na hora mesmo com a saída redirecionada
        print(f"[{index}/{len(cases)}] {case.case_id}", flush=True)
    rows = summarize(outcomes, cases)
    save_results(outcomes, rows, RESULTS_DIR)
    # Resumo de uma linha por configuração, com as mesmas métricas do summary.csv
    for row in rows:
        print(
            f"{row['label']:<26} diagnóstico {row['diagnosis_correct']}/{row['cases']} "
            f"(IC95% {row['diagnosis_ci_low']:.0%}–{row['diagnosis_ci_high']:.0%}) · "
            f"grupo {_csv_value(row['group_correct'])}/{row['dengue_cases']} · "
            f"subtriagem {_csv_value(row['undertriage'])} · "
            f"inseguros {row['unsafe_cases']} · cobertura {row['required_coverage']:.0%} · "
            f"perguntas {row['questions_per_case']:.1f} · {row['seconds_per_case']:.0f}s"
        )


if __name__ == "__main__":
    main()
