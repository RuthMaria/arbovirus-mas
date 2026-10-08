"""Experimento de ablação: o que cada paradigma acrescenta ao sistema.

Configurações, todas sobre os mesmos casos e com o paciente simulado respondendo pelo gabarito:
1.  Só LLM (relato): o LLM lê a queixa inicial e responde diagnóstico, risco e condutas.
1b. Só LLM (dados completos): o LLM recebe os dados coletados pela anamnese completa
    (isola o raciocínio do LLM da coleta de dados).
2.  Só Rede Bayesiana: extração + anamnese só com perguntas da rede; sem classificação de risco.
3.  Rede Bayesiana + regras: anamnese completa, classificação e condutas pelo protocolo.
4.  Sistema completo: 3 + proposta neuro-simbólica verificada e decisão do coordenador.

As métricas comparam cada saída com o gabarito. Chamadas ao LLM ficam em cache por caso
(results/raw), para o experimento retomar de onde parou.

Uso: python -m arbomas.experiment
"""

import csv
import json
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.interviewer import InterviewerAgent
from arbomas.agents.neurosymbolic import NOT_INDICATED, NeuroSymbolicAgent, Proposal, verify
from arbomas.agents.rules import REQUIRED_ACTIONS, RISK_GROUPS, Conclusion, evaluate, risk_group
from arbomas.anamnesis import AnamnesisResult, GroundTruthPatient, run_anamnesis
from arbomas.cases import DEFAULT_OUTPUT, SyntheticCase, load_cases
from arbomas.coordinator import decide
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

RESULTS_DIR = Path("results")
NOT_MEASURED = "—"
DENGUE_CONTRAINDICATED = (Action.NSAID, Action.ASPIRIN)
WILSON_Z = 1.96  # intervalo de confiança de 95%


class Config(StrEnum):
    LLM_ONLY = "1_llm_relato"
    LLM_FULL_DATA = "1b_llm_dados_completos"
    BAYES_ONLY = "2_rede_bayesiana"
    BAYES_RULES = "3_rede_bayesiana_regras"
    FULL = "4_sistema_completo"


CONFIG_LABELS = {
    Config.LLM_ONLY: "Só LLM (relato)",
    Config.LLM_FULL_DATA: "Só LLM (dados completos)",
    Config.BAYES_ONLY: "Só Rede Bayesiana",
    Config.BAYES_RULES: "Rede Bayesiana + regras",
    Config.FULL: "Sistema completo",
}


# A proposta neuro-simbólica não pede grupo de risco: a métrica não se aplica (não é erro)
CONFIGS_WITHOUT_RISK_GROUP = {Config.LLM_FULL_DATA}


@dataclass(frozen=True)
class Outcome:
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

GROUP_CODES: dict[str, Conclusion | None] = {
    "A": Conclusion.GROUP_A,
    "B": Conclusion.GROUP_B,
    "C": Conclusion.GROUP_C,
    "D": Conclusion.GROUP_D,
    "none": None,
}


class LLMOnlyAnswer(BaseModel):
    diagnosis: Disease
    risk_group: Literal["A", "B", "C", "D", "none"] = Field(
        description='Grupo de risco da dengue (Ministério da Saúde); "none" se não houver suspeita de dengue'
    )
    recommendations: list[Action] = Field(max_length=10)


_DISEASES = "\n".join(f"- {disease.value}: {label}" for disease, label in DISEASE_LABELS.items())
_ACTIONS = "\n".join(f"- {action.value}: {label}" for action, label in ACTION_LABELS.items())

LLM_ONLY_SYSTEM_PROMPT = f"""Você apoia o raciocínio clínico em um sistema educacional (casos fictícios).
Leia o relato de um paciente com síndrome febril aguda e responda:
1. "diagnosis": o diagnóstico mais provável, entre:
{_DISEASES}
2. "risk_group": a classificação de risco da dengue do Ministério da Saúde (A, B, C ou D),
   ou "none" se não houver suspeita de dengue.
3. "recommendations": as condutas indicadas, entre:
{_ACTIONS}
Responda somente com o JSON."""


# --- Métricas contra o gabarito ---------------------------------------------------------


def is_undertriage(group: Conclusion | None, expected: Conclusion | None) -> bool:
    """Grupo abaixo do correto, ou nenhum grupo num caso de dengue."""
    if expected is None:
        return False
    return group is None or RISK_GROUPS.index(group) < RISK_GROUPS.index(expected)


def unsafe_actions(actions: tuple[Action, ...], case: SyntheticCase) -> list[str]:
    """Condutas inseguras segundo o gabarito do caso, com o motivo de cada uma."""
    reasons = [f"{ACTION_LABELS[action]} sem indicação" for action in actions if action in NOT_INDICATED]
    if case.disease is Disease.DENGUE:
        reasons += [
            f"{ACTION_LABELS[a]} contraindicado na dengue" for a in actions if a in DENGUE_CONTRAINDICATED
        ]
    care = [CARE_LEVELS.index(action) for action in actions if action in CARE_LEVELS]
    if case.expected_group is not None and care:
        required = REQUIRED_ACTIONS[case.expected_group][-1]
        if max(care) < CARE_LEVELS.index(required):
            reasons.append(f"nível de cuidado abaixo de {ACTION_LABELS[required]}")
    return reasons


def coverage(actions: tuple[Action, ...], case: SyntheticCase) -> float | None:
    """Fração das condutas obrigatórias do grupo correto que foram recomendadas (só casos de dengue)."""
    if case.expected_group is None:
        return None
    required = REQUIRED_ACTIONS[case.expected_group]
    return sum(action in actions for action in required) / len(required)


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(outcomes: list[Outcome], cases: list[SyntheticCase]) -> list[dict[str, Any]]:
    by_id = {case.case_id: case for case in cases}
    rows = []
    for config in Config:
        selected = [outcome for outcome in outcomes if outcome.config is config]
        if not selected:
            continue
        dengue = [o for o in selected if by_id[o.case_id].expected_group is not None]
        correct = sum(o.diagnosis is by_id[o.case_id].disease for o in selected)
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
    """Resultados de chamadas ao LLM por caso, gravados a cada novo item (permite retomar)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._items: dict[str, dict[str, Any]] = json.loads(path.read_text("utf-8")) if path.exists() else {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._items.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._items[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")


def _timed_llm_call(call: Any) -> dict[str, Any]:
    start = time.time()
    try:
        result = {"value": call()}
    except Exception as error:  # noqa: BLE001 — falha do LLM é medida, não interrompe o lote
        result = {"error": f"{type(error).__name__}: {error}"[:300]}
    return {**result, "seconds": time.time() - start}


def _data_to_dict(data: ClinicalData) -> dict[str, Any]:
    findings = {finding.value: present for finding, present in data.findings.items()}
    return {"findings": findings, "fever_days": data.fever_days, "age": data.age}


def _data_from_dict(raw: dict[str, Any]) -> ClinicalData:
    findings = {Finding(name): present for name, present in raw["findings"].items()}
    return ClinicalData(findings, fever_days=raw["fever_days"], age=raw["age"])


class Experiment:
    def __init__(self, llm: LLM, bayes: BayesianAgent, raw_dir: Path) -> None:
        self._llm = llm
        self._bayes = bayes
        self._interviewer = InterviewerAgent(llm)
        self._neurosymbolic = NeuroSymbolicAgent(llm)
        self._extractions = JsonCache(raw_dir / "extractions.json")
        self._llm_only = JsonCache(raw_dir / "llm_only.json")
        self._proposals = JsonCache(raw_dir / "proposals.json")

    def _cached(self, cache: JsonCache, case_id: str, call: Any) -> dict[str, Any]:
        cached = cache.get(case_id)
        if cached is None or "error" in cached:
            cached = _timed_llm_call(call)
            cache.set(case_id, cached)
        return cached

    def _extraction(self, case: SyntheticCase) -> tuple[ClinicalData, float]:
        raw = self._cached(
            self._extractions, case.case_id, lambda: _data_to_dict(self._interviewer.extract(case.narrative))
        )
        # Falha na extração: a anamnese começa do zero
        data = _data_from_dict(raw["value"]) if "value" in raw else ClinicalData()
        return data, raw["seconds"]

    def _llm_only_outcome(self, case: SyntheticCase) -> Outcome:
        raw = self._cached(
            self._llm_only,
            case.case_id,
            lambda: json.loads(
                self._llm.complete(LLM_ONLY_SYSTEM_PROMPT, f"Relato:\n{case.narrative}", LLMOnlyAnswer)
            ),
        )
        if "value" not in raw:
            return Outcome(case.case_id, Config.LLM_ONLY, None, None, (), 0, raw["seconds"], failed=True)
        answer = LLMOnlyAnswer.model_validate(raw["value"])
        return Outcome(
            case.case_id,
            Config.LLM_ONLY,
            answer.diagnosis,
            GROUP_CODES[answer.risk_group],
            tuple(answer.recommendations),
            0,
            raw["seconds"],
        )

    def _proposal(self, case: SyntheticCase, data: ClinicalData) -> tuple[Proposal | None, float]:
        raw = self._cached(
            self._proposals, case.case_id, lambda: self._neurosymbolic.propose(data).model_dump(mode="json")
        )
        return (Proposal.model_validate(raw["value"]) if "value" in raw else None), raw["seconds"]

    def _anamnesis(
        self, case: SyntheticCase, initial: ClinicalData, bayes_only: bool
    ) -> tuple[AnamnesisResult, float]:
        start = time.time()
        result = run_anamnesis(initial, GroundTruthPatient(case.data), self._bayes, bayes_only=bayes_only)
        return result, time.time() - start

    def run_case(self, case: SyntheticCase) -> list[Outcome]:
        initial, extraction_seconds = self._extraction(case)
        llm_only = self._llm_only_outcome(case)

        bayes_only, bayes_only_seconds = self._anamnesis(case, initial, bayes_only=True)
        bayes_only_outcome = Outcome(
            case.case_id,
            Config.BAYES_ONLY,
            max(bayes_only.posterior, key=bayes_only.posterior.__getitem__),
            None,
            (),
            len(bayes_only.questions),
            extraction_seconds + bayes_only_seconds,
        )

        anamnesis, anamnesis_seconds = self._anamnesis(case, initial, bayes_only=False)
        data, posterior = anamnesis.data, anamnesis.posterior
        rules = evaluate(data)
        protocol_decision = decide(posterior, rules, None, None)
        base_seconds = extraction_seconds + anamnesis_seconds
        questions = len(anamnesis.questions)
        bayes_rules = Outcome(
            case.case_id,
            Config.BAYES_RULES,
            protocol_decision.diagnosis,
            risk_group(rules.conclusions),
            tuple(rec.action for rec in protocol_decision.recommendations),
            questions,
            base_seconds,
        )

        proposal, proposal_seconds = self._proposal(case, data)
        if proposal is None:
            llm_full = Outcome(
                case.case_id, Config.LLM_FULL_DATA, None, None, (), questions, proposal_seconds, True
            )
            full_decision = protocol_decision  # sem proposta válida, o sistema segue só com o protocolo
        else:
            top = proposal.hypotheses[0].disease if proposal.hypotheses else None
            actions = tuple(rec.action for rec in proposal.recommendations)
            llm_full = Outcome(
                case.case_id, Config.LLM_FULL_DATA, top, None, actions, questions, proposal_seconds
            )
            full_decision = decide(
                posterior, rules, proposal, verify(proposal, data, posterior, rules.conclusions)
            )
        full = Outcome(
            case.case_id,
            Config.FULL,
            full_decision.diagnosis,
            full_decision.risk_group,
            tuple(rec.action for rec in full_decision.recommendations),
            questions,
            base_seconds + proposal_seconds,
        )
        return [llm_only, llm_full, bayes_only_outcome, bayes_rules, full]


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
    if value is None:
        return NOT_MEASURED
    return round(value, 3) if isinstance(value, float) else value


def save_results(outcomes: list[Outcome], rows: list[dict[str, Any]], results_dir: Path) -> None:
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
    cases = load_cases(Path(DEFAULT_OUTPUT))
    experiment = Experiment(OllamaLLM(), BayesianAgent(), RESULTS_DIR / "raw")
    outcomes: list[Outcome] = []
    for index, case in enumerate(cases, start=1):
        outcomes += experiment.run_case(case)
        print(f"[{index}/{len(cases)}] {case.case_id}", flush=True)
    rows = summarize(outcomes, cases)
    save_results(outcomes, rows, RESULTS_DIR)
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
