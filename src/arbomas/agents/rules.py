"""Agente simbólico: regras determinísticas do protocolo de manejo da dengue (Ministério da Saúde).

As regras são avaliadas em uma única passada, na ordem da lista (estratificação): uma regra
só testa conclusões derivadas por regras anteriores. Cada disparo fica registrado no rastro,
que é a explicação do agente.

Conteúdo educacional baseado em casos fictícios — não usar para decisões clínicas reais.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from arbomas.knowledge import (
    SEVERITY_SIGNS,
    SPECIAL_CONDITIONS,
    WARNING_SIGNS,
    ClinicalData,
    Finding,
)

MAX_DENGUE_FEVER_DAYS = 7
MIN_SUSPICION_CRITERIA = 2
INFANT_MAX_AGE = 2
ELDERLY_MIN_AGE = 65


class Conclusion(StrEnum):
    SUSPECTED_DENGUE = "suspected_dengue"
    SEVERITY_SIGN = "severity_sign"
    WARNING_SIGN = "warning_sign"
    SPECIAL_CONDITION = "special_condition"
    SKIN_BLEEDING = "skin_bleeding"
    GROUP_D = "group_d"
    GROUP_C = "group_c"
    GROUP_B = "group_b"
    GROUP_A = "group_a"
    NSAID_CONTRAINDICATED = "nsaid_contraindicated"


@dataclass(frozen=True)
class Rule:
    name: str
    description: str
    condition: Callable[[ClinicalData, set[Conclusion]], bool]
    conclusion: Conclusion


@dataclass(frozen=True)
class RulesResult:
    conclusions: set[Conclusion]
    fired_rules: list[Rule]
    # Achados que o protocolo exige investigar antes de a classificação ser definitiva
    pending_findings: list[Finding]


def _any(data: ClinicalData, findings: tuple[Finding, ...]) -> bool:
    return any(data.has(finding) for finding in findings)


def _dengue_suspicion_criteria(data: ClinicalData) -> int:
    criteria = (
        (Finding.NAUSEA_VOMITING,),
        (Finding.RASH,),
        (Finding.MYALGIA, Finding.INTENSE_ARTHRALGIA),
        (Finding.HEADACHE, Finding.RETRO_ORBITAL_PAIN),
        (Finding.PETECHIAE, Finding.POSITIVE_TOURNIQUET_TEST),
        (Finding.LEUKOPENIA,),
    )
    return sum(_any(data, group) for group in criteria)


def _is_suspected_dengue(data: ClinicalData, _: set[Conclusion]) -> bool:
    fever_in_window = data.fever_days is None or data.fever_days <= MAX_DENGUE_FEVER_DAYS
    return (
        data.has(Finding.FEVER)
        and fever_in_window
        and _dengue_suspicion_criteria(data) >= MIN_SUSPICION_CRITERIA
    )


def _has_special_condition(data: ClinicalData, _: set[Conclusion]) -> bool:
    age_at_risk = data.age is not None and (data.age < INFANT_MAX_AGE or data.age > ELDERLY_MIN_AGE)
    return age_at_risk or _any(data, SPECIAL_CONDITIONS)


RULES: list[Rule] = [
    Rule(
        "R1-suspeita-dengue",
        "Febre há até 7 dias com pelo menos 2 manifestações compatíveis define caso suspeito de dengue.",
        _is_suspected_dengue,
        Conclusion.SUSPECTED_DENGUE,
    ),
    Rule(
        "R2-sinal-gravidade",
        "Choque, sangramento grave ou disfunção grave de órgão são sinais de dengue grave.",
        lambda data, _: _any(data, SEVERITY_SIGNS),
        Conclusion.SEVERITY_SIGN,
    ),
    Rule(
        "R3-sinal-alarme",
        "Presença de ao menos um sinal de alarme da dengue.",
        lambda data, _: _any(data, WARNING_SIGNS),
        Conclusion.WARNING_SIGN,
    ),
    Rule(
        "R4-condicao-especial",
        "Gestante, menor de 2 anos, maior de 65 anos, comorbidade ou risco social.",
        _has_special_condition,
        Conclusion.SPECIAL_CONDITION,
    ),
    Rule(
        "R5-sangramento-pele",
        "Petéquias ou prova do laço positiva indicam sangramento de pele.",
        lambda data, _: _any(data, (Finding.PETECHIAE, Finding.POSITIVE_TOURNIQUET_TEST)),
        Conclusion.SKIN_BLEEDING,
    ),
    Rule(
        "R6-grupo-D",
        "Suspeita de dengue com sinal de gravidade: classificação no grupo D.",
        lambda _, c: {Conclusion.SUSPECTED_DENGUE, Conclusion.SEVERITY_SIGN} <= c,
        Conclusion.GROUP_D,
    ),
    Rule(
        "R7-grupo-C",
        "Suspeita de dengue com sinal de alarme e sem sinal de gravidade: grupo C.",
        lambda _, c: (
            Conclusion.SUSPECTED_DENGUE in c and Conclusion.WARNING_SIGN in c and Conclusion.GROUP_D not in c
        ),
        Conclusion.GROUP_C,
    ),
    Rule(
        "R8-grupo-B",
        "Suspeita de dengue sem alarme/gravidade, com condição especial ou sangramento de pele: grupo B.",
        lambda _, c: (
            Conclusion.SUSPECTED_DENGUE in c
            and not c & {Conclusion.GROUP_D, Conclusion.GROUP_C}
            and bool(c & {Conclusion.SPECIAL_CONDITION, Conclusion.SKIN_BLEEDING})
        ),
        Conclusion.GROUP_B,
    ),
    Rule(
        "R9-grupo-A",
        "Suspeita de dengue sem sinais de alarme, gravidade, condição especial ou sangramento: grupo A.",
        lambda _, c: (
            Conclusion.SUSPECTED_DENGUE in c
            and not c & {Conclusion.GROUP_D, Conclusion.GROUP_C, Conclusion.GROUP_B}
        ),
        Conclusion.GROUP_A,
    ),
    Rule(
        "R10-contraindicacao-aine",
        "Na suspeita de dengue, AINEs e ácido acetilsalicílico são contraindicados (risco de sangramento).",
        lambda _, c: Conclusion.SUSPECTED_DENGUE in c,
        Conclusion.NSAID_CONTRAINDICATED,
    ),
]

RECOMMENDATIONS: dict[Conclusion, str] = {
    Conclusion.GROUP_A: (
        "Grupo A: acompanhamento ambulatorial, hidratação oral (cerca de 60 mL/kg/dia), "
        "sintomáticos (dipirona ou paracetamol) e orientação sobre sinais de alarme e retorno."
    ),
    Conclusion.GROUP_B: (
        "Grupo B: hemograma obrigatório, hidratação oral e observação na unidade "
        "até o resultado do exame e a reavaliação."
    ),
    Conclusion.GROUP_C: (
        "Grupo C: hidratação venosa imediata (10 mL/kg de soro fisiológico na primeira hora), "
        "exames complementares e internação com reavaliação clínica frequente."
    ),
    Conclusion.GROUP_D: (
        "Grupo D: expansão volêmica imediata (20 mL/kg em até 20 minutos, podendo repetir) "
        "e transferência para leito de terapia intensiva."
    ),
    Conclusion.NSAID_CONTRAINDICATED: "Evitar anti-inflamatórios não esteroidais e ácido acetilsalicílico.",
}


def evaluate(data: ClinicalData) -> RulesResult:
    conclusions: set[Conclusion] = set()
    fired_rules: list[Rule] = []
    for rule in RULES:
        if rule.condition(data, conclusions):
            conclusions.add(rule.conclusion)
            fired_rules.append(rule)

    pending_findings: list[Finding] = []
    if Conclusion.SUSPECTED_DENGUE in conclusions and Conclusion.GROUP_D not in conclusions:
        pending_findings = data.unknown(SEVERITY_SIGNS + WARNING_SIGNS)

    return RulesResult(conclusions, fired_rules, pending_findings)
