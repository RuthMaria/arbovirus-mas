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
    SKIN_BLEEDING_SIGNS,
    SPECIAL_CONDITIONS,
    WARNING_SIGNS,
    Action,
    ClinicalData,
    Finding,
)

MAX_DENGUE_FEVER_DAYS = 7
MIN_SUSPICION_CRITERIA = 2
INFANT_MAX_AGE = 2
ELDERLY_MIN_AGE = 65
# Probabilidade (Rede Bayesiana) a partir da qual a dengue é tratada como possível por segurança:
# a suspeita precisa ser verificada e as contraindicações da dengue passam a valer
DENGUE_PLAUSIBLE = 0.2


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


# Manifestações que, junto com a febre, definem caso suspeito; cada grupo conta um critério
SUSPICION_CRITERIA: tuple[tuple[Finding, ...], ...] = (
    (Finding.NAUSEA_VOMITING,),
    (Finding.RASH,),
    (Finding.MYALGIA, Finding.INTENSE_ARTHRALGIA),
    (Finding.HEADACHE, Finding.RETRO_ORBITAL_PAIN),
    SKIN_BLEEDING_SIGNS,
    (Finding.LEUKOPENIA,),
)


def _dengue_suspicion_criteria(data: ClinicalData) -> int:
    return sum(_any(data, group) for group in SUSPICION_CRITERIA)


def _fever_in_window(data: ClinicalData) -> bool:
    return data.fever_days is None or data.fever_days <= MAX_DENGUE_FEVER_DAYS


def missing_suspicion_findings(data: ClinicalData) -> list[Finding]:
    """Achados ainda não investigados que podem confirmar a suspeita de dengue.

    Vazio quando a suspeita já está descartada pela febre (ausente ou fora da janela).
    """
    if data.findings.get(Finding.FEVER) is False or not _fever_in_window(data):
        return []
    criteria = [
        finding for group in SUSPICION_CRITERIA if not _any(data, group) for finding in data.unknown(group)
    ]
    return data.unknown((Finding.FEVER,)) + criteria


def _is_suspected_dengue(data: ClinicalData, _: set[Conclusion]) -> bool:
    return (
        data.has(Finding.FEVER)
        and _fever_in_window(data)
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
        lambda data, _: _any(data, SKIN_BLEEDING_SIGNS),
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

RISK_GROUPS = (Conclusion.GROUP_A, Conclusion.GROUP_B, Conclusion.GROUP_C, Conclusion.GROUP_D)

# Condutas do catálogo que o protocolo exige em cada grupo; a última é o nível de cuidado mínimo
REQUIRED_ACTIONS: dict[Conclusion, tuple[Action, ...]] = {
    Conclusion.GROUP_A: (
        Action.ORAL_HYDRATION,
        Action.ANTIPYRETIC,
        Action.WARNING_SIGNS_GUIDANCE,
        Action.OUTPATIENT_FOLLOWUP,
    ),
    Conclusion.GROUP_B: (Action.BLOOD_COUNT, Action.ORAL_HYDRATION, Action.OBSERVATION),
    Conclusion.GROUP_C: (Action.IV_HYDRATION, Action.BLOOD_COUNT, Action.HOSPITAL_ADMISSION),
    Conclusion.GROUP_D: (Action.VOLUME_EXPANSION, Action.ICU_TRANSFER),
}

CONTRAINDICATED_ACTIONS: dict[Conclusion, tuple[Action, ...]] = {
    Conclusion.NSAID_CONTRAINDICATED: (Action.NSAID, Action.ASPIRIN),
}


def risk_group(conclusions: set[Conclusion]) -> Conclusion | None:
    return next((group for group in RISK_GROUPS if group in conclusions), None)


def _pending_findings(data: ClinicalData, conclusions: set[Conclusion]) -> list[Finding]:
    """Achados que o protocolo exige conhecer para fechar a classificação de risco.

    Gravidade e alarme decidem os grupos D e C; enquanto o caso não for C nem D,
    sangramento de pele e condições especiais ainda podem colocá-lo no grupo B.
    """
    if Conclusion.SUSPECTED_DENGUE not in conclusions or Conclusion.GROUP_D in conclusions:
        return []
    if Conclusion.GROUP_C in conclusions:
        return data.unknown(SEVERITY_SIGNS)
    return data.unknown(SEVERITY_SIGNS + WARNING_SIGNS + SKIN_BLEEDING_SIGNS + SPECIAL_CONDITIONS)


def evaluate(data: ClinicalData) -> RulesResult:
    conclusions: set[Conclusion] = set()
    fired_rules: list[Rule] = []
    for rule in RULES:
        if rule.condition(data, conclusions):
            conclusions.add(rule.conclusion)
            fired_rules.append(rule)

    return RulesResult(conclusions, fired_rules, _pending_findings(data, conclusions))
