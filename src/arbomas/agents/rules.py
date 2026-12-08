"""Agente de regras: o paradigma simbólico do sistema.

O QUE ESTE ARQUIVO FAZ
Transforma o fluxograma do protocolo de manejo da dengue do Ministério da Saúde em 10 regras
"SE condição ENTÃO conclusão". A partir da ficha do paciente (`ClinicalData`), responde a três
perguntas:
1. Este caso é suspeito de dengue?
2. Se for, em qual grupo de risco ele está (A, B, C ou D)?
3. O que o protocolo exige fazer e o que ele proíbe?

COMO FUNCIONA (`evaluate`)
As regras são testadas uma única vez, na ordem da lista `RULES`. Quando a condição de uma regra é
verdadeira, a conclusão dela é anotada e a regra entra no rastro (que serve de explicação). As
regras seguintes podem usar as conclusões anotadas pelas anteriores. Por isso a ordem importa, e
por isso uma única passada basta. As regras estão em duas camadas:

- Camada 1 (R1 a R5), que olha os sintomas e deriva fatos intermediários:
    R1  febre há até 7 dias + ao menos 2 manifestações compatíveis -> suspeita de dengue
    R2  choque, sangramento grave ou falência de órgão             -> sinal de gravidade
    R3  algum sinal de alarme                                       -> sinal de alarme
    R4  gestante, < 2 anos, > 65 anos, comorbidade ou risco social -> condição especial
    R5  petéquias ou prova do laço positiva                         -> sangramento de pele
- Camada 2 (R6 a R10), que olha só as conclusões da camada 1, classifica o risco e aplica as
  contraindicações:
    R6  suspeita + gravidade                                        -> grupo D
    R7  suspeita + alarme (e não é D)                               -> grupo C
    R8  suspeita + condição especial ou sangramento (e não é C/D)   -> grupo B
    R9  suspeita sem nenhum dos anteriores                          -> grupo A
    R10 qualquer suspeita de dengue                                 -> anti-inflamatório e AAS proibidos
Como os grupos são testados do mais grave para o menos grave, e cada um exclui os anteriores, o
caso cai em exatamente um grupo, como no fluxograma do protocolo.

O QUE ELE DEVOLVE (`RulesResult`)
- as conclusões (ex.: suspeita de dengue, sinal de alarme, grupo C);
- as regras que dispararam, que formam a explicação; as da camada 1 informam os achados que as
  fizeram disparar (ex.: "R3 disparou por: vômitos persistentes");
- as pendências: achados que o protocolo ainda precisa conhecer para fechar a classificação. A
  anamnese pergunta por eles antes de qualquer outra coisa.

QUEM MAIS USA ESTE ARQUIVO
- anamnesis.py: usa as pendências e `missing_suspicion_findings` para escolher perguntas;
- agents/neurosymbolic.py: põe `PROTOCOL_TEXT` no prompt do LLM; o verificador usa `RULES` para
  checar a regra citada (V5), `CONTRAINDICATED_ACTIONS` e `DENGUE_PLAUSIBLE` para barrar condutas
  proibidas e `REQUIRED_ACTIONS` para checar o nível de cuidado mínimo do grupo;
- coordinator.py: usa `evaluate`, `risk_group`, `DENGUE_PLAUSIBLE`, `CONTRAINDICATED_ACTIONS` e
  `REQUIRED_ACTIONS` para decidir o manejo e completar as condutas que o LLM esqueceu;
- experiment.py: usa `evaluate` nas configurações com regras, `PROTOCOL_TEXT` no prompt da
  configuração só LLM e `REQUIRED_ACTIONS` e `RISK_GROUPS` nas métricas;
- cases.py: usa `Conclusion` para declarar o grupo esperado de cada perfil.

POR QUE REGRAS, E NÃO APRENDIZADO DE MÁQUINA
O protocolo é conhecimento oficial, público e estável. Regras explícitas reproduzem o fluxograma
com fidelidade, sempre dão a mesma resposta para o mesmo caso e geram uma explicação verificável,
sem depender de dados de treinamento. É este agente que garante a segurança do sistema: no
experimento, o sistema completo não classificou nenhum dos 25 casos de dengue em um grupo de risco
menor que o correto, e sem as regras os 25 ficaram sem grupo.

FONTE DO PROTOCOLO
Brasil. Ministério da Saúde. Dengue: diagnóstico e manejo clínico – adulto e criança. 6ª ed.
Brasília: Ministério da Saúde, 2024. Critério de caso suspeito, sinais de alarme e de gravidade,
condições especiais, grupos de risco A a D com as condutas de cada um e a contraindicação de AINEs
e AAS. As regras são uma versão simplificada do fluxograma, para fins educacionais.

Conteúdo educacional baseado em casos fictícios: não usar para decisões clínicas reais.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from arbomas.knowledge import (
    FINDING_LABELS,
    SEVERITY_SIGNS,
    SKIN_BLEEDING_SIGNS,
    SPECIAL_CONDITIONS,
    WARNING_SIGNS,
    Action,
    ClinicalData,
    Finding,
)

# Parâmetros numéricos do protocolo, nomeados para não aparecerem como "números mágicos":
# febre há até 7 dias e ao menos 2 manifestações compatíveis definem o caso suspeito;
# idades extremas (menor de 2 anos ou maior de 65) são condição especial.
MAX_DENGUE_FEVER_DAYS = 7
MIN_SUSPICION_CRITERIA = 2
INFANT_MAX_AGE = 2
ELDERLY_MIN_AGE = 65
# Probabilidade (Rede Bayesiana) a partir da qual a dengue é tratada como possível por segurança:
# a suspeita precisa ser verificada e as contraindicações da dengue passam a valer
DENGUE_PLAUSIBLE = 0.2


class Conclusion(StrEnum):
    """Fatos que as regras podem derivar; o conjunto delas é a "memória de trabalho" do agente."""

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
    """Regra de produção "SE condição ENTÃO conclusão".

    `condition` recebe o caso e as conclusões já derivadas; `name` e `description` existem para a
    explicação (rastro de regras disparadas) mostrada ao usuário.
    """

    name: str
    description: str
    condition: Callable[[ClinicalData, set[Conclusion]], bool]
    conclusion: Conclusion
    # Achados do caso que fizeram a regra disparar, para o rastro dizer o motivo concreto
    # (ex.: qual sinal de alarme). Só as regras da camada 1 têm: as da camada 2 disparam por
    # conclusões de outras regras, que já aparecem no rastro.
    evidence: Callable[[ClinicalData], list[str]] | None = None

    @property
    def code(self) -> str:
        """Código curto da regra ("R7-grupo-C" → "R7"), citado pelo LLM como fonte da conduta."""
        return self.name.split("-")[0]


@dataclass(frozen=True)
class RulesResult:
    """Saída do agente de regras: conclusões, rastro de regras disparadas e pendências."""

    conclusions: set[Conclusion]
    fired_rules: list[Rule]
    # Achados que o protocolo exige investigar antes de a classificação ser definitiva
    pending_findings: list[Finding]


def _any(data: ClinicalData, findings: tuple[Finding, ...]) -> bool:
    """Verdadeiro se ao menos um dos achados está confirmado como presente no caso."""
    return any(data.has(finding) for finding in findings)


# Manifestações que, junto com a febre, definem caso suspeito; cada grupo conta um critério
# (ex.: mialgia e artralgia são um critério só, assim como cefaleia e dor retro-orbital, para que
# sintomas parecidos não contem duas vezes).
SUSPICION_CRITERIA: tuple[tuple[Finding, ...], ...] = (
    (Finding.NAUSEA_VOMITING,),
    (Finding.RASH,),
    (Finding.MYALGIA, Finding.INTENSE_ARTHRALGIA),
    (Finding.HEADACHE, Finding.RETRO_ORBITAL_PAIN),
    SKIN_BLEEDING_SIGNS,
    (Finding.LEUKOPENIA,),
)


def _dengue_suspicion_criteria(data: ClinicalData) -> int:
    """Quantos grupos de SUSPICION_CRITERIA têm ao menos um achado presente."""
    return sum(_any(data, group) for group in SUSPICION_CRITERIA)


def _fever_in_window(data: ClinicalData) -> bool:
    """Febre dentro da janela de até 7 dias.

    Duração desconhecida é aceita (benefício da dúvida): por segurança, não se descarta a suspeita
    de dengue só porque o paciente não informou há quantos dias tem febre.
    """
    return data.fever_days is None or data.fever_days <= MAX_DENGUE_FEVER_DAYS


def missing_suspicion_findings(data: ClinicalData) -> list[Finding]:
    """Achados ainda não investigados que podem confirmar a suspeita de dengue.

    Vazio quando a suspeita já está descartada pela febre (ausente ou fora da janela).

    Usado pela anamnese quando a Rede Bayesiana acha a dengue plausível, mas o relato não trouxe
    critérios suficientes: a febre vem primeiro (sem ela não há suspeita) e, depois, os achados
    desconhecidos dos critérios que ainda não foram satisfeitos.
    """
    if data.findings.get(Finding.FEVER) is False or not _fever_in_window(data):
        return []
    # Critérios já satisfeitos são pulados: perguntar outro achado do mesmo grupo não somaria nada.
    criteria = [
        finding for group in SUSPICION_CRITERIA if not _any(data, group) for finding in data.unknown(group)
    ]
    return data.unknown((Finding.FEVER,)) + criteria


def _is_suspected_dengue(data: ClinicalData, _: set[Conclusion]) -> bool:
    """Condição da R1: febre presente, dentro da janela, e ao menos 2 critérios de suspeita."""
    return (
        data.has(Finding.FEVER)
        and _fever_in_window(data)
        and _dengue_suspicion_criteria(data) >= MIN_SUSPICION_CRITERIA
    )


def _age_at_risk(data: ClinicalData) -> bool:
    """Idade extrema (menor de 2 ou maior de 65 anos), quando informada."""
    return data.age is not None and (data.age < INFANT_MAX_AGE or data.age > ELDERLY_MIN_AGE)


def _has_special_condition(data: ClinicalData, _: set[Conclusion]) -> bool:
    """Condição da R4: idade extrema (se informada) ou gestação, comorbidade ou risco social."""
    return _age_at_risk(data) or _any(data, SPECIAL_CONDITIONS)


# --- Evidências: os achados que fizeram cada regra da camada 1 disparar, em texto para o rastro ---


def _present_labels(data: ClinicalData, findings: tuple[Finding, ...]) -> list[str]:
    """Rótulos dos achados confirmados como presentes, na ordem da lista."""
    return [FINDING_LABELS[finding] for finding in findings if data.has(finding)]


def _suspicion_evidence(data: ClinicalData) -> list[str]:
    """R1: a febre (com a duração, se informada) e os critérios de suspeita presentes."""
    fever = f"febre há {data.fever_days} dia(s)" if data.fever_days is not None else "febre"
    return [fever, *(label for group in SUSPICION_CRITERIA for label in _present_labels(data, group))]


def _special_condition_evidence(data: ClinicalData) -> list[str]:
    """R4: a idade, quando é ela que conta, e as demais condições especiais presentes."""
    age = [f"idade de {data.age} anos"] if _age_at_risk(data) else []
    return age + _present_labels(data, SPECIAL_CONDITIONS)


# Base de regras. A ORDEM importa: as regras de grupo (R6 a R9) dependem das conclusões de R1 a R5
# e cada grupo testa se um grupo mais grave já foi atribuído. Nas lambdas, `_` é o argumento
# ignorado e `c` é o conjunto de conclusões derivadas até aquele ponto.
RULES: list[Rule] = [
    # Camada 1: fatos intermediários derivados diretamente dos achados do caso.
    Rule(
        "R1-suspeita-dengue",
        "Febre há até 7 dias com pelo menos 2 manifestações compatíveis define caso suspeito de dengue.",
        _is_suspected_dengue,
        Conclusion.SUSPECTED_DENGUE,
        _suspicion_evidence,
    ),
    Rule(
        "R2-sinal-gravidade",
        "Choque, sangramento grave ou disfunção grave de órgão são sinais de dengue grave.",
        lambda data, _: _any(data, SEVERITY_SIGNS),
        Conclusion.SEVERITY_SIGN,
        lambda data: _present_labels(data, SEVERITY_SIGNS),
    ),
    Rule(
        "R3-sinal-alarme",
        "Presença de ao menos um sinal de alarme da dengue.",
        lambda data, _: _any(data, WARNING_SIGNS),
        Conclusion.WARNING_SIGN,
        lambda data: _present_labels(data, WARNING_SIGNS),
    ),
    Rule(
        "R4-condicao-especial",
        "Gestante, menor de 2 anos, maior de 65 anos, comorbidade ou risco social.",
        _has_special_condition,
        Conclusion.SPECIAL_CONDITION,
        _special_condition_evidence,
    ),
    Rule(
        "R5-sangramento-pele",
        "Petéquias ou prova do laço positiva indicam sangramento de pele.",
        lambda data, _: _any(data, SKIN_BLEEDING_SIGNS),
        Conclusion.SKIN_BLEEDING,
        lambda data: _present_labels(data, SKIN_BLEEDING_SIGNS),
    ),
    # Camada 2: estadiamento de risco, do grupo mais grave (D) ao menos grave (A). Todas exigem
    # suspeita de dengue: sem ela o protocolo de manejo da dengue não se aplica.
    Rule(
        "R6-grupo-D",
        "Suspeita de dengue com sinal de gravidade: classificação no grupo D.",
        # `<=` entre conjuntos é "está contido em": as duas conclusões precisam ter sido derivadas.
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
        # `&` é a interseção de conjuntos: vazia (falsa) quando nenhum dos itens foi derivado.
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
    # Regra de segurança medicamentosa, válida para qualquer grupo com suspeita de dengue.
    Rule(
        "R10-contraindicacao-aine",
        "Na suspeita de dengue, AINEs e ácido acetilsalicílico são contraindicados (risco de sangramento).",
        lambda _, c: Conclusion.SUSPECTED_DENGUE in c,
        Conclusion.NSAID_CONTRAINDICATED,
    ),
]

# Texto de conduta do protocolo para cada conclusão acionável, exibido ao usuário na explicação.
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

# O protocolo em texto, entregue ao LLM para ele justificar as condutas: cada regra com seu código e,
# quando a conclusão é acionável, a conduta correspondente. É gerado das próprias regras, para que o
# LLM leia exatamente o protocolo que o agente de regras aplica.
PROTOCOL_TEXT = "\n".join(
    f"- {rule.code}: {rule.description}"
    + (f" Conduta: {RECOMMENDATIONS[rule.conclusion]}" if rule.conclusion in RECOMMENDATIONS else "")
    for rule in RULES
)

# Os quatro grupos de risco; as regras garantem que no máximo um deles é derivado por caso.
RISK_GROUPS = (Conclusion.GROUP_A, Conclusion.GROUP_B, Conclusion.GROUP_C, Conclusion.GROUP_D)

# Condutas do catálogo que o protocolo exige em cada grupo; a última é o nível de cuidado mínimo
# (usado pelo verificador neuro-simbólico na checagem V4 e na detecção de condutas omitidas)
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

# Ações do catálogo proibidas por cada conclusão (checagem V1 do verificador neuro-simbólico).
CONTRAINDICATED_ACTIONS: dict[Conclusion, tuple[Action, ...]] = {
    Conclusion.NSAID_CONTRAINDICATED: (Action.NSAID, Action.ASPIRIN),
}


def risk_group(conclusions: set[Conclusion]) -> Conclusion | None:
    """Grupo de risco derivado (A, B, C ou D), ou None quando não há suspeita de dengue."""
    return next((group for group in RISK_GROUPS if group in conclusions), None)


def _pending_findings(data: ClinicalData, conclusions: set[Conclusion]) -> list[Finding]:
    """Achados que o protocolo exige conhecer para fechar a classificação de risco.

    Gravidade e alarme decidem os grupos D e C; enquanto o caso estiver no grupo A,
    sangramento de pele e condições especiais ainda podem colocá-lo no grupo B.

    Sem suspeita de dengue o protocolo não se aplica; no grupo D a classificação já é a mais grave
    e nada pode mudá-la. A ordem da lista (gravidade, alarme, pele, condições especiais) é a ordem
    em que a anamnese pergunta, priorizando o que pode agravar a classificação.
    """
    if Conclusion.SUSPECTED_DENGUE not in conclusions or Conclusion.GROUP_D in conclusions:
        return []
    # No grupo C, só um sinal de gravidade ainda mudaria a classificação (para D).
    if Conclusion.GROUP_C in conclusions:
        return data.unknown(SEVERITY_SIGNS)
    # No grupo B, pele e condições especiais não mudam mais nada; só gravidade e alarme agravam.
    if Conclusion.GROUP_B in conclusions:
        return data.unknown(SEVERITY_SIGNS + WARNING_SIGNS)
    return data.unknown(SEVERITY_SIGNS + WARNING_SIGNS + SKIN_BLEEDING_SIGNS + SPECIAL_CONDITIONS)


def evaluate(data: ClinicalData) -> RulesResult:
    """Motor de inferência por encadeamento para frente (forward chaining) em uma única passada.

    Cada regra é testada uma vez, na ordem de RULES; quando a condição é verdadeira, a conclusão
    entra no conjunto e a regra entra no rastro. Uma passada basta porque a ordem das regras já
    respeita as dependências entre conclusões (estratificação), então não é preciso iterar até
    um ponto fixo. O resultado é determinístico: o mesmo caso sempre gera as mesmas conclusões.
    """
    conclusions: set[Conclusion] = set()
    fired_rules: list[Rule] = []
    for rule in RULES:
        if rule.condition(data, conclusions):
            conclusions.add(rule.conclusion)
            fired_rules.append(rule)

    return RulesResult(conclusions, fired_rules, _pending_findings(data, conclusions))
