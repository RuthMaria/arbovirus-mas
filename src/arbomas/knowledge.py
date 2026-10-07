"""Vocabulário do domínio compartilhado por todos os agentes: diagnósticos e achados clínicos."""

from dataclasses import dataclass, field
from enum import StrEnum


class Disease(StrEnum):
    DENGUE = "dengue"
    ZIKA = "zika"
    CHIKUNGUNYA = "chikungunya"
    INFLUENZA = "influenza"
    COVID19 = "covid19"


class Finding(StrEnum):
    # Sintomas usados pela Rede Bayesiana no diagnóstico diferencial
    FEVER = "fever"
    RASH = "rash"
    PRURITUS = "pruritus"
    CONJUNCTIVITIS = "conjunctivitis"
    RETRO_ORBITAL_PAIN = "retro_orbital_pain"
    MYALGIA = "myalgia"
    INTENSE_ARTHRALGIA = "intense_arthralgia"
    JOINT_SWELLING = "joint_swelling"
    HEADACHE = "headache"
    NAUSEA_VOMITING = "nausea_vomiting"
    LYMPHADENOPATHY = "lymphadenopathy"
    COUGH = "cough"
    CORYZA = "coryza"
    SORE_THROAT = "sore_throat"
    ANOSMIA = "anosmia"
    DYSPNEA = "dyspnea"
    # Manifestações hemorrágicas e exames
    PETECHIAE = "petechiae"
    POSITIVE_TOURNIQUET_TEST = "positive_tourniquet_test"
    LEUKOPENIA = "leukopenia"
    # Sinais de alarme da dengue
    INTENSE_ABDOMINAL_PAIN = "intense_abdominal_pain"
    PERSISTENT_VOMITING = "persistent_vomiting"
    FLUID_ACCUMULATION = "fluid_accumulation"
    POSTURAL_HYPOTENSION = "postural_hypotension"
    HEPATOMEGALY = "hepatomegaly"
    MUCOSAL_BLEEDING = "mucosal_bleeding"
    LETHARGY = "lethargy"
    RISING_HEMATOCRIT = "rising_hematocrit"
    # Sinais de gravidade
    SHOCK_SIGNS = "shock_signs"
    SEVERE_BLEEDING = "severe_bleeding"
    ORGAN_DYSFUNCTION = "organ_dysfunction"
    # Condições clínicas especiais
    PREGNANCY = "pregnancy"
    COMORBIDITY = "comorbidity"
    SOCIAL_RISK = "social_risk"


SYMPTOMS = (
    Finding.FEVER,
    Finding.RASH,
    Finding.PRURITUS,
    Finding.CONJUNCTIVITIS,
    Finding.RETRO_ORBITAL_PAIN,
    Finding.MYALGIA,
    Finding.INTENSE_ARTHRALGIA,
    Finding.JOINT_SWELLING,
    Finding.HEADACHE,
    Finding.NAUSEA_VOMITING,
    Finding.LYMPHADENOPATHY,
    Finding.COUGH,
    Finding.CORYZA,
    Finding.SORE_THROAT,
    Finding.ANOSMIA,
    Finding.DYSPNEA,
)

WARNING_SIGNS = (
    Finding.INTENSE_ABDOMINAL_PAIN,
    Finding.PERSISTENT_VOMITING,
    Finding.FLUID_ACCUMULATION,
    Finding.POSTURAL_HYPOTENSION,
    Finding.HEPATOMEGALY,
    Finding.MUCOSAL_BLEEDING,
    Finding.LETHARGY,
    Finding.RISING_HEMATOCRIT,
)

SEVERITY_SIGNS = (Finding.SHOCK_SIGNS, Finding.SEVERE_BLEEDING, Finding.ORGAN_DYSFUNCTION)

SKIN_BLEEDING_SIGNS = (Finding.PETECHIAE, Finding.POSITIVE_TOURNIQUET_TEST)

SPECIAL_CONDITIONS = (Finding.PREGNANCY, Finding.COMORBIDITY, Finding.SOCIAL_RISK)

# Descrição em português de cada achado, usada nos prompts, nas perguntas e nas explicações
FINDING_LABELS: dict[Finding, str] = {
    Finding.FEVER: "febre",
    Finding.RASH: "manchas vermelhas na pele (exantema)",
    Finding.PRURITUS: "coceira no corpo (prurido)",
    Finding.CONJUNCTIVITIS: "olhos vermelhos (conjuntivite)",
    Finding.RETRO_ORBITAL_PAIN: "dor atrás dos olhos (dor retro-orbital)",
    Finding.MYALGIA: "dor no corpo ou nos músculos (mialgia)",
    Finding.INTENSE_ARTHRALGIA: "dor forte nas juntas (artralgia intensa)",
    Finding.JOINT_SWELLING: "inchaço nas juntas (edema articular)",
    Finding.HEADACHE: "dor de cabeça (cefaleia)",
    Finding.NAUSEA_VOMITING: "enjoo ou vômito (náusea/vômito)",
    Finding.LYMPHADENOPATHY: "ínguas ou caroços no pescoço (linfonodomegalia)",
    Finding.COUGH: "tosse",
    Finding.CORYZA: "nariz escorrendo ou entupido (coriza)",
    Finding.SORE_THROAT: "dor de garganta",
    Finding.ANOSMIA: "perda do olfato (anosmia)",
    Finding.DYSPNEA: "falta de ar (dispneia)",
    Finding.PETECHIAE: "pontinhos vermelhos na pele (petéquias)",
    Finding.POSITIVE_TOURNIQUET_TEST: "prova do laço positiva",
    Finding.LEUKOPENIA: "leucopenia no hemograma",
    Finding.INTENSE_ABDOMINAL_PAIN: "dor abdominal intensa e contínua",
    Finding.PERSISTENT_VOMITING: "vômitos persistentes",
    Finding.FLUID_ACCUMULATION: "acúmulo de líquidos (ascite, derrame pleural ou pericárdico)",
    Finding.POSTURAL_HYPOTENSION: "tontura ao levantar (hipotensão postural)",
    Finding.HEPATOMEGALY: "fígado aumentado (hepatomegalia > 2 cm)",
    Finding.MUCOSAL_BLEEDING: "sangramento de mucosa (gengiva, nariz)",
    Finding.LETHARGY: "sonolência ou irritabilidade (letargia)",
    Finding.RISING_HEMATOCRIT: "aumento progressivo do hematócrito",
    Finding.SHOCK_SIGNS: "sinais de choque (pulso fraco, extremidades frias)",
    Finding.SEVERE_BLEEDING: "sangramento grave",
    Finding.ORGAN_DYSFUNCTION: "comprometimento grave de órgãos",
    Finding.PREGNANCY: "gestação",
    Finding.COMORBIDITY: "doença crônica (comorbidade)",
    Finding.SOCIAL_RISK: "risco social",
}


@dataclass(frozen=True)
class ClinicalData:
    """Dados conhecidos do caso. Achado ausente do dicionário = ainda não investigado."""

    findings: dict[Finding, bool] = field(default_factory=dict)
    fever_days: int | None = None
    age: int | None = None

    def has(self, finding: Finding) -> bool:
        return self.findings.get(finding) is True

    def unknown(self, findings: tuple[Finding, ...]) -> list[Finding]:
        return [finding for finding in findings if finding not in self.findings]
