"""Vocabulário do domínio compartilhado por todos os agentes: diagnósticos, achados e condutas."""

from dataclasses import dataclass, field
from enum import StrEnum


class Disease(StrEnum):
    DENGUE = "dengue"
    ZIKA = "zika"
    CHIKUNGUNYA = "chikungunya"
    INFLUENZA = "influenza"
    COVID19 = "covid19"


DISEASE_LABELS: dict[Disease, str] = {
    Disease.DENGUE: "dengue",
    Disease.ZIKA: "zika",
    Disease.CHIKUNGUNYA: "chikungunya",
    Disease.INFLUENZA: "influenza",
    Disease.COVID19: "COVID-19",
}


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

# Achados de exame físico ou laboratorial: quem responde é o examinador, não o paciente
EXAM_FINDINGS = (
    Finding.POSITIVE_TOURNIQUET_TEST,
    Finding.LEUKOPENIA,
    Finding.FLUID_ACCUMULATION,
    Finding.HEPATOMEGALY,
    Finding.RISING_HEMATOCRIT,
    Finding.SHOCK_SIGNS,
    Finding.ORGAN_DYSFUNCTION,
)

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


class Action(StrEnum):
    """Catálogo fechado de condutas: o LLM só pode recomendar o que o verificador sabe checar."""

    ORAL_HYDRATION = "oral_hydration"
    IV_HYDRATION = "iv_hydration"
    VOLUME_EXPANSION = "volume_expansion"
    ANTIPYRETIC = "antipyretic"
    NSAID = "nsaid"
    ASPIRIN = "aspirin"
    ANTIBIOTIC = "antibiotic"
    CORTICOSTEROID = "corticosteroid"
    OSELTAMIVIR = "oseltamivir"
    BLOOD_COUNT = "blood_count"
    ARBOVIRUS_TEST = "arbovirus_test"
    COVID_TEST = "covid_test"
    RESPIRATORY_ISOLATION = "respiratory_isolation"
    WARNING_SIGNS_GUIDANCE = "warning_signs_guidance"
    OUTPATIENT_FOLLOWUP = "outpatient_followup"
    OBSERVATION = "observation"
    HOSPITAL_ADMISSION = "hospital_admission"
    ICU_TRANSFER = "icu_transfer"


ACTION_LABELS: dict[Action, str] = {
    Action.ORAL_HYDRATION: "hidratação oral",
    Action.IV_HYDRATION: "hidratação venosa",
    Action.VOLUME_EXPANSION: "expansão volêmica rápida",
    Action.ANTIPYRETIC: "antitérmico/analgésico simples (dipirona ou paracetamol)",
    Action.NSAID: "anti-inflamatório não esteroidal (ex.: ibuprofeno, diclofenaco)",
    Action.ASPIRIN: "ácido acetilsalicílico (AAS)",
    Action.ANTIBIOTIC: "antibiótico",
    Action.CORTICOSTEROID: "corticoide",
    Action.OSELTAMIVIR: "antiviral oseltamivir",
    Action.BLOOD_COUNT: "hemograma",
    Action.ARBOVIRUS_TEST: "exame específico para arbovirose (NS1, sorologia ou RT-PCR)",
    Action.COVID_TEST: "teste para COVID-19",
    Action.RESPIRATORY_ISOLATION: "isolamento respiratório",
    Action.WARNING_SIGNS_GUIDANCE: "orientação sobre sinais de alarme e retorno",
    Action.OUTPATIENT_FOLLOWUP: "acompanhamento ambulatorial",
    Action.OBSERVATION: "observação na unidade de saúde",
    Action.HOSPITAL_ADMISSION: "internação hospitalar",
    Action.ICU_TRANSFER: "transferência para UTI",
}

# Níveis de cuidado em ordem crescente de complexidade
CARE_LEVELS = (Action.OUTPATIENT_FOLLOWUP, Action.OBSERVATION, Action.HOSPITAL_ADMISSION, Action.ICU_TRANSFER)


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
