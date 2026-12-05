"""Vocabulário comum do sistema: a "ontologia" que todos os agentes compartilham.

O QUE ESTE ARQUIVO FAZ
Define, num único lugar, os nomes que todos os agentes usam para conversar entre si: as doenças,
os achados clínicos, as condutas e a ficha do paciente. Não tem nenhuma lógica de raciocínio; é o
"dicionário" do sistema. É o primeiro arquivo a ler para entender o código.

O QUE ELE DEFINE
1. `Disease`: as cinco doenças do diagnóstico diferencial (dengue, zika, chikungunya, influenza
   e COVID-19).
2. `Finding`: todos os achados clínicos que o sistema conhece, separados em grupos conforme o
   agente que os usa:
   - `SYMPTOMS`: os 16 sintomas que diferenciam as doenças. São os nós da Rede Bayesiana e o
     vocabulário que o LLM pode extrair do relato;
   - `WARNING_SIGNS` (sinais de alarme -> grupo C), `SEVERITY_SIGNS` (sinais de gravidade ->
     grupo D), `SKIN_BLEEDING_SIGNS` e `SPECIAL_CONDITIONS` (-> grupo B): usados pelo agente de
     regras para classificar o risco da dengue;
   - `EXAM_FINDINGS`: achados de exame físico ou laboratorial, respondidos pelo examinador, e não
     pelo paciente (a interface pergunta por eles de outro jeito).
3. `Action`: o catálogo fechado de condutas que o LLM pode recomendar. Inclui de propósito condutas
   erradas (anti-inflamatório, AAS, antibiótico), para que o verificador possa detectar um erro do
   LLM. `CARE_LEVELS` ordena os níveis de cuidado, do ambulatório à UTI.
4. `ClinicalData`: a ficha do paciente, com o que se sabe do caso até o momento. É o objeto que
   passa de agente em agente.
5. `DISEASE_LABELS`, `FINDING_LABELS` e `ACTION_LABELS`: os textos em português mostrados ao
   usuário e usados nos prompts, separados dos códigos internos em inglês.

POR QUE CENTRALIZAR O VOCABULÁRIO
- O agente de regras, a Rede Bayesiana, o LLM e o verificador falam dos mesmos achados e das
  mesmas doenças, sem divergência de grafia.
- As respostas do LLM podem ser restritas a esses valores fechados (enums). Assim elas podem ser
  validadas e checadas por regras: o LLM não consegue inventar um sintoma ou uma conduta que o
  sistema não conheça.
- Os textos em português ficam separados dos identificadores internos.
"""

from dataclasses import dataclass, field
from enum import StrEnum


# Hipóteses diagnósticas consideradas no diagnóstico diferencial.
#
# São as cinco doenças febris agudas que se confundem na prática clínica brasileira: as três
# arboviroses transmitidas pelo Aedes (dengue, zika, chikungunya) e duas viroses respiratórias
# (influenza e COVID-19). `StrEnum` faz cada membro se comportar como string, o que simplifica
# a serialização em JSON e o uso como nome de nó na Rede Bayesiana.
class Disease(StrEnum):
    DENGUE = "dengue"
    ZIKA = "zika"
    CHIKUNGUNYA = "chikungunya"
    INFLUENZA = "influenza"
    COVID19 = "covid19"


# Nome legível de cada doença, usado em explicações e prompts (o valor interno "covid19" vira "COVID-19")
DISEASE_LABELS: dict[Disease, str] = {
    Disease.DENGUE: "dengue",
    Disease.ZIKA: "zika",
    Disease.CHIKUNGUNYA: "chikungunya",
    Disease.INFLUENZA: "influenza",
    Disease.COVID19: "COVID-19",
}


# Todos os achados clínicos que o sistema conhece (sintomas, sinais, exames e condições).
#
# Um "achado" é qualquer informação binária sobre o paciente (presente/ausente). Os membros
# estão agrupados por papel clínico; as tuplas definidas logo abaixo formalizam esses grupos
# para que cada agente consulte apenas o subconjunto que lhe interessa.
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


# Sintomas que diferenciam as cinco doenças: viram os nós-filho da Rede Bayesiana (naive Bayes) e
# formam o vocabulário que o entrevistador pede ao LLM para extrair do relato livre do paciente.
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

# Sangramento de pele espontâneo (petéquias) ou induzido (prova do laço): critério do grupo B.
SKIN_BLEEDING_SIGNS = (Finding.PETECHIAE, Finding.POSITIVE_TOURNIQUET_TEST)

# Sinais de alarme do protocolo de dengue do Ministério da Saúde: qualquer um deles leva o caso
# ao grupo C (internação/observação com hidratação venosa).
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

# Sinais de dengue grave: qualquer um deles leva ao grupo D (o mais crítico, com indicação de UTI).
SEVERITY_SIGNS = (Finding.SHOCK_SIGNS, Finding.SEVERE_BLEEDING, Finding.ORGAN_DYSFUNCTION)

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

# Condições que, mesmo sem sinais de alarme, elevam o risco e levam o caso de dengue ao grupo B.
SPECIAL_CONDITIONS = (Finding.PREGNANCY, Finding.COMORBIDITY, Finding.SOCIAL_RISK)

# Descrição em português de cada achado, usada nos prompts, nas perguntas e nas explicações
# (linguagem leiga primeiro e termo técnico entre parênteses, para servir tanto ao paciente quanto ao LLM)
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


# Catálogo fechado de condutas: o LLM só pode recomendar o que o verificador sabe checar.
#
# Em vez de deixar o LLM escrever condutas em texto livre (impossível de auditar), a proposta dele
# é restrita a estes valores via schema JSON. Assim o verificador neuro-simbólico consegue aplicar
# regras explícitas, por exemplo: AINEs e AAS são contraindicados em suspeita de dengue (risco de
# sangramento), antibiótico não trata virose e o nível de cuidado precisa ser compatível com o grupo
# de risco. O catálogo inclui de propósito condutas erradas, para que um erro do LLM seja detectável.
class Action(StrEnum):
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


# Descrição em português de cada conduta, usada no prompt do LLM e nas mensagens do verificador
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
# (a posição na tupla funciona como escala: o verificador e o experimento comparam índices para saber
# se a conduta proposta fica abaixo do mínimo exigido pelo grupo de risco)
CARE_LEVELS = (Action.OUTPATIENT_FOLLOWUP, Action.OBSERVATION, Action.HOSPITAL_ADMISSION, Action.ICU_TRANSFER)


# Ficha clínica do paciente: tudo o que o sistema sabe sobre o caso até o momento.
#
# É o objeto que todos os agentes leem. O Entrevistador preenche a ficha a partir do relato, a
# anamnese a completa a cada resposta, a Rede Bayesiana calcula as probabilidades com base nela e
# as regras do protocolo classificam o risco a partir dela.
#
# Cada achado pode estar em um de três estados, e não só dois:
#   {FEVER: True}     -> o paciente TEM febre
#   {COUGH: False}    -> o paciente NÃO TEM tosse (foi perguntado e ele negou)
#   RASH fora da ficha -> NINGUÉM PERGUNTOU ainda (desconhecido)
# Separar "não tem" de "não sei" é o que faz a anamnese funcionar: o sistema só pergunta pelo que
# é desconhecido, e a Rede Bayesiana só usa como evidência o que foi de fato respondido ("não tem
# tosse" afasta influenza; "não sei" não muda nada).
#
# `frozen=True` impede alterar a ficha depois de criada: cada resposta nova gera uma ficha nova.
# Assim nenhum agente modifica sem querer os dados que outro está lendo, e o relato original
# continua guardado separado do caso completo.
@dataclass(frozen=True)
class ClinicalData:
    # Achado -> presente (True) ou ausente (False); achado fora do dicionário = ainda não investigado
    findings: dict[Finding, bool] = field(default_factory=dict)
    # Dias desde o início da febre (None = não informado); o protocolo usa esse prazo na suspeita de dengue
    fever_days: int | None = None
    # Idade em anos (None = não informada); menores de 2 e maiores de 65 anos são condição especial (grupo B)
    age: int | None = None

    def has(self, finding: Finding) -> bool:
        """Verdadeiro só se o achado foi confirmado; desconhecido conta como "não tem" (`is True`)."""
        return self.findings.get(finding) is True

    def unknown(self, findings: tuple[Finding, ...]) -> list[Finding]:
        """Achados do grupo ainda não investigados, na ordem dada: candidatos às próximas perguntas."""
        return [finding for finding in findings if finding not in self.findings]
