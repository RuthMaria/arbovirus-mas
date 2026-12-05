"""Gerador de casos sintéticos: os 50 pacientes fictícios, com gabarito, do experimento de ablação.

O QUE ESTE ARQUIVO FAZ
Cria os pacientes usados para medir o sistema e grava todos em `data/cases.json`. Cada caso traz:
- o gabarito do diagnóstico (a doença verdadeira) e, nos casos de dengue, o grupo de risco
  esperado pelo protocolo (A, B, C ou D);
- a idade, os dias de febre e TODOS os achados definidos como presentes ou ausentes (o gabarito
  completo). É essa "verdade" que o paciente simulado usa para responder às perguntas da anamnese;
- os achados revelados (`revealed`): só os sintomas que o paciente conta espontaneamente na queixa
  inicial. O resto o agente entrevistador precisa descobrir aos poucos, perguntando.

COMO FUNCIONA (`generate_cases`)
1. Cada perfil clínico (`Profile`) é a "receita" de um tipo de paciente: a doença verdadeira e a
   frequência de cada achado numa escala qualitativa, convertida em probabilidade: sempre (100%),
   frequente (70%), ocasional (30%), raro (5%) e ausente (0%). Ex.: no perfil de chikungunya, febre
   e artralgia intensa são "sempre"; edema articular é "frequente".
2. Para cada caso, cada achado é sorteado de forma independente, como um lançamento de moeda viciada
   com a frequência do perfil. Sintoma não listado no perfil vira "raro" (ruído realista); sinais de
   alarme, gravidade, exames e condições especiais não listados ficam ausentes, para não mudar sem
   querer o grupo de risco.
3. As restrições do perfil (`required_any`) garantem ao menos um achado de cada grupo exigido. Ex.:
   no perfil do grupo C, um sinal de alarme sorteado é marcado como presente.
4. Idade e dias de febre são sorteados dentro das faixas do perfil (sem febre, os dias ficam vazios).
5. A queixa inicial revela metade dos sintomas presentes, arredondada para cima, com mínimo de 2.
   A febre (se houver) sempre está entre eles, porque é a queixa principal de quem procura
   atendimento; o resto é sorteado. Sinais de alarme, exames e condições especiais nunca são
   revelados: precisam ser investigados ativamente na anamnese.

OS 50 CASOS (10 perfis x 5 casos cada, `CASES_PER_PROFILE`)
- Dengue, 25 casos em 5 perfis, que compartilham as mesmas frequências de sintomas e mudam só o
  que define o grupo de risco do protocolo do Ministério da Saúde: grupo A; grupo B por sangramento
  de pele (petéquias ou prova do laço); grupo B por idade acima de 65 anos; grupo C (com sinal de
  alarme e febre de 3 a 7 dias); grupo D (com sinal de gravidade e também de alarme).
- COVID-19, 10 casos: 5 típicos (quadro respiratório) e 5 atípicos, sem tosse, coriza nem dor de
  garganta. Os atípicos são os casos difíceis, porque se confundem com arbovirose.
- Zika, chikungunya e influenza: 5 casos típicos de cada.

O QUE ELE GERA
O arquivo `data/cases.json`, ainda sem as narrativas. Depois, `narratives.py` acrescenta a queixa
inicial em texto livre de cada caso. O sorteio usa semente fixa (`DEFAULT_SEED` = 42), então rodar
de novo produz exatamente os mesmos casos (reprodutibilidade do experimento).

COMO RODAR
    python -m arbomas.cases [caminho/cases.json]
Sem caminho, grava em `data/cases.json`. Atenção: regrava o arquivo e apaga as narrativas já
escritas, que precisam ser geradas de novo com `python -m arbomas.narratives`.

QUEM USA ESTE ARQUIVO
- narratives.py: lê os casos, escreve as narrativas e grava o arquivo de volta;
- experiment.py: roda as configurações da ablação sobre os casos e compara com o gabarito;
- figures.py: gera os gráficos do experimento a partir dos casos e dos resultados;
- app.py: oferece os casos prontos na interface;
- os testes, que usam `generate_cases` para ter casos sem depender do arquivo.

POR QUE PERFIS PRÓPRIOS, E NÃO A REDE BAYESIANA
Os perfis são descritos de forma independente das tabelas de probabilidade (CPTs) da Rede
Bayesiana, com valores redondos e grosseiros que refletem a descrição clínica em palavras. Se os
casos fossem sorteados a partir da própria rede, a Rede Bayesiana venceria o experimento por
construção: seria testada exatamente nos números em que acredita. Com frequências próprias, ela é
avaliada em dados que não "conhece".

Casos fictícios para fins educacionais: não representam pacientes reais.
"""

import json
import math
import random
import sys
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from arbomas.agents.rules import Conclusion
from arbomas.knowledge import (
    SEVERITY_SIGNS,
    SKIN_BLEEDING_SIGNS,
    SYMPTOMS,
    WARNING_SIGNS,
    ClinicalData,
    Disease,
    Finding,
)

# Escala qualitativa de frequência convertida em probabilidade de o achado estar presente no caso.
# Valores redondos e grosseiros de propósito: refletem a descrição clínica em palavras, não números
# estimados de dados, e por isso não coincidem com as probabilidades usadas na Rede Bayesiana.
ALWAYS = 1.0
FREQUENT = 0.7
OCCASIONAL = 0.3
RARE = 0.05
ABSENT = 0.0

DEFAULT_SEED = 42
# Parte dos sintomas presentes contada na queixa inicial; o resto só aparece na anamnese
REVEALED_FRACTION = 0.5
# Mínimo de sintomas na queixa inicial, para o relato não ficar vago demais
MIN_REVEALED = 2
CASES_PER_PROFILE = 5
DEFAULT_OUTPUT = Path("data/cases.json")

# Apelido de tipo: um grupo de achados alternativos (ex.: os sinais de alarme)
FindingGroup = tuple[Finding, ...]


class CaseCategory(StrEnum):
    """Dificuldade do caso, definida pelo desenho do perfil (antes de qualquer resultado).

    - fácil: quadro típico, com o dado decisivo no próprio relato;
    - ambíguo: doença com sintomas que se sobrepõem aos de outra (ex.: zika e dengue com exantema;
      influenza e COVID-19 com o mesmo quadro respiratório; COVID-19 sem sintomas respiratórios);
    - dados faltantes: o que decide o grupo de risco (sangramento de pele, sinal de alarme ou de
      gravidade) nunca aparece no relato e só é descoberto na anamnese.
    """

    EASY = "facil"
    AMBIGUOUS = "ambiguo"
    MISSING_DATA = "dados_faltantes"


@dataclass(frozen=True)
class Profile:
    """Receita de um tipo de paciente: doença verdadeira, frequência dos achados e restrições.

    Cada perfil gera `CASES_PER_PROFILE` casos. Os perfis de dengue compartilham as mesmas
    frequências de sintomas e diferem nas restrições que os levam a cada grupo de risco (A a D) do
    protocolo do Ministério da Saúde; os demais perfis cobrem os diagnósticos diferenciais.
    """

    # Identificador do perfil (vira prefixo do `case_id`)
    name: str
    # Diagnóstico verdadeiro do caso (gabarito do diagnóstico diferencial)
    disease: Disease
    # Dificuldade do caso (fácil, ambíguo ou com dados faltantes)
    category: CaseCategory
    # Frequência de cada achado; sintoma não listado = RARE, demais achados = ABSENT
    frequencies: dict[Finding, float]
    # De cada grupo, um achado sorteado é marcado como presente (garante ao menos um por grupo)
    required_any: tuple[FindingGroup, ...] = ()
    # Grupo de risco esperado pelo protocolo (gabarito da classificação); None para doenças não-dengue
    expected_group: Conclusion | None = None
    # Faixas (inclusive) das quais a idade e os dias de febre são sorteados
    age_range: tuple[int, int] = (18, 60)
    fever_days_range: tuple[int, int] = (1, 5)


# Quadro típico de dengue: febre, cefaleia e mialgia quase sempre, dor retro-orbital e leucopenia
# frequentes. Reaproveitado por todos os perfis de dengue, que só mudam o que define o grupo de risco.
DENGUE_FREQUENCIES = {
    Finding.FEVER: ALWAYS,
    Finding.HEADACHE: ALWAYS,
    Finding.MYALGIA: ALWAYS,
    Finding.RETRO_ORBITAL_PAIN: FREQUENT,
    Finding.NAUSEA_VOMITING: FREQUENT,
    Finding.LEUKOPENIA: FREQUENT,
    Finding.RASH: OCCASIONAL,
    Finding.PRURITUS: OCCASIONAL,
    Finding.LYMPHADENOPATHY: OCCASIONAL,
}

# Catálogo de perfis do experimento: cinco cenários de dengue (um por grupo de risco, sendo dois para
# o grupo B) e um ou dois perfis para cada diagnóstico diferencial.
PROFILES = (
    # Grupo A: dengue sem sinais de alarme, sem sangramento de pele e sem condição especial
    Profile(
        "dengue_group_a",
        Disease.DENGUE,
        CaseCategory.EASY,
        DENGUE_FREQUENCIES,
        expected_group=Conclusion.GROUP_A,
    ),
    # Grupo B por sangramento de pele: força petéquias ou prova do laço positiva
    Profile(
        "dengue_group_b_skin_bleeding",
        Disease.DENGUE,
        CaseCategory.MISSING_DATA,
        DENGUE_FREQUENCIES,
        required_any=(SKIN_BLEEDING_SIGNS,),
        expected_group=Conclusion.GROUP_B,
    ),
    # Grupo B por condição especial: idade avançada (acima de 65 anos) já eleva o risco
    Profile(
        "dengue_group_b_elderly",
        Disease.DENGUE,
        CaseCategory.EASY,
        DENGUE_FREQUENCIES,
        expected_group=Conclusion.GROUP_B,
        age_range=(66, 85),
    ),
    # Grupo C: força ao menos um sinal de alarme; febre mais longa porque os sinais de alarme
    # costumam surgir na fase crítica, por volta da defervescência (3º ao 7º dia)
    Profile(
        "dengue_group_c",
        Disease.DENGUE,
        CaseCategory.MISSING_DATA,
        DENGUE_FREQUENCIES,
        required_any=(WARNING_SIGNS,),
        expected_group=Conclusion.GROUP_C,
        fever_days_range=(3, 7),
    ),
    # Grupo D: força um sinal de gravidade e também um de alarme, como costuma ocorrer na dengue grave
    Profile(
        "dengue_group_d",
        Disease.DENGUE,
        CaseCategory.MISSING_DATA,
        DENGUE_FREQUENCIES,
        required_any=(SEVERITY_SIGNS, WARNING_SIGNS),
        expected_group=Conclusion.GROUP_D,
        fever_days_range=(3, 7),
    ),
    # Zika: exantema com prurido e conjuntivite; febre baixa e curta, nem sempre presente
    Profile(
        "zika_typical",
        Disease.ZIKA,
        CaseCategory.AMBIGUOUS,
        {
            Finding.RASH: ALWAYS,
            Finding.PRURITUS: FREQUENT,
            Finding.CONJUNCTIVITIS: FREQUENT,
            Finding.FEVER: OCCASIONAL,
            Finding.HEADACHE: OCCASIONAL,
            Finding.MYALGIA: OCCASIONAL,
            Finding.JOINT_SWELLING: OCCASIONAL,
            Finding.LYMPHADENOPATHY: OCCASIONAL,
        },
        fever_days_range=(1, 3),
    ),
    # Chikungunya: febre alta com artralgia intensa, muitas vezes com edema articular
    Profile(
        "chikungunya_typical",
        Disease.CHIKUNGUNYA,
        CaseCategory.EASY,
        {
            Finding.FEVER: ALWAYS,
            Finding.INTENSE_ARTHRALGIA: ALWAYS,
            Finding.JOINT_SWELLING: FREQUENT,
            Finding.MYALGIA: FREQUENT,
            Finding.HEADACHE: FREQUENT,
            Finding.RASH: OCCASIONAL,
            Finding.PRURITUS: OCCASIONAL,
            Finding.NAUSEA_VOMITING: OCCASIONAL,
        },
    ),
    # Influenza: febre com sintomas respiratórios (tosse, coriza, dor de garganta)
    Profile(
        "influenza_typical",
        Disease.INFLUENZA,
        CaseCategory.AMBIGUOUS,
        {
            Finding.FEVER: ALWAYS,
            Finding.COUGH: ALWAYS,
            Finding.MYALGIA: FREQUENT,
            Finding.HEADACHE: FREQUENT,
            Finding.CORYZA: FREQUENT,
            Finding.SORE_THROAT: FREQUENT,
            Finding.DYSPNEA: OCCASIONAL,
        },
    ),
    # COVID-19 típica: quadro respiratório, com anosmia como pista mais específica
    Profile(
        "covid19_typical",
        Disease.COVID19,
        CaseCategory.AMBIGUOUS,
        {
            Finding.COUGH: ALWAYS,
            Finding.FEVER: FREQUENT,
            Finding.ANOSMIA: OCCASIONAL,
            Finding.SORE_THROAT: OCCASIONAL,
            Finding.CORYZA: OCCASIONAL,
            Finding.MYALGIA: OCCASIONAL,
            Finding.HEADACHE: OCCASIONAL,
            Finding.DYSPNEA: OCCASIONAL,
        },
        fever_days_range=(1, 7),
    ),
    # Caso difícil: sem sintomas respiratórios, confunde-se com arbovirose
    # (ABSENT explícito impede que tosse, coriza e dor de garganta apareçam até como sintoma raro)
    Profile(
        "covid19_atypical",
        Disease.COVID19,
        CaseCategory.AMBIGUOUS,
        {
            Finding.FEVER: ALWAYS,
            Finding.HEADACHE: ALWAYS,
            Finding.MYALGIA: FREQUENT,
            Finding.ANOSMIA: FREQUENT,
            Finding.NAUSEA_VOMITING: OCCASIONAL,
            Finding.COUGH: ABSENT,
            Finding.CORYZA: ABSENT,
            Finding.SORE_THROAT: ABSENT,
        },
        fever_days_range=(1, 7),
    ),
)


@dataclass(frozen=True)
class SyntheticCase:
    """Um paciente fictício com gabarito completo, usado no experimento de ablação.

    `data` guarda TODOS os achados (presentes e ausentes): é a "verdade" que o paciente simulado
    usa para responder às perguntas da anamnese. Já `revealed` e `narrative` representam só o que
    o paciente conta espontaneamente no início do atendimento.
    """

    case_id: str
    profile: str
    category: CaseCategory
    # Gabaritos: diagnóstico verdadeiro e grupo de risco esperado (None quando não é dengue)
    disease: Disease
    expected_group: Conclusion | None
    data: ClinicalData = field(default_factory=ClinicalData)
    # Achados contados espontaneamente na queixa inicial (narrative)
    revealed: tuple[Finding, ...] = ()
    # Queixa inicial em texto livre, escrita depois pelo LLM em `narratives.py` (vazia até lá)
    narrative: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Converte o caso para tipos simples de JSON (enums viram strings) para gravar em arquivo."""
        return {
            "case_id": self.case_id,
            "profile": self.profile,
            "category": self.category.value,
            "disease": self.disease.value,
            # `x and x.value`: mantém None quando não há grupo esperado, senão grava o valor do enum
            "expected_group": self.expected_group and self.expected_group.value,
            "age": self.data.age,
            "fever_days": self.data.fever_days,
            "findings": {finding.value: present for finding, present in self.data.findings.items()},
            "revealed": [finding.value for finding in self.revealed],
            "narrative": self.narrative,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SyntheticCase":
        """Operação inversa de `to_dict`: reconstrói o caso (e os enums) a partir do JSON lido."""
        return cls(
            case_id=raw["case_id"],
            profile=raw["profile"],
            category=CaseCategory(raw["category"]),
            disease=Disease(raw["disease"]),
            expected_group=raw["expected_group"] and Conclusion(raw["expected_group"]),
            data=ClinicalData(
                findings={Finding(name): present for name, present in raw["findings"].items()},
                fever_days=raw["fever_days"],
                age=raw["age"],
            ),
            revealed=tuple(Finding(name) for name in raw["revealed"]),
            narrative=raw["narrative"],
        )

    def with_narrative(self, narrative: str) -> "SyntheticCase":
        """Cópia do caso com a narrativa preenchida (o objeto é imutável, então não se altera no lugar)."""
        return replace(self, narrative=narrative)


def _default_frequency(finding: Finding) -> float:
    """Frequência de um achado não listado no perfil.

    Sintomas recebem RARE (ruído realista: qualquer paciente pode ter um sintoma inesperado), mas
    sinais de alarme, gravidade, exames e condições especiais ficam ABSENT, para não mudar sem querer
    o grupo de risco que o perfil quer representar.
    """
    return RARE if finding in SYMPTOMS else ABSENT


def _sample_revealed(findings: dict[Finding, bool], rng: random.Random) -> tuple[Finding, ...]:
    """Febre (se houver) mais um sorteio dos demais sintomas presentes, na ordem de SYMPTOMS.

    Quantidade revelada: metade dos sintomas presentes (arredondada para cima), com mínimo de
    MIN_REVEALED, mas nunca mais do que os presentes. A febre sempre entra porque é a queixa
    principal de quem procura atendimento por essas doenças. Só sintomas são revelados: sinais de
    alarme, exames e condições especiais precisam ser investigados ativamente na anamnese.
    """
    present = [symptom for symptom in SYMPTOMS if findings[symptom]]
    count = min(len(present), max(MIN_REVEALED, math.ceil(len(present) * REVEALED_FRACTION)))
    has_fever = Finding.FEVER in present
    others = [symptom for symptom in present if symptom is not Finding.FEVER]
    chosen = {Finding.FEVER} if has_fever else set()
    # `has_fever` (bool) vale 1 ou 0 na subtração: desconta a vaga já ocupada pela febre
    chosen |= set(rng.sample(others, count - has_fever))
    # Devolve na ordem fixa de SYMPTOMS (e não na ordem do conjunto) para o resultado ser reprodutível
    return tuple(symptom for symptom in SYMPTOMS if symptom in chosen)


def _sample_case(profile: Profile, index: int, rng: random.Random) -> SyntheticCase:
    """Sorteia um caso do perfil: cada achado é um "lançamento de moeda" com a sua frequência."""
    # Amostragem independente (Bernoulli) de cada achado: presente se o número aleatório em [0, 1)
    # cair abaixo da frequência. Todos os achados ficam definidos, formando o gabarito completo.
    findings = {
        finding: rng.random() < profile.frequencies.get(finding, _default_frequency(finding))
        for finding in Finding
    }
    # Restrições do perfil: garante ao menos um achado de cada grupo exigido (ex.: um sinal de alarme
    # no grupo C), pois o sorteio sozinho, com frequência ABSENT, nunca os produziria.
    for group in profile.required_any:
        findings[rng.choice(group)] = True

    # Dias de febre só fazem sentido se o caso tem febre; sem febre, fica None (não informado)
    fever_days = rng.randint(*profile.fever_days_range) if findings[Finding.FEVER] else None
    data = ClinicalData(findings, fever_days=fever_days, age=rng.randint(*profile.age_range))
    return SyntheticCase(
        f"{profile.name}-{index:02d}",
        profile.name,
        profile.category,
        profile.disease,
        profile.expected_group,
        data,
        _sample_revealed(findings, rng),
    )


def generate_cases(
    cases_per_profile: int = CASES_PER_PROFILE, seed: int = DEFAULT_SEED
) -> list[SyntheticCase]:
    """Gera todos os casos do experimento, `cases_per_profile` por perfil, de forma reprodutível.

    Um único gerador aleatório com semente fixa é compartilhado por todos os sorteios, na mesma
    ordem a cada execução: a mesma semente sempre produz o mesmo conjunto de casos.
    """
    rng = random.Random(seed)
    return [
        _sample_case(profile, index, rng) for profile in PROFILES for index in range(1, cases_per_profile + 1)
    ]


def load_cases(path: Path) -> list[SyntheticCase]:
    """Lê o arquivo JSON de casos (gerado por `save_cases`)."""
    return [SyntheticCase.from_dict(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]


def save_cases(cases: list[SyntheticCase], path: Path) -> None:
    """Grava os casos em JSON legível (indentado e com acentos preservados por `ensure_ascii=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps([case.to_dict() for case in cases], ensure_ascii=False, indent=2)
    path.write_text(content, encoding="utf-8")


# Uso: python -m arbomas.cases [caminho/cases.json] — gera os casos (ainda sem narrativa) e grava o arquivo
if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    generated = generate_cases()
    save_cases(generated, output)
    print(f"{len(generated)} casos gravados em {output}")
