"""Gerador de casos sintéticos com gabarito para o experimento de ablação.

Os casos vêm de perfis clínicos qualitativos (sempre / frequente / ocasional / raro), descritos
de forma independente das CPTs da Rede Bayesiana — gerá-los a partir da própria rede faria a BN
vencer o experimento por construção. Cada caso traz todos os achados definidos (o gabarito
completo), que o agente entrevistador revela aos poucos durante a anamnese.

Casos fictícios para fins educacionais — não representam pacientes reais.
"""

import json
import math
import random
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from arbomas.agents.rules import Conclusion
from arbomas.knowledge import SEVERITY_SIGNS, SYMPTOMS, WARNING_SIGNS, ClinicalData, Disease, Finding

ALWAYS = 1.0
FREQUENT = 0.7
OCCASIONAL = 0.3
RARE = 0.05
ABSENT = 0.0

DEFAULT_SEED = 42
# Parte dos sintomas presentes contada na queixa inicial; o resto só aparece na anamnese
REVEALED_FRACTION = 0.5
MIN_REVEALED = 2
CASES_PER_PROFILE = 5
DEFAULT_OUTPUT = Path("data/cases.json")

FindingGroup = tuple[Finding, ...]


@dataclass(frozen=True)
class Profile:
    name: str
    disease: Disease
    # Frequência de cada achado; sintoma não listado = RARE, demais achados = ABSENT
    frequencies: dict[Finding, float]
    # De cada grupo, exatamente um achado sorteado é marcado como presente
    required_any: tuple[FindingGroup, ...] = ()
    expected_group: Conclusion | None = None
    age_range: tuple[int, int] = (18, 60)
    fever_days_range: tuple[int, int] = (1, 5)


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

SKIN_BLEEDING = (Finding.PETECHIAE, Finding.POSITIVE_TOURNIQUET_TEST)

PROFILES = (
    Profile("dengue_group_a", Disease.DENGUE, DENGUE_FREQUENCIES, expected_group=Conclusion.GROUP_A),
    Profile(
        "dengue_group_b_skin_bleeding",
        Disease.DENGUE,
        DENGUE_FREQUENCIES,
        required_any=(SKIN_BLEEDING,),
        expected_group=Conclusion.GROUP_B,
    ),
    Profile(
        "dengue_group_b_elderly",
        Disease.DENGUE,
        DENGUE_FREQUENCIES,
        expected_group=Conclusion.GROUP_B,
        age_range=(66, 85),
    ),
    Profile(
        "dengue_group_c",
        Disease.DENGUE,
        DENGUE_FREQUENCIES,
        required_any=(WARNING_SIGNS,),
        expected_group=Conclusion.GROUP_C,
        fever_days_range=(3, 7),
    ),
    Profile(
        "dengue_group_d",
        Disease.DENGUE,
        DENGUE_FREQUENCIES,
        required_any=(SEVERITY_SIGNS, WARNING_SIGNS),
        expected_group=Conclusion.GROUP_D,
        fever_days_range=(3, 7),
    ),
    Profile(
        "zika_typical",
        Disease.ZIKA,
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
    Profile(
        "chikungunya_typical",
        Disease.CHIKUNGUNYA,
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
    Profile(
        "influenza_typical",
        Disease.INFLUENZA,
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
    Profile(
        "covid19_typical",
        Disease.COVID19,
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
    Profile(
        "covid19_atypical",
        Disease.COVID19,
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
    case_id: str
    profile: str
    disease: Disease
    expected_group: Conclusion | None
    data: ClinicalData = field(default_factory=ClinicalData)
    # Achados contados espontaneamente na queixa inicial (narrative)
    revealed: tuple[Finding, ...] = ()
    narrative: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "profile": self.profile,
            "disease": self.disease.value,
            "expected_group": self.expected_group and self.expected_group.value,
            "age": self.data.age,
            "fever_days": self.data.fever_days,
            "findings": {finding.value: present for finding, present in self.data.findings.items()},
            "revealed": [finding.value for finding in self.revealed],
            "narrative": self.narrative,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SyntheticCase":
        return cls(
            case_id=raw["case_id"],
            profile=raw["profile"],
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
        return replace(self, narrative=narrative)


def _default_frequency(finding: Finding) -> float:
    return RARE if finding in SYMPTOMS else ABSENT


def _sample_revealed(findings: dict[Finding, bool], rng: random.Random) -> tuple[Finding, ...]:
    """Febre (se houver) mais um sorteio dos demais sintomas presentes, na ordem de SYMPTOMS."""
    present = [symptom for symptom in SYMPTOMS if findings[symptom]]
    count = min(len(present), max(MIN_REVEALED, math.ceil(len(present) * REVEALED_FRACTION)))
    has_fever = Finding.FEVER in present
    others = [symptom for symptom in present if symptom is not Finding.FEVER]
    chosen = {Finding.FEVER} if has_fever else set()
    chosen |= set(rng.sample(others, count - has_fever))
    return tuple(symptom for symptom in SYMPTOMS if symptom in chosen)


def _sample_case(profile: Profile, index: int, rng: random.Random) -> SyntheticCase:
    findings = {
        finding: rng.random() < profile.frequencies.get(finding, _default_frequency(finding))
        for finding in Finding
    }
    for group in profile.required_any:
        findings[rng.choice(group)] = True

    fever_days = rng.randint(*profile.fever_days_range) if findings[Finding.FEVER] else None
    data = ClinicalData(findings, fever_days=fever_days, age=rng.randint(*profile.age_range))
    return SyntheticCase(
        f"{profile.name}-{index:02d}",
        profile.name,
        profile.disease,
        profile.expected_group,
        data,
        _sample_revealed(findings, rng),
    )


def generate_cases(
    cases_per_profile: int = CASES_PER_PROFILE, seed: int = DEFAULT_SEED
) -> list[SyntheticCase]:
    rng = random.Random(seed)
    return [
        _sample_case(profile, index, rng) for profile in PROFILES for index in range(1, cases_per_profile + 1)
    ]


def load_cases(path: Path) -> list[SyntheticCase]:
    return [SyntheticCase.from_dict(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]


def save_cases(cases: list[SyntheticCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps([case.to_dict() for case in cases], ensure_ascii=False, indent=2)
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    generated = generate_cases()
    save_cases(generated, output)
    print(f"{len(generated)} casos gravados em {output}")
