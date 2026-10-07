"""Agente probabilístico: Rede Bayesiana para o diagnóstico diferencial sob incerteza.

Estrutura: o nó Disease é pai de cada sintoma (sintomas condicionalmente independentes
dado o diagnóstico). Além do posterior, o agente escolhe a próxima pergunta da anamnese
pelo ganho de informação esperado e explica o resultado por razões de verossimilhança.
"""

import math
from collections.abc import Collection

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

from arbomas.knowledge import SYMPTOMS, Disease, Finding

DISEASE_NODE = "disease"
DISEASES = tuple(Disease)

# Prevalência relativa assumida em período sazonal de arboviroses no Brasil.
# TODO: justificar com dados epidemiológicos (ex.: boletins do Ministério da Saúde).
DEFAULT_PRIORS: dict[Disease, float] = {
    Disease.DENGUE: 0.40,
    Disease.ZIKA: 0.05,
    Disease.CHIKUNGUNYA: 0.15,
    Disease.INFLUENZA: 0.20,
    Disease.COVID19: 0.20,
}

# P(sintoma presente | doença), na ordem de DISEASES:
# dengue, zika, chikungunya, influenza, covid19.
# Estimativas aproximadas para fins educacionais.
# TODO: validar com a literatura e o guia "Dengue: diagnóstico e manejo clínico" do MS.
LIKELIHOODS: dict[Finding, tuple[float, float, float, float, float]] = {
    Finding.FEVER: (0.95, 0.55, 0.95, 0.90, 0.75),
    Finding.RASH: (0.40, 0.95, 0.55, 0.03, 0.05),
    Finding.PRURITUS: (0.20, 0.70, 0.35, 0.02, 0.03),
    Finding.CONJUNCTIVITIS: (0.05, 0.60, 0.20, 0.10, 0.05),
    Finding.RETRO_ORBITAL_PAIN: (0.55, 0.20, 0.25, 0.10, 0.05),
    Finding.MYALGIA: (0.85, 0.40, 0.70, 0.80, 0.45),
    Finding.INTENSE_ARTHRALGIA: (0.20, 0.20, 0.90, 0.10, 0.05),
    Finding.JOINT_SWELLING: (0.05, 0.40, 0.50, 0.02, 0.02),
    Finding.HEADACHE: (0.85, 0.55, 0.60, 0.75, 0.45),
    Finding.NAUSEA_VOMITING: (0.50, 0.15, 0.30, 0.15, 0.10),
    Finding.LYMPHADENOPATHY: (0.20, 0.50, 0.30, 0.05, 0.05),
    Finding.COUGH: (0.10, 0.05, 0.05, 0.80, 0.65),
    Finding.CORYZA: (0.05, 0.05, 0.05, 0.65, 0.30),
    Finding.SORE_THROAT: (0.10, 0.10, 0.05, 0.55, 0.35),
    Finding.ANOSMIA: (0.02, 0.02, 0.02, 0.05, 0.30),
    Finding.DYSPNEA: (0.05, 0.02, 0.02, 0.20, 0.25),
}

Evidence = dict[Finding, bool]
Posterior = dict[Disease, float]


def _entropy(distribution: Posterior) -> float:
    return -sum(p * math.log2(p) for p in distribution.values() if p > 0)


def _build_network(priors: dict[Disease, float]) -> DiscreteBayesianNetwork:
    network = DiscreteBayesianNetwork([(DISEASE_NODE, symptom.value) for symptom in SYMPTOMS])
    disease_states = [disease.value for disease in DISEASES]
    network.add_cpds(
        TabularCPD(
            DISEASE_NODE,
            len(DISEASES),
            [[priors[disease]] for disease in DISEASES],
            state_names={DISEASE_NODE: disease_states},
        )
    )
    for symptom in SYMPTOMS:
        present = LIKELIHOODS[symptom]
        network.add_cpds(
            TabularCPD(
                symptom.value,
                2,
                [list(present), [1 - p for p in present]],
                evidence=[DISEASE_NODE],
                evidence_card=[len(DISEASES)],
                state_names={symptom.value: ["yes", "no"], DISEASE_NODE: disease_states},
            )
        )
    network.check_model()
    return network


class BayesianAgent:
    def __init__(self, priors: dict[Disease, float] = DEFAULT_PRIORS) -> None:
        self._inference = VariableElimination(_build_network(priors))

    def posterior(self, evidence: Evidence) -> Posterior:
        symptom_evidence = {
            finding.value: "yes" if present else "no"
            for finding, present in evidence.items()
            if finding in LIKELIHOODS
        }
        result = self._inference.query([DISEASE_NODE], evidence=symptom_evidence, show_progress=False)
        return {disease: float(result.get_value(disease=disease.value)) for disease in DISEASES}

    def next_question(self, evidence: Evidence, skip: Collection[Finding] = ()) -> Finding | None:
        """Sintoma ainda não investigado que mais reduz a entropia esperada do diagnóstico.

        `skip` exclui sintomas já perguntados sem resposta conclusiva ("não sei").
        """
        prior = self.posterior(evidence)
        current_entropy = _entropy(prior)
        best_finding, best_gain = None, 0.0
        for symptom in SYMPTOMS:
            if symptom in evidence or symptom in skip:
                continue
            p_present = sum(prior[d] * LIKELIHOODS[symptom][i] for i, d in enumerate(DISEASES))
            expected_entropy = p_present * _entropy(self.posterior({**evidence, symptom: True})) + (
                1 - p_present
            ) * _entropy(self.posterior({**evidence, symptom: False}))
            gain = current_entropy - expected_entropy
            if gain > best_gain:
                best_finding, best_gain = symptom, gain
        return best_finding

    def contrast(self, evidence: Evidence, chosen: Disease, rival: Disease) -> list[tuple[Finding, float]]:
        """Peso de cada achado (log10 da razão de verossimilhança) a favor de `chosen` contra `rival`.

        Valores positivos favorecem `chosen`; a lista vem ordenada do achado mais influente ao menos.
        """
        chosen_index, rival_index = DISEASES.index(chosen), DISEASES.index(rival)

        def likelihood(finding: Finding, index: int, present: bool) -> float:
            p = LIKELIHOODS[finding][index]
            return p if present else 1 - p

        weights = [
            (
                finding,
                math.log10(
                    likelihood(finding, chosen_index, present) / likelihood(finding, rival_index, present)
                ),
            )
            for finding, present in evidence.items()
            if finding in LIKELIHOODS
        ]
        return sorted(weights, key=lambda item: abs(item[1]), reverse=True)
