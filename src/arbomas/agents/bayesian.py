"""Agente probabilístico: Rede Bayesiana para o diagnóstico diferencial sob incerteza.

Estrutura: o nó Disease é pai de cada sintoma (sintomas condicionalmente independentes
dado o diagnóstico). Além do posterior, o agente escolhe a próxima pergunta da anamnese
pelo ganho de informação esperado e explica o resultado por razões de verossimilhança.

Papel no sistema multiagente: enquanto o agente de regras responde "o protocolo se aplica?"
de forma determinística, este agente responde "qual doença é mais provável?" de forma graduada,
lidando com sintomas que se sobrepõem entre as cinco doenças. O posterior que ele calcula é
usado pelo verificador neuro-simbólico (H2, V1, V3) e pela anamnese guiada (anamnesis.py), que
também usa `next_question` (escolha da pergunta) e `contrast` (confirmação de achados do relato).

Modelo matemático (naive Bayes): pelo teorema de Bayes,
    P(doença | sintomas) ∝ P(doença) · Π P(sintoma_i | doença),
em que o produto só é válido porque se supõe independência condicional entre os sintomas
dado o diagnóstico. É uma simplificação (febre e mialgia, por exemplo, não são independentes
na prática), aceita porque mantém o modelo pequeno, interpretável e fácil de parametrizar
a partir da literatura, sem exigir uma base de dados de pacientes.
"""

import math
from collections.abc import Collection

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

from arbomas.knowledge import SYMPTOMS, Disease, Finding

# Nome do nó raiz da rede (a variável "diagnóstico"); os nós filhos usam o código de cada sintoma.
DISEASE_NODE = "disease"
# Ordem fixa das doenças: define a ordem das colunas das tabelas de probabilidade (CPDs)
# e, por isso, a ordem dos valores em cada tupla de LIKELIHOODS.
DISEASES = tuple(Disease)

# Prevalência relativa assumida em período sazonal de arboviroses no Brasil.
# É a probabilidade a priori P(doença), antes de qualquer sintoma ser observado; soma 1.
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
# Cada linha é um "perfil" do sintoma: valores muito diferentes entre doenças tornam o sintoma
# discriminativo (ex.: exantema e prurido apontam para zika; artralgia intensa, para chikungunya;
# tosse e coriza, para as viroses respiratórias). P(ausente | doença) é o complemento, 1 - p.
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

# Evidência: achados já investigados (True = presente, False = ausente). Achados que não estão
# no dicionário são desconhecidos e simplesmente não entram no cálculo (são marginalizados).
Evidence = dict[Finding, bool]
# Distribuição a posteriori P(doença | evidência); os valores somam 1.
Posterior = dict[Disease, float]


def _entropy(distribution: Posterior) -> float:
    """Entropia de Shannon (em bits) da distribuição: mede a incerteza do diagnóstico.

    Vale 0 quando uma doença tem probabilidade 1 (certeza) e é máxima (log2 5 ≈ 2,32 bits)
    quando as cinco doenças são igualmente prováveis. Termos com p = 0 são omitidos porque
    p · log p tende a 0 e log 0 não é definido.
    """
    return -sum(p * math.log2(p) for p in distribution.values() if p > 0)


def _build_network(priors: dict[Disease, float]) -> DiscreteBayesianNetwork:
    """Monta a Rede Bayesiana naive Bayes no pgmpy a partir dos priors e de LIKELIHOODS.

    O grafo tem uma aresta disease -> sintoma para cada sintoma do vocabulário; cada nó recebe
    sua tabela de probabilidade condicional (CPD).
    """
    # Grafo em estrela: a doença é a única causa modelada de cada sintoma.
    network = DiscreteBayesianNetwork([(DISEASE_NODE, symptom.value) for symptom in SYMPTOMS])
    disease_states = [disease.value for disease in DISEASES]
    # CPD do nó raiz: sem pais, é apenas o vetor de priors (uma linha por doença).
    network.add_cpds(
        TabularCPD(
            DISEASE_NODE,
            len(DISEASES),
            [[priors[disease]] for disease in DISEASES],
            state_names={DISEASE_NODE: disease_states},
        )
    )
    # CPD de cada sintoma: tabela 2 x 5, linha "yes" com P(presente | doença) e linha "no" com o
    # complemento; cada coluna corresponde a uma doença e soma 1.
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
    # Valida a consistência do modelo (CPDs presentes, dimensões corretas, colunas somando 1).
    network.check_model()
    return network


class BayesianAgent:
    """Agente que calcula o posterior das doenças, escolhe perguntas e explica o resultado."""

    def __init__(self, priors: dict[Disease, float] = DEFAULT_PRIORS) -> None:
        # A rede é construída uma única vez; a Eliminação de Variáveis é um algoritmo de
        # inferência exata, que soma (marginaliza) as variáveis não observadas.
        self._inference = VariableElimination(_build_network(priors))

    def posterior(self, evidence: Evidence) -> Posterior:
        """P(doença | evidência) para cada uma das cinco doenças.

        Achados fora de LIKELIHOODS (ex.: sinais de alarme, condições especiais) são ignorados:
        eles servem ao protocolo de risco do agente de regras, não ao diagnóstico diferencial.
        """
        # Converte a evidência para os estados textuais ("yes"/"no") usados nas CPDs.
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

        Para cada sintoma candidato S, o ganho de informação é
            IG(S) = H(D | e) - [P(S=sim | e) · H(D | e, S=sim) + P(S=não | e) · H(D | e, S=não)],
        isto é, a incerteza atual menos a incerteza média esperada depois da resposta. Retorna
        None quando nenhuma pergunta reduz a incerteza (ganho zero), sinalizando à anamnese
        (anamnesis.py) que não há mais pergunta informativa e que ela pode parar.
        """
        prior = self.posterior(evidence)
        current_entropy = _entropy(prior)
        best_finding, best_gain = None, 0.0
        for symptom in SYMPTOMS:
            # Não repete perguntas já respondidas nem as que o paciente não soube responder.
            if symptom in evidence or symptom in skip:
                continue
            # Probabilidade preditiva de o paciente responder "sim":
            # P(S=sim | e) = Σ_d P(d | e) · P(S=sim | d)  (lei da probabilidade total).
            p_present = sum(prior[d] * LIKELIHOODS[symptom][i] for i, d in enumerate(DISEASES))
            # Entropia esperada após a resposta: média ponderada dos dois cenários possíveis,
            # simulados acrescentando a resposta hipotética à evidência atual.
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

        É a explicação do agente: no naive Bayes, o log da razão entre os posteriores das duas
        doenças é o log da razão dos priors somado aos pesos de cada achado, então cada peso mostra
        quanto aquele achado, sozinho, empurrou o diagnóstico para um lado ou para o outro.
        Peso 1 equivale a um achado 10 vezes mais provável em `chosen` do que em `rival`.
        """
        chosen_index, rival_index = DISEASES.index(chosen), DISEASES.index(rival)

        def likelihood(finding: Finding, index: int, present: bool) -> float:
            # P(achado observado | doença): usa p se o achado está presente e 1 - p se está ausente,
            # porque a ausência de um sintoma também é evidência.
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
        # Ordena pelo módulo do peso: achados decisivos, a favor ou contra, aparecem primeiro.
        return sorted(weights, key=lambda item: abs(item[1]), reverse=True)
