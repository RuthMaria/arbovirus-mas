"""Agente probabilístico: a Rede Bayesiana do sistema.

O QUE ESTE ARQUIVO FAZ
Enquanto o agente de regras responde "o protocolo se aplica?" com sim ou não, este agente
responde "qual doença é mais provável?" com uma probabilidade para cada uma das cinco doenças.
Ele lida com a incerteza de sintomas que se sobrepõem entre dengue, zika, chikungunya, influenza
e COVID-19, e faz três coisas:
1. calcula a probabilidade de cada doença a partir dos achados (`posterior`);
2. escolhe a pergunta mais informativa para a anamnese (`next_question`);
3. explica quais achados pesaram na decisão (`contrast`).

A IDEIA CENTRAL (naive Bayes)
Pelo teorema de Bayes,
    P(doença | sintomas) ∝ P(doença) · Π P(sintoma_i | doença),
ou seja: o quanto a doença é comum (o prior) multiplicado pelo quanto cada sintoma observado
combina com ela (as verossimilhanças). O "naive" (ingênuo) vem de supor que os sintomas são
independentes entre si quando a doença é conhecida. É uma simplificação (febre e mialgia, por
exemplo, não são independentes na prática), aceita porque mantém o modelo pequeno, explicável
e fácil de parametrizar a partir da literatura, sem exigir uma base de dados de pacientes.
No grafo, o nó "doença" é pai de cada sintoma (uma estrela).

OS DADOS DO MODELO
- `DEFAULT_PRIORS`: a probabilidade de cada doença antes de qualquer sintoma (ex.: dengue 40%).
- `LIKELIHOODS`: para cada sintoma, a chance de ele aparecer em cada doença. Um sintoma é
  discriminativo quando os valores são muito diferentes entre as doenças (ex.: exantema, 95% na
  zika e 3% na influenza); quando são parecidos (ex.: febre), ajuda pouco a diferenciar.
As fontes e as escolhas de projeto de cada tabela estão comentadas junto delas.

AS FUNÇÕES
- `posterior(evidência)`: recebe o que já se sabe (ex.: febre sim, tosse não) e devolve a
  probabilidade de cada doença. Sintomas desconhecidos não entram no cálculo; sinais de alarme
  também ficam de fora, porque são assunto do protocolo.
- `next_question(evidência)`: para cada sintoma ainda não perguntado, simula as respostas "sim"
  e "não" e calcula quanto a incerteza (entropia) cairia em média. Escolhe o sintoma de maior
  ganho de informação. Ex.: na dúvida entre zika e dengue, perguntar sobre conjuntivite (60% na
  zika, 5% na dengue) resolve muito; perguntar sobre febre (presente nas duas) quase não resolve.
- `contrast(evidência, escolhida, rival)`: a explicação. Para cada achado, calcula quanto ele
  empurrou o diagnóstico para uma doença ou para a outra (log10 da razão de verossimilhança;
  peso 1 = achado 10 vezes mais provável na escolhida). É daí que vêm frases do rastro como
  "influenza sobre COVID-19, pela ausência de perda do olfato".

QUEM USA ESTE AGENTE
- anamnesis.py: `next_question` para escolher as perguntas e `contrast` para decidir quais
  achados do relato confirmar com o paciente;
- agents/neurosymbolic.py: o verificador usa o `posterior` para conferir as hipóteses e condutas
  do LLM (checagens H2, V1 e V3);
- coordinator.py: o diagnóstico final é a doença de maior `posterior`.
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

# Probabilidade a priori P(doença), antes de qualquer sintoma ser observado; soma 1.
#
# Os valores são uma ESCOLHA DE PROJETO, não a prevalência real. A ordem segue os dados do
# Ministério da Saúde, mas os valores foram achatados de propósito:
# - Arboviroses: entre os casos prováveis, a dengue responde por 91% a 96%, a chikungunya por
#   3,6% a 8,5% e a zika por no máximo 0,5% (Boletim Epidemiológico v. 55, n. 11, 2024, SE 1–26,
#   com a comparação com 2023; painel de monitoramento das arboviroses, 2025). Com priors
#   proporcionais a esses números, a zika começaria com cerca de 0,1% e a rede não a apontaria
#   nem em casos típicos. Numa ferramenta educacional de diagnóstico diferencial, nenhuma das
#   cinco doenças pode ficar invisível.
# - Influenza e COVID-19 com o mesmo peso: no ano todo, a influenza aparece cerca de 2 vezes mais
#   que a COVID-19 na vigilância sentinela de síndrome gripal (Boletim Epidemiológico v. 57,
#   n. 4, 2026, dados de 2025). Mas o cenário do sistema é o período das arboviroses: em 2024, a
#   dengue teve pico na SE 12; em 2025, a COVID-19 teve pico entre as SE 1 e 10 e a influenza,
#   entre as SE 13 e 28. Nesse período, as duas viroses respiratórias circulam juntas.
# - A divisão 0,60 (arboviroses) / 0,40 (respiratórias) não sai de dados: as fontes não são
#   comparáveis (arboviroses têm notificação universal; influenza é medida por vigilância
#   sentinela).
# Análise de sensibilidade, com os mesmos 50 casos: com os priors das arboviroses proporcionais
# aos dados, a configuração "só Rede Bayesiana" cai de 43/50 para 38/50 e o sistema completo, de
# 46/50 para 41/50, quase tudo por perder a zika (de 5/5 para 0/5 e 1/5). A classificação de
# risco não muda (25/25, sem subtriagem), porque ela vem das regras do protocolo, e não dos priors.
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
#
# Validação das colunas de arboviroses: Tabela 2 ("Diagnóstico diferencial: dengue versus zika
# versus chikungunya") do guia "Dengue: diagnóstico e manejo clínico – adulto e criança", do
# Ministério da Saúde (6ª ed., 2024, p. 21, adaptada de Brito e Cordeiro, 2016). O guia usa uma
# escala qualitativa (+, ++, +++, raro, frequente), e os valores abaixo seguem essa ordem para
# febre, cefaleia, artralgia intensa, edema articular e linfonodomegalia. Há três pequenas
# divergências:
# - mialgia: o guia dá ++ para zika e chikungunya, mas aqui zika = 0,40 e chikungunya = 0,70;
# - conjuntivite: o guia dá 30% para a chikungunya, mas aqui o valor é 0,20;
# - exantema na dengue: o texto do guia (p. 12) fala em cerca de 50%, mas aqui o valor é 0,40.
# Na análise de sensibilidade com os mesmos 50 casos, corrigir as três divergências deixa a
# configuração "só Rede Bayesiana" em 43/50 e muda o sistema completo de 46/50 para 45/50 (um caso
# de influenza), sem mudar a classificação de risco. Por isso os valores foram mantidos.
# Limitação: o guia não cobre prurido, dor retro-orbital e náusea na zika e na chikungunya, nem
# as colunas de influenza e COVID-19 e os sintomas respiratórios. Esses valores são estimativas.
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
