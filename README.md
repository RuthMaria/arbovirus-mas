# FebriMAS

Sistema multiagente híbrido e explicável para apoio educacional ao diagnóstico diferencial de síndromes febris agudas — dengue, zika, chikungunya, influenza e COVID-19. O nome vem de síndromes *febri*s + _MAS_ (multi-agent system); o pacote Python e o repositório mantêm o nome anterior, `arbomas`.

> **Uso exclusivamente educacional.** Todos os casos, protocolos simplificados e dados são fictícios ou sintéticos. Não use para decisões clínicas reais.

## Demonstração

![Execução do FebriMAS no caso zika_typical-03](results/execucao-projeto.gif)

Projeto da disciplina de Inteligência Artificial (2026.2). A pergunta de pesquisa é **como diferentes paradigmas de representação do conhecimento e raciocínio podem cooperar num sistema multiagente**.

## Arquitetura

Os agentes cooperam por um quadro-negro (o estado compartilhado do caso), sob um coordenador:

| Agente          | Paradigma                                   | Papel                                                                                                                                        |
| --------------- | ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Entrevistador   | LLM (Ollama, `qwen2.5:7b`)                  | Extrai sintomas do relato livre, formula perguntas e interpreta respostas                                                                    |
| Probabilístico  | Rede Bayesiana (`pgmpy`)                    | Calcula a probabilidade de cada doença e escolhe a próxima pergunta pelo ganho de informação                                                 |
| Protocolar      | Regras determinísticas                      | Aplica o protocolo da dengue: suspeita, sinais de alarme, grupos de risco A–D, contraindicações                                              |
| Neuro-simbólico | LLM + verificador                           | O LLM propõe hipóteses e condutas, justificando cada conduta por uma regra do protocolo; o verificador simbólico aceita ou rejeita cada item |
| Coordenador     | Orquestração + LLM (só redige a explicação) | Resolve conflitos com a segurança em primeiro lugar e explica a conclusão pelo rastro dos agentes                                            |

## Resultados

Ablação com 50 casos sintéticos (paciente simulado respondendo pelo gabarito). As configurações 1 a 4 montam o sistema um paradigma por vez; as de baixo retiram um agente de cada vez do sistema completo (sem o agente neuro-simbólico é a "Rede Bayesiana + regras").

| Configuração             | Diagnóstico | Grupo de risco correto | Subtriagem | Casos com conduta insegura |
| ------------------------ | ----------- | ---------------------- | ---------- | -------------------------- |
| Só LLM (relato)          | 26/50       | 3/25                   | 18         | 13                         |
| Só LLM (dados completos) | 35/50       | —                      | —          | 19                         |
| Só Rede Bayesiana        | 43/50       | 0/25                   | 25         | 0                          |
| Rede Bayesiana + regras  | 46/50       | 25/25                  | 0          | 0                          |
| **Sistema completo**     | **46/50**   | **25/25**              | **0**      | **0**                      |
| Sem entrevistador        | 46/50       | 20/25                  | 5          | 5                          |
| Sem Rede Bayesiana       | 29/50       | 25/25                  | 0          | 0                          |
| Sem regras               | 45/50       | 0/25                   | 25         | 18                         |
| Sem verificador          | 46/50       | 25/25                  | 0          | 19                         |

Cada agente tem uma contribuição que nenhum outro cobre: a Rede Bayesiana o diagnóstico, as regras a classificação de risco, o verificador a filtragem das condutas do LLM (sem ele, 19 casos saem com nível de cuidado abaixo do mínimo) e o entrevistador os dados que só existem no relato (sem ele, a idade se perde e os 5 casos de grupo B por idade ficam subtriados). Figuras em [`results/`](results/).

## Base de casos

[`data/cases.json`](data/cases.json) traz 50 casos com gabarito completo (doença, grupo de risco esperado, todos os achados, idade e dias de febre), a queixa inicial em texto livre e a categoria de cada caso:

| Categoria       | Perfis                                                                                           | Casos |
| --------------- | ------------------------------------------------------------------------------------------------ | ----- |
| Fácil           | dengue grupo A, dengue grupo B por idade, chikungunya                                            | 15    |
| Ambíguo         | zika, influenza, COVID-19 típica e COVID-19 atípica (sem sintomas respiratórios)                 | 20    |
| Dados faltantes | dengue grupo B por sangramento de pele, grupos C e D (o que decide o risco nunca está no relato) | 15    |

No sistema completo, o LLM e a Rede Bayesiana discordam do diagnóstico em 13 casos (em 12 a rede está certa e o sistema a segue) e o protocolo mantém o manejo da dengue contra o diagnóstico mais provável em 8 casos. Exemplos: `zika_typical-03` (o LLM diz dengue, a rede diz zika; os dois tipos de conflito no mesmo caso) e `influenza_typical-03` (o único em que o LLM acerta e a rede erra).

## Fontes

- Protocolo do agente de regras: Brasil. Ministério da Saúde. _Dengue: diagnóstico e manejo clínico – adulto e criança_. 6ª ed. Brasília, 2024.
- Verossimilhanças da Rede Bayesiana (arboviroses): Tabela 2 do mesmo guia, adaptada de Brito e Cordeiro (2016).
- Priors da Rede Bayesiana: _Boletim Epidemiológico_ v. 55, n. 11 (2024, monitoramento das arboviroses) e v. 57, n. 4 (2026, vírus respiratórios em 2025), com a justificativa em [`agents/bayesian.py`](src/arbomas/agents/bayesian.py).

## Como executar

Requer Python 3.12 e [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,ui,analysis]"   # no Linux/macOS: .venv/bin/python
ollama pull qwen2.5:7b

.venv/Scripts/pytest                          # testes (não dependem do Ollama)
.venv/Scripts/streamlit run src/arbomas/app.py   # interface
.venv/Scripts/python -m arbomas.experiment    # ablação (~5h em CPU; reaproveita o cache em results/raw)
.venv/Scripts/python -m arbomas.figures       # figuras da análise
```

Para gerar os casos de novo: `.venv/Scripts/python -m arbomas.cases` (gera o gabarito e apaga as narrativas) e depois `.venv/Scripts/python -m arbomas.narratives` (escreve as narrativas com o LLM).

## Estrutura

```
src/arbomas/
  knowledge.py         ontologia compartilhada: doenças, achados, condutas
  llm.py               acesso ao Ollama (timeout, limite de tokens, semente fixa)
  cases.py             perfis clínicos e gerador dos casos sintéticos
  narratives.py        relatos em texto livre escritos pelo LLM
  anamnesis.py         ciclo de perguntas: protocolo, confirmação, suspeita de dengue e Rede Bayesiana
  coordinator.py       pipeline completo, conflitos, rastro e explicação
  app.py               interface Streamlit
  experiment.py        ablação: montagem do sistema e remoção de cada agente
  figures.py           figuras da análise
  agents/              bayesian.py · rules.py · interviewer.py · neurosymbolic.py
tests/                 testes automatizados (LLM simulado)
data/cases.json        50 casos com gabarito e narrativa
results/               resumo, resultados por caso, respostas do LLM em cache e figuras
docs/plano.html        relatório do projeto
```
