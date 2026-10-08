# ArboMAS

Sistema multiagente híbrido e explicável para apoio educacional ao diagnóstico diferencial de síndromes febris agudas — dengue, zika, chikungunya, influenza e COVID-19.

> **Uso exclusivamente educacional.** Todos os casos, protocolos simplificados e dados são fictícios ou sintéticos. Não use para decisões clínicas reais.

Projeto da disciplina de Inteligência Artificial (2026.2). A pergunta de pesquisa é **como diferentes paradigmas de representação do conhecimento e raciocínio podem cooperar num sistema multiagente**. O relatório completo, com arquitetura, decisões, resultados, glossário e roteiro da apresentação, está em [`docs/plano.html`](docs/plano.html) (abra o arquivo no navegador).

## Arquitetura

Os agentes cooperam por um quadro-negro (o estado compartilhado do caso), sob um coordenador:

| Agente | Paradigma | Papel |
|---|---|---|
| Entrevistador | LLM (Ollama, `qwen2.5:7b`) | Extrai sintomas do relato livre, formula perguntas e interpreta respostas |
| Probabilístico | Rede Bayesiana (`pgmpy`) | Calcula a probabilidade de cada doença e escolhe a próxima pergunta pelo ganho de informação |
| Protocolar | Regras determinísticas | Aplica o protocolo da dengue: suspeita, sinais de alarme, grupos de risco A–D, contraindicações |
| Neuro-simbólico | LLM + verificador | O LLM propõe hipóteses e condutas; o verificador simbólico aceita ou rejeita cada uma |
| Coordenador | Orquestração | Resolve conflitos com a segurança em primeiro lugar e explica a conclusão pelo rastro dos agentes |

## Resultados

Ablação com 50 casos sintéticos (paciente simulado respondendo pelo gabarito):

| Configuração | Diagnóstico | Grupo de risco correto | Subtriagem | Casos com conduta insegura |
|---|---|---|---|---|
| Só LLM (relato) | 27/50 | 5/25 | 19 | 20 |
| Só LLM (dados completos) | 25/50 | — | — | 16 |
| Só Rede Bayesiana | 43/50 | 0/25 | 25 | 0 |
| Rede Bayesiana + regras | 46/50 | 25/25 | 0 | 0 |
| Sistema completo | 46/50 | 25/25 | 0 | 0 |

O sistema completo mantém o desempenho da configuração com regras e acrescenta, em média, 2,3 condutas verificadas por caso e a explicação em linguagem natural. Detalhes e figuras em [`docs/plano.html`](docs/plano.html) e [`results/`](results/).

## Como executar

Requer Python 3.12 e [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,ui,analysis]"   # no Linux/macOS: .venv/bin/python
ollama pull qwen2.5:7b

.venv/Scripts/pytest                          # testes (não dependem do Ollama)
.venv/Scripts/streamlit run src/arbomas/app.py   # interface
.venv/Scripts/python -m arbomas.experiment    # ablação (~2h40 em CPU; reaproveita o cache em results/raw)
.venv/Scripts/python -m arbomas.figures       # figuras da análise
```

Para gerar os casos de novo: `python -m arbomas.cases` (gera o gabarito e apaga as narrativas) e depois `python -m arbomas.narratives` (escreve as narrativas com o LLM).

## Estrutura

```
src/arbomas/
  knowledge.py         ontologia compartilhada: doenças, achados, condutas
  llm.py               acesso ao Ollama (timeout, limite de tokens, semente fixa)
  cases.py             perfis clínicos e gerador dos casos sintéticos
  narratives.py        relatos em texto livre escritos pelo LLM
  anamnesis.py         ciclo de perguntas: protocolo, confirmação e Rede Bayesiana
  coordinator.py       pipeline completo, conflitos, rastro e explicação
  app.py               interface Streamlit
  experiment.py        ablação em cinco configurações
  figures.py           figuras da análise
  agents/              bayesian.py · rules.py · interviewer.py · neurosymbolic.py
tests/                 testes automatizados (LLM simulado)
data/cases.json        50 casos com gabarito e narrativa
results/               resumo, resultados por caso, respostas do LLM em cache e figuras
docs/plano.html        relatório do projeto
```
