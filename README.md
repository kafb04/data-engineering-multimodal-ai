# Decodificação da intenção de movimento — BCI Competition IV 2a

Sinal cerebral (eletroencefalograma) de 9 pessoas imaginando movimentos. Objetivo: detectar, só
pelo sinal, que a pessoa **quer** se mexer.

| etapa | o que faz | seção |
|---|---|---|
| Tarefa 1 | conhecer os dados | [ficha técnica](#tarefa-1--conhecer-os-dados) |
| Tarefa 2 | organizar em tabelas | [esquema estrela](#tarefa-2--organizar-em-tabelas) |
| Tarefa 3 | checar a qualidade | [testes](#tarefa-3--checar-a-qualidade) |
| Tarefa 4 | modelos e avaliação | [modelos](#tarefa-4--modelos-e-avaliação) |
| Tarefa 5 | embeddings | [vizinhos](#tarefa-5--embeddings) |
| Tarefa 6 | pipeline automático e registrado | [mapa do pipeline](#tarefa-6--mapa-do-pipeline) |
| | o que não se pode concluir | [limitações](#limitações-do-projeto) |

## Como reproduzir

```powershell
git clone https://github.com/kafb04/data-engineering-multimodal-ai.git
cd data-engineering-multimodal-ai
uv sync --locked                    # instala o Python 3.12 e as bibliotecas nas versões travadas
uv run python run_pipeline.py       # roda tudo, do download dos dados às figuras
```

| requisito | detalhe |
|---|---|
| Sistema | Windows 11 (onde foi testado). Só precisa do [uv](https://docs.astral.sh/uv/); sem Docker |
| Hardware | só CPU (sem placa de vídeo) |
| Internet | na primeira execução: ~750 MB de sinal (MOABB, em `~/mne_data`) e os pesos do CBraMod (Hugging Face) |
| Tempo | cerca de 1 h em um computador comum (o treino leva de 47 a 64 min), mais o download na primeira vez |

**Sem rodar nada**, os resultados já estão no repositório: modelos treinados (`models/`), predições
e tabelas (`data/`), números ([`outputs/metricas.json`](outputs/metricas.json)), figuras
(`figuras/`) e o registro da execução que os produziu (`outputs/execucoes/`).

---

## Tarefa 1 — Conhecer os dados

> **Pergunta:** este conjunto de dados serve para estudar a intenção de movimento? O que ele tem,
> e com quais limites?

### Ficha técnica

| item | resumo |
|---|---|
| Nome | BCI Competition IV 2a (`BNCI2014_001` no [MOABB](https://moabb.neurotechx.com/)) |
| Fonte | Universidade de Tecnologia de Graz. Tangermann et al. (2012), [DOI 10.3389/fnins.2012.00055](https://doi.org/10.3389/fnins.2012.00055) |
| Licença | **CC BY-ND 4.0**: pode usar e citar, mas não distribuir versão modificada. Por isso o sinal **não fica no repositório**: o MOABB baixa na primeira execução |
| Tamanho | 9 pessoas × 2 dias × 288 tentativas = **5.184 tentativas**, 12 por classe em cada bloco (equilibradas) |
| Privacidade | anônimo (A01–A09, só idade e sexo). Risco que sobra: o sinal cerebral funciona como impressão digital, mas reconhecer alguém exigiria outra gravação da mesma pessoa |
| Aplicação | interface cérebro-computador para reabilitação e comunicação de pessoas com AVC, ELA ou lesão medular |

### Variáveis

| variável | formato | valores |
|---|---|---|
| Sinal cerebral (EEG) | 22 eletrodos, em volts | ±100 µV, **250 medições por segundo**, filtrado entre 0,5 e 100 Hz |
| Movimento dos olhos (EOG) | 3 eletrodos | usado para identificar piscadas |
| Classe | rótulo da tentativa | mão esquerda, mão direita, pés, língua |
| Dia | 2 por pessoa | treino e avaliação, em dias diferentes |
| Pessoa | identificador | A01 a A09 |

### Uma tentativa

```mermaid
flowchart LR
    A["0 s<br/>cruz na tela + bipe"] --> B["2 s<br/>seta indica o movimento"]
    B --> C["2 a 6 s<br/>pessoa imagina o movimento"]
    C --> D["pausa"]
```

<img src="figuras/sinal_c3_cz_c4.png" width="420" alt="Sinal dos eletrodos C3, Cz e C4 em duas tentativas">
<img src="figuras/distribuicao_classes.png" width="400" alt="Quantidade de tentativas por classe">

À esquerda, o sinal dos eletrodos C3, Cz e C4 (lado esquerdo, centro e lado direito da cabeça, sobre
a área do movimento). À direita, as 4 classes, equilibradas.

### Uso em aprendizado de máquina

| item | resumo |
|---|---|
| **Uso original** | 22 eletrodos × 4 s (1.000 medições) → qual dos 4 movimentos a pessoa imagina |
| **Uso neste projeto** | dois trechos de 1,5 s de cada tentativa (antes e depois da seta) → **repouso × intenção**; o movimento imaginado serve à análise de erros e ao teste de informação motora ([Resultado 6](#resultado-6--de-onde-vem-o-sinal-há-informação-motora-e-os-olhos-explicam-uma-parte-menor)) |
| **Onde está a informação** | C3, Cz e C4 e os ritmos mu (8–12 Hz) e beta (13–30 Hz), que caem quando a pessoa imagina um movimento |
| **Métodos conhecidos** | CSP + LDA, classificadores de Riemann e redes neurais (EEGNet, ShallowConvNet), todos no [braindecode](https://braindecode.org/) |

### Dados abertos (FAIR)

| critério | nota | por quê |
|---|:---:|---|
| Fácil de encontrar | 5 | DOI e identificador fixo no BNCI Horizon e no MOABB |
| Fácil de acessar | 5 | download aberto, sem cadastro; uma linha de código no MOABB |
| Fácil de combinar | 4 | formato aberto (GDF), mas fora do padrão BIDS e sem posição dos eletrodos |
| Fácil de reutilizar | 3 | origem bem documentada, mas a licença proíbe versões modificadas e falta a mão dominante |
| **Média** | **4,25** | |

Os limites do conjunto (9 pessoas saudáveis, 2 dias, laboratório, sem mão dominante) estão reunidos
em [Limitações do projeto](#limitações-do-projeto).

---

## Tarefa 2 — Organizar em tabelas

> **Objetivo:** guardar as informações de cada tentativa (sem o sinal) em tabelas fáceis de consultar.

### Esquema estrela

Uma tabela central (**fato**) com uma linha por tentativa, ligada a 4 tabelas de descrição
(**dimensões**). Gerado por [`pipeline/ingestao.py`](pipeline/ingestao.py), uma pessoa por vez.

```mermaid
erDiagram
    dim_subject ||--o{ fact_trial : "pessoa"
    dim_session ||--o{ fact_trial : "dia"
    dim_run     ||--o{ fact_trial : "bloco"
    dim_class   ||--o{ fact_trial : "movimento"

    fact_trial {
        texto   trial_id PK "ex. A04_0train_run_1_t33"
        texto   subject_id FK
        texto   session_id FK
        texto   run_id FK
        inteiro class_id FK
        inteiro trial_in_run "posição no bloco (0 a 47)"
        decimal onset_s "início da imaginação, em s"
        decimal duration_s "4,0 s"
        inteiro n_samples "1.000 medições"
        sim_nao has_artifact "tem ruído"
    }
    dim_subject {
        texto   subject_id PK "A01 a A09"
        inteiro age
        texto   sex
        texto   handedness "NULL: não está na fonte"
    }
    dim_class {
        inteiro class_id PK
        texto   class_name
        texto   body_part
        texto   paradigm
    }
    dim_session {
        texto session_id PK
        texto session_role "treino ou avaliação"
    }
    dim_run {
        texto   run_id PK
        inteiro run_number
    }
```

**Grão:** 1 linha da fato = 1 tentativa (5.184 linhas).

### Decisões

| decisão | por quê |
|---|---|
| Estrela, com cada dimensão em uma tabela só | as dimensões são pequenas (2 a 9 linhas): um join por dimensão basta |
| Chaves em texto (`A01`, `0train`, `run_0`) | a fonte é fechada e as chaves são estáveis e legíveis |
| Dado ausente fica `NULL` | a mão dominante não está na fonte; nada de valor falso como `-1` |
| Sinal fora do Parquet | só metadados e rótulos entram; o sinal fica no cache do MOABB (licença) |

### Resultado: CSV × Parquet

| mesma tabela fato | CSV | Parquet |
|---|---|---|
| Tamanho | 329,8 KiB | **54,1 KiB** (6× menor) |
| Tipos das colunas | perdidos (tudo vira texto) | guardados (inteiro, decimal, sim/não) |

---

## Tarefa 3 — Checar a qualidade

> **Pergunta:** as tabelas estão corretas e completas? O que fazer com o que está errado?

### Camadas

```mermaid
flowchart LR
    B["Bronze<br/>arquivos originais<br/>(cache do MOABB)"] --> P["Prata<br/>tabelas conferidas<br/>(data/processed)"]
    P --> O["Ouro<br/>tentativas sem ruído<br/>(data/gold)"]
    P -.->|"24 testes no dbt"| OK(["todos passam"])
```

Os testes rodam no [dbt](https://www.getdbt.com/) sobre o DuckDB, em dois arquivos:

| arquivo | o que confere |
|---|---|
| [`dbt/models/schema.yml`](dbt/models/schema.yml) | chaves únicas e não nulas, ligações entre tabelas, valores permitidos (21 testes nas tabelas de entrada, 2 no Ouro e 15 nas predições da Tarefa 4) |
| [`dbt/tests/regras_de_dominio.sql`](dbt/tests/regras_de_dominio.sql) | 11 regras do desenho do experimento: 48 tentativas por bloco e 12 por classe, 4 s e 1.000 medições por tentativa, 7,5 a 8,5 s entre tentativas, `trial_id` composto das chaves, idade plausível... |

Se uma regra falhar, a etapa `qualidade` falha e o treino não roda (Tarefa 6).

### Resultado

| verificação | resultado |
|---|---|
| Linhas repetidas | **nenhuma** (chaves únicas) |
| Campos preenchidos | **100%**, exceto mão dominante (0%) |
| Valores inválidos (11 regras) | **nenhum** |
| Tentativas com ruído | 488 de 5.184 (**9,4%**) |

### Problemas encontrados e decisões

| problema | decisão |
|---|---|
| Idade e sexo vinham vazios, mas estão na fonte | **corrigido**: a ingestão passou a ler os dois |
| A marcação de ruído era descartada | **quarentena**: as 488 tentativas ficam na Prata marcadas (`has_artifact`) e o Ouro separa as válidas |
| `onset_s` era descrito como início da tentativa | **corrigido**: é o início da imaginação (2 s depois) |
| Mão dominante 0% preenchida | **mantido** como `NULL`: não está na fonte |
| Coluna de data vazia e na tabela errada | **removida**: a fonte não traz a data |

As regras olham os metadados, não o sinal, e a marcação de ruído é dos autores; os efeitos disso e
da quarentena desigual estão nos [vieses](#vieses).

---

## Tarefa 4 — Modelos e avaliação

> **Pergunta:** só pelo sinal, um modelo sabe se a pessoa está em **repouso** ou com **intenção** de
> se mexer, mesmo em pessoas que ele **nunca viu**?

### Como

```mermaid
flowchart LR
    S["tentativa"] --> R["repouso<br/>1,5 s antes da seta"]
    S --> I["intenção<br/>1,5 a 3 s depois da seta"]
    R & I --> D{"deixa uma pessoa de fora<br/>9 rodadas"}
    D --> TR["treino<br/>7 pessoas, sem ruído"]
    D --> VA["validação<br/>a pessoa seguinte"]
    D --> TE["teste<br/>1 pessoa, tudo"]
    TR --> M["CSP + LDA<br/>× EEGNet"]
    VA -->|"escolhe a época"| M
    M --> TE
```

Em cada rodada, uma pessoa fica de fora para o teste, a seguinte na lista valida (A01 testa e A02
valida; A09 testa e A01 valida) e as outras 7 treinam. Assim **as 9 pessoas são testadas** por
modelos que nunca viram o seu sinal ([`pipeline/treino.py`](pipeline/treino.py)).

| | CSP + LDA | EEGNet |
|---|---|---|
| **Ideia** | 6 filtros espaciais que mais separam as classes pela potência do sinal (CSP) + regra linear (LDA) | rede convolucional compacta, feita para EEG |
| **Treino** | ajuste direto | 40 épocas; guarda a época de maior área ROC na validação |
| **Papel** | referência clássica de interfaces cérebro-computador | rede pequena, treina em CPU (9 rodadas em cerca de 1 h) |
| **Referência** | Ramoser et al., 2000, [doi:10.1109/86.895946](https://doi.org/10.1109/86.895946); `mne` 1.12.1 (CSP) e `scikit-learn` 1.9.1 (LDA) | Lawhern et al., 2018, [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c); `braindecode` 1.8.1 |

Os dois recebem o mesmo sinal e devolvem a probabilidade de intenção por trecho, gravada em
[`fact_prediction`](#esquema-estrela).

| escolha | por quê |
|---|---|
| Filtro 4–38 Hz, 128 medições por segundo | mantém mu e beta, onde a imaginação do movimento aparece, e tira a deriva lenta e a rede elétrica (50 Hz); 128 Hz é a taxa do artigo do EEGNet |
| Trechos de 1,5 s, iguais nas duas classes | o modelo não pode separar as classes pela duração; 1,5 s cabe antes da seta e na imaginação |
| z-score e CSP só com as 7 pessoas de treino | a pessoa de teste não entra no treino, na normalização nem na escolha da época |
| Época escolhida em **outra** pessoa (a de validação), com penalização dos pesos | evita decorar o treino |
| Ruído fora do treino e da validação, mas no teste | o modelo aprende com sinal limpo e é cobrado no sinal real |
| Métricas por pessoa de teste, resumidas entre as 9 | a unidade avaliada é **a pessoa** |
| **Wilcoxon** pareado entre as 9, com correção de **Holm** para os 6 testes | comparar os modelos com rigor |

### Resultado 1 — A validação estabiliza cedo

<img src="figuras/curvas_treino.png" width="720" alt="Perda do EEGNet e área ROC na validação por época, nas 9 rodadas">

O erro no treino (azul) cai sempre; o da validação (laranja) para de cair perto da época 15. A área
ROC na validação (direita, uma linha cinza por rodada) também estabiliza, perto de 0,86. **A época
guardada é a melhor de cada rodada na validação** (entre a 20ª e a 40ª).

### Resultado 2 — O EEGNet detecta a intenção em todas as pessoas

<img src="figuras/auc_por_pessoa.png" width="720" alt="Área ROC de cada modelo em cada pessoa de teste">

| média entre as 9 pessoas | área ROC (mín.–máx.) | acurácia | intenções detectadas | repousos detectados |
|---|---|---|---|---|
| **EEGNet** | **0,86** (0,72–0,96) | **76,8%** | 84,2% | 69,4% |
| CSP + LDA | 0,67 (0,55–0,86) | 60,1% | 60,7% | 59,4% |
| Vizinhos do CBraMod ([Tarefa 5](#tarefa-5--embeddings)) | 0,54 (0,48–0,59) | 53,1% | 65,9% | 40,4% |

- **Os três ficam acima do acaso** (área 0,50): EEGNet e CSP + LDA nas 9 pessoas, os vizinhos em 8
  (Wilcoxon, p ≤ 0,016 corrigido por Holm).
- **O EEGNet supera o CSP + LDA nas 9 pessoas** (p = 0,016 corrigido), e o CSP + LDA supera os
  vizinhos nas 9.
- **A validação prevê o teste:** área média de 0,87 na pessoa de validação e 0,86 na de teste.

### Resultado 3 — O EEGNet erra mais os repousos

<img src="figuras/matriz_confusao.png" width="720" alt="Matriz de confusão dos três modelos nas 9 pessoas de teste">

Cada linha separa os trechos de uma classe pelo que o modelo respondeu (corte 0,5); os acertos
estão na diagonal.

- **EEGNet:** 31% dos repousos viram "intenção", contra 16% das intenções que viram "repouso".
- **CSP + LDA:** o corte 0,5 não vale para todas as pessoas. Em uma, o modelo responde "intenção"
  em quase tudo (só 3% dos repousos certos); em outra, acha só 23% das intenções.
- **Nem o movimento nem o ruído pesam:** o EEGNet detecta de 82% a 86% das intenções de cada
  movimento imaginado e acerta 77,0% dos trechos sem ruído e 75,5% dos com ruído.

### Resultado 4 — Exemplos de acertos e erros

<img src="figuras/exemplos_acertos_erros.png" width="720" alt="Sinal de C3, Cz e C4 nos trechos em que o EEGNet mais acertou e mais errou">

Os quatro trechos em que o EEGNet teve mais certeza, certo ou errado (lista em
`outputs/metricas.json`, chave `exemplos_eegnet`). Cada linha mostra a tentativa inteira; a faixa
forte é o trecho que o modelo avaliou.

- **Os dois extremos vêm da mesma pessoa:** a intenção mais clara e o repouso mais confundido são
  da A09, a pior pessoa no teste (área 0,72). No repouso errado, o sinal já oscila forte antes da
  seta; para o modelo, isso parece intenção.
- **A intenção perdida é uma tentativa marcada com ruído** (A06): um desvio grande perto de 1,4 s
  invade o começo do trecho. Os autores marcaram esse ruído, e por isso a tentativa ficou fora do
  treino, mas entra no teste.
- **O acerto mais seguro de repouso** (A08) tem sinal regular nos três eletrodos, sem mudança entre
  antes e depois da seta.

### Resultado 5 — O resultado não depende da semente nem da resposta visual à seta

<img src="figuras/robustez.png" width="720" alt="Área ROC do EEGNet com 3 sementes e dos dois modelos com a janela de intenção mais tardia">

Duas checagens ([`pipeline/robustez.py`](pipeline/robustez.py), etapa opcional `robustez`) repetem as 9 rodadas:

| checagem | por quê | resultado |
|---|---|---|
| **Outras sementes** (43 e 44) | cada treino começa de pesos aleatórios | área média do EEGNet de 0,856 (semente 42), 0,861 e 0,881; nenhuma pessoa varia mais de 0,06 entre sementes |
| **Janela de intenção mais tardia** (2,0 a 3,5 s) | a seta some 1,25 s depois de aparecer, e a resposta visual a isso cai no começo da janela original (1,5 s) | EEGNet: 0,86 → 0,84, diferença não significativa (Wilcoxon, p = 0,10). CSP + LDA: 0,675 → 0,698, **subiu nas 9 pessoas** (p = 0,004) |

- **A semente original foi a de menor área:** o número reportado é conservador.
- **A resposta visual não explica o acerto:** começando 750 ms depois de a seta sumir, o EEGNet
  mantém a área e o CSP + LDA, que mede a potência do sinal em filtros espaciais, melhora em todas
  as pessoas. A informação que separa as classes dura toda a imaginação do movimento; não é um pico
  logo depois da seta.

### Resultado 6 — De onde vem o sinal: há informação motora, e os olhos explicam uma parte menor

<img src="figuras/origem_do_sinal.png" width="900" alt="Variação dos ritmos mu e beta por eletrodo e área ROC das quatro análises em cada pessoa">

O repouso é a espera antes da seta, então atenção e expectativa também mudam entre os dois trechos.
Quatro análises ([`pipeline/origem_do_sinal.py`](pipeline/origem_do_sinal.py), etapa opcional
`origem_do_sinal`) verificam de onde vem o que separa os trechos, nas mesmas 9 rodadas:

| análise | por quê | resultado |
|---|---|---|
| **Mão esquerda × mão direita, depois da seta** (CSP + LDA) | atenção e expectativa são iguais para os dois lados; separar os lados exige informação motora | área média **0,63**, 7 de 9 pessoas acima do acaso (Wilcoxon p = 0,03; p = 0,055 depois de Holm, no limite); A03 e A08 passam de 0,9, A02 e A07 ficam abaixo de 0,5 |
| **O mesmo antes da seta** | a pessoa ainda não sabe o lado: tem de dar acaso | área média **0,51**, nenhuma pessoa passa de 0,57 |
| **Repouso × intenção só com os 3 canais dos olhos** (EOG) | piscadas e movimento dos olhos mudam com a seta e vazam para o EEG | área média **0,60**, acima do acaso nas 9 pessoas (p = 0,008 depois de Holm), bem abaixo dos 0,86 do EEGNet com os 22 eletrodos |
| **Ritmos por eletrodo** (intenção − repouso) | imaginar movimento derruba a potência mu e beta sobre o córtex motor | beta cai sobre C3, Cz e C4 (cerca de −0,2 dB) e sobe atrás (Pz, POz); mu **não** cai: sobe um pouco na frente e atrás |

- **Há informação motora:** depois da seta o lado imaginado é reconhecido em pessoas novas, e antes
  dela não. Mas o efeito é fraco e desigual: em duas pessoas o modelo erra o lado mais do que acerta.
- **Os olhos carregam parte do sinal:** sozinhos chegam a 0,60. Não explicam os 0,86 do EEGNet,
  mas parte do acerto pode vir deles, e o EEGNet não foi treinado sem esse componente.
- **Os ritmos apontam em parte para o córtex motor:** a queda de beta é central, como esperado; a de
  mu não aparece na média das quatro classes (pés e língua não produzem a queda lateral típica das mãos).

### Resposta

**Sim.** O EEGNet separa repouso de intenção em pessoas que nunca viu (área 0,86 em média), e a pior
pessoa ainda fica em 0,72. O resultado se mantém com outras sementes e com uma janela que começa
depois da resposta visual à seta. O sinal tem informação motora: o lado imaginado é reconhecido
depois da seta (0,63) e não antes (0,51), e a potência beta cai sobre o córtex motor. Os olhos
explicam uma parte menor (0,60 sozinhos). A área varia entre pessoas (0,72 a 0,96); os limites do
estudo estão em [o que não se pode concluir](#o-que-não-se-pode-concluir).

**Mudança desde as Aulas 04 e 05:** antes havia uma única divisão (treino A01–A05, teste A08–A09) e
o EEGConformer chegava a 0,60. Nas mesmas duas pessoas, o EEGNet chega a 0,84 (A08) e 0,72 (A09).
Mudaram o modelo, o pré-processamento e o número de pessoas no treino (7 em vez de 5).

---

## Tarefa 5 — Embeddings

> **Pergunta:** um modelo pré-treinado em muitos sinais cerebrais (**CBraMod**) ajuda a entender a
> Tarefa 4? Há **cópias** entre treino e teste? Ele separa **repouso** de **intenção**?

### Como

```mermaid
flowchart LR
    T["trecho de 1 s<br/>repouso ou intenção"] --> C["CBraMod<br/>congelado"]
    C --> E["embedding<br/>4.400 números"]
    E --> V["10 vizinhos<br/>mais parecidos"]
    V --> Q1["cópias?"]
    V --> Q2["de quem<br/>é o vizinho?"]
    V --> Q3["votação:<br/>repouso ou intenção?"]
```

- **Embedding:** lista de números que resume o trecho. Trechos parecidos têm embeddings próximos (**vizinhos**).
- **CBraMod:** Wang et al., ICLR 2025, [arXiv:2412.07236](https://arxiv.org/abs/2412.07236), pesos
  `braindecode/cbramod-pretrained` (commit `584cdc4`). O trecho é preparado como no pré-treino:
  200 medições por segundo, filtro 0,3–75 Hz e janelas de 1 s.
- **Congelado:** os pesos não mudam, então mede só o que o modelo já sabia do pré-treino, feito sem estes dados.
- **Duas buscas exatas por cosseno** ([`pipeline/embeddings.py`](pipeline/embeddings.py)): cada trecho contra **todos** os
  outros (cópias e peso da pessoa) e cada trecho da pessoa de teste contra os trechos sem ruído das
  **7 pessoas de treino da mesma rodada** da Tarefa 4 (votação).

### Resultado 1 — Nenhuma cópia

<img src="figuras/semelhanca_vizinhos.png" width="520" alt="Histograma da semelhança com o vizinho mais parecido">

Semelhança (cosseno) de cada trecho com o vizinho mais parecido de outra tentativa. O maior valor é
**0,55**; cópia seria perto de **0,99** (linha tracejada). Nenhum par passa de 0,99 e nenhum sinal se
repete (mesmo hash). A checagem barra o pipeline: se achar uma cópia, a etapa `embeddings` falha e a
`avaliacao` não roda, para que nenhuma métrica saia inflada.

<img src="figuras/pares_vizinhos.png" width="700" alt="Espectro de um trecho ao lado do vizinho mais parecido em outra pessoa">

Inspeção dos pares de maior, mediana e menor semelhança entre pessoas diferentes (espectro em C3, Cz
e C4). Mesmo o par mais parecido (1ª fileira) junta pessoas e classes diferentes: um repouso de A08 e
uma intenção de A02.

### Resultado 2 — O modelo agrupa por pessoa, não por intenção

<img src="figuras/tsne.png" width="720" alt="Mapa t-SNE colorido por pessoa e por tipo de trecho">

Embeddings projetados em 2 dimensões (t-SNE). À esquerda, cor = pessoa: A09 (azul-claro) forma um
grupo próprio. À direita, cor = trecho: repouso e intenção se misturam.

| o vizinho é... | acaso | obtido |
|---|---|---|
| da **mesma pessoa** | 11,1% | **25,4%** (de 12,5% em A07 a 47,6% em A09) |
| da **mesma classe** | 50% | 52,3% |

### Resultado 3 — Votar pelos vizinhos fica perto do acaso

Cada trecho de teste recebe a fração dos seus 10 vizinhos que são "intenção". Área ROC média de
**0,54** (0,48 a 0,59), abaixo do CSP + LDA e do EEGNet em todas as pessoas
([Resultado 2 da Tarefa 4](#resultado-2--o-eegnet-detecta-a-intenção-em-todas-as-pessoas)).

### Resultado 4 — Com uma regressão no lugar da votação, sobe para 0,64

Uma regressão logística treinada sobre os mesmos embeddings, nas mesmas rodadas
([`pipeline/origem_do_sinal.py`](pipeline/origem_do_sinal.py)), chega a área média de **0,64**, acima do acaso nas 9
pessoas. A informação existe nos embeddings, mas espalhada: os vizinhos mais próximos são
escolhidos sobretudo pela pessoa, e a votação não a encontra.

### Resposta

- **Sem cópias:** os resultados da Tarefa 4 não foram inflados por trechos repetidos.
- **O modelo reconhece de quem é o sinal** (impressão digital cerebral): um em cada quatro vizinhos é
  da mesma pessoa. É o mesmo efeito que faz a área da Tarefa 4 variar tanto entre pessoas.
- **Reconhece pouco da intenção:** congelado e sem saber o que a pessoa fazia, chega a 0,54 votando
  pelos vizinhos e a 0,64 com uma regressão, contra 0,67 do CSP + LDA e 0,86 do EEGNet.

---

## Tarefa 6 — Mapa do pipeline

> **Objetivo:** o projeto roda sozinho, do dado bruto às figuras, e registra o que fez.

### Grafo acíclico dirigido das etapas

Cada caixa é uma etapa; a seta significa "depende de". Cilindros são fontes externas.

```mermaid
flowchart LR
    MO[("MOABB<br/>BNCI2014_001")]
    HF[("Hugging Face<br/>CBraMod")]
    ING["ingestao<br/>pipeline.ingestao"]
    QUA["qualidade<br/>dbt build · 24 testes"]
    TRE["treino<br/>pipeline.treino"]
    TES["testes_predicoes<br/>dbt test · 15 testes"]
    EMB["embeddings<br/>pipeline.embeddings"]
    AVA["avaliacao<br/>pipeline.avaliacao"]
    OUT(["outputs/metricas.json<br/>figuras/"])

    MO --> ING & TRE & EMB
    HF --> EMB
    ING -->|"data/processed"| QUA
    QUA -->|"tabelas conferidas"| TRE & EMB
    TRE -->|"data/predictions"| TES
    TES -->|"predições conferidas"| AVA
    EMB -->|"data/embeddings"| AVA
    AVA --> OUT
```

| etapa | comando | entradas | saídas | depende de |
|---|---|---|---|---|
| `ingestao` | `python -m pipeline.ingestao` | sinal (MOABB) | `data/processed/` (5 tabelas) | — |
| `qualidade` | `dbt build --exclude source:predictions` | `data/processed/` | `data/gold/`; 24 testes | `ingestao` |
| `treino` | `python -m pipeline.treino` | sinal, `fact_trial` | `models/eegnet_*.pt`, `data/predictions/` | `qualidade` |
| `testes_predicoes` | `dbt test --select source:predictions` | `data/predictions/`, `fact_trial` | 15 testes | `treino` |
| `embeddings` | `python -m pipeline.embeddings` | sinal, `fact_trial`, pesos do CBraMod | `data/embeddings/`, `figuras/pares_vizinhos.png` | `qualidade` |
| `avaliacao` | `python -m pipeline.avaliacao` | tabelas das camadas Prata e Ouro, predições, vizinhos | `outputs/metricas.json`, 8 figuras | `testes_predicoes`, `embeddings` |
| `robustez` (opcional) | `python -m pipeline.robustez` | sinal, `fact_trial`, `fact_prediction` | `outputs/robustez.json`, `figuras/robustez.png` | `treino` |
| `origem_do_sinal` (opcional) | `python -m pipeline.origem_do_sinal` | sinal com EOG, `fact_trial`, vetores do CBraMod | `outputs/origem_do_sinal.json`, `figuras/origem_do_sinal.png` | `embeddings` |

Os 39 testes do dbt rodam em dois momentos: os das tabelas de entrada **antes** de treinar (dado
ruim não chega ao modelo) e os da tabela de predições **depois**, porque ela só existe após o treino.

### Orquestração

Um script só com a biblioteca padrão do Python ([`run_pipeline.py`](run_pipeline.py)) faz o papel
do orquestrador: **coordena** (ordem e falhas) e **registra** (o que rodou, com quê e o que saiu).

```powershell
uv run python run_pipeline.py                        # tudo, na ordem do grafo
uv run python run_pipeline.py embeddings avaliacao   # refaz só as etapas nomeadas
uv run python run_pipeline.py robustez              # etapa opcional (~3,5 h), só quando nomeada
uv run python run_pipeline.py origem_do_sinal       # etapa opcional (~2 min): de onde vem o sinal
```

| função | como |
|---|---|
| Ordem | o grafo acíclico dirigido das etapas é declarado em um dicionário; a ordem sai da ordenação topológica (`graphlib`) |
| Falha | a etapa fica `falhou` se sair com erro **ou** não gravar saída nova; as que dependem dela ficam `nao_rodou`; as outras seguem |
| Reprocessar | basta nomear as etapas; o resto vale o que já está no disco |
| Registro | um JSON por etapa em `outputs/execucoes/`, com `sha256` de cada entrada e saída |

**Por que não Airflow ou Dagster:** são 6 etapas em lote, rodadas uma vez, em uma máquina. Agenda,
retentativas e a infraestrutura deles não seriam usadas, e o Airflow não roda direto no Windows (exigiria
Docker). O painel abaixo cobre o que faltaria: ver o grafo das etapas, rodar a partir de uma etapa e acompanhar.

### Painel ao vivo

```powershell
uv run python painel.py    # e abrir http://localhost:8000
```

A página ([`painel.html`](painel.html)) desenha o grafo das etapas a partir do próprio
`run_pipeline.py`, com o estado e a duração de cada uma, a área ROC média e o log, tudo lido da
última execução registrada em `outputs/execucoes/`. O servidor ([`painel.py`](painel.py)) usa só a
biblioteca padrão e atende apenas em `localhost`.

- **Ver:** clicar numa etapa mostra o resultado dela, as figuras do dado que ela produziu (o sinal
  na ingestão, os testes do dbt ✔ ou ✖, as curvas no treino, o t-SNE nos embeddings, a área ROC na
  avaliação...) e o log, ao vivo durante a execução; comando, entradas, saídas e `sha256` ficam em
  "Detalhes técnicos".
- **Rodar:** no topo, **Executar pipeline completo**, **Executar sem treino** (usa os modelos
  gravados) e **Interromper** (o registro da etapa em andamento fica `interrompido`). Em cada etapa:
  executar só ela, a partir dela (com as dependentes) ou até ela (com o que ela precisa antes).
- **Desatualizada:** quando o `sha256` de alguma entrada difere do da última execução ok, a etapa
  diz qual arquivo mudou e destaca "executar a partir desta".

Rodar pelo painel regrava `outputs/execucoes/`; `git restore outputs/execucoes` volta aos registros
versionados.

### Testes do código

```powershell
uv run python -m unittest -v
```

16 testes ([`tests/test_projeto.py`](tests/test_projeto.py)) do que não depende do sinal: a divisão
(cada pessoa testada uma vez, sem sobreposição), a correção de Holm, a montagem da tabela fato e a
marcação de ruído, a regra que barra cópias entre tentativas, o orquestrador (falha bloqueia só as
dependentes, saída ausente ou antiga conta como falha, etapa opcional só roda quando pedida, grafo
válido) e os números deste README, que precisam bater com `outputs/metricas.json` e
`outputs/origem_do_sinal.json`. Rodam em 3 s.

### Registro de uma execução completa

Execução do zero em 26/11/2026 (Windows 11, Python 3.12.13, só CPU), com `data/`, `models/`,
`figuras/` e `outputs/metricas.json` apagados antes (o sinal e os pesos do CBraMod já estavam no
cache; os resultados da etapa opcional `robustez` foram mantidos). Os registros dessa execução
estão no commit `5401d3a`:

| etapa | status | início | duração |
|---|---|---|---|
| `ingestao` | ok | 00:26:26 | 1 min 11 s |
| `qualidade` | ok | 00:27:37 | 11 s |
| `treino` | ok | 00:27:48 | 1 h 03 min 56 s |
| `embeddings` | ok | 01:31:44 | 3 min 32 s |
| `testes_predicoes` | ok | 01:35:17 | 10 s |
| `avaliacao` | ok | 01:35:26 | 29 s |
| `robustez` (opcional, rodada à parte em 25/11) | ok | 20:14:31 | 3 h 31 min 38 s |

**Reproduziu as execuções anteriores byte a byte:** as predições, os modelos, `metricas.json` e as
figuras saíram idênticos aos da execução de 25/11. O campo `commit` dos registros diz
`a999285+alteracoes`: o código rodado ainda não estava em um commit.

**Reexecuções depois dela:** `embeddings` e `avaliacao` (30/11 e 01/12), depois da regra que barra
cópias e da revisão do código, e `qualidade` e `testes_predicoes` (01/12), depois que
`dbt/dbt_project.yml` entrou nas entradas. As saídas saíram idênticas byte a byte. Os registros em
[`outputs/execucoes/`](outputs/execucoes/) são os dessas reexecuções, e os de `ingestao`, `treino`
e `robustez` continuam os da tabela acima. No painel, `robustez` aparece desatualizada porque
importa de `pipeline/avaliacao.py`, que mudou; o que ela usa de lá não mudou. A etapa opcional
`origem_do_sinal` foi criada e rodada em 01/12 (1 min 26 s).

**Teste de falha:** coberto pelos testes do código (`test_falha_bloqueia_so_as_dependentes`): com
uma etapa saindo com erro, ela fica `falhou`, a que depende dela fica `nao_rodou` (motivo:
`depende de ['b']`) e a independente roda.

Cada registro guarda também o comando, a semente, o commit do código, a versão do Python e o
sistema. Consultam-se como qualquer tabela:

```sql
SELECT etapa, status, duracao_s, commit
FROM read_json_auto('outputs/execucoes/*.json') ORDER BY inicio;
```

### Versões

| item | versão |
|---|---|
| Dados | BCI Competition IV 2a, `BNCI2014_001` pelo `moabb==1.7.2` |
| Bibliotecas | fixadas em [`pyproject.toml`](pyproject.toml) e travadas em [`uv.lock`](uv.lock); Python 3.12 |
| Modelos treinados | EEGNet do `braindecode==1.8.1` e CSP + LDA do `mne` e `scikit-learn`, semente 42; a versão vai em cada linha de `fact_prediction` (`model_version`) |
| Modelo pré-treinado | `braindecode/cbramod-pretrained` no commit `584cdc4` do Hugging Face |

---

## Limitações do projeto

Os números vêm de [`outputs/metricas.json`](outputs/metricas.json) e
[`outputs/origem_do_sinal.json`](outputs/origem_do_sinal.json).

### Vieses

| viés | de onde vem | efeito |
|---|---|---|
| **Amostra** | 9 voluntários saudáveis, só 2 dias cada, sem mão dominante registrada | nada garante que o sinal de um paciente com AVC, ELA ou lesão medular se comporte igual, nem que o modelo valha semanas depois |
| **Laboratório** | tentativas curtas, com hora marcada, pessoa parada e olhando a tela | no uso real a pessoa se mexe, se distrai e decide sozinha quando agir; o acerto tende a ser menor |
| **Definição de "repouso"** | o repouso é a espera antes da seta, com a cruz na tela | o modelo pode aprender "antes × depois do aviso"; **testado em parte** no [Resultado 6](#resultado-6--de-onde-vem-o-sinal-há-informação-motora-e-os-olhos-explicam-uma-parte-menor): há informação motora, mas não se sabe quanto dos 0,86 vem dela |
| **Resposta visual à seta** | a seta fica 1,25 s na tela; a janela de intenção começa em 1,5 s | **testado** no [Resultado 5](#resultado-5--o-resultado-não-depende-da-semente-nem-da-resposta-visual-à-seta): com a janela mais tardia o acerto se mantém |
| **Olhos e atenção** | piscadas, movimento dos olhos e atenção à tela aparecem no EEG | **testado** no Resultado 6: os olhos sozinhos chegam a 0,60; o EEGNet não foi treinado sem esse componente |
| **Ruído** | a marcação é dos autores, e os testes de qualidade olham as tabelas, não o sinal | um eletrodo ruim passaria; a quarentena tira 24,7% das tentativas de A06 e só 3,8% das de A01, desequilibrando as classes no treino |
| **Regra diferente no teste** | treino e validação sem ruído; teste com tudo | escolha proposital (uso real); o acerto nos trechos com ruído é quase o mesmo (EEGNet: 75,5% × 77,0%) |

### Limites de generalização

- **9 pessoas no total.** Cada pessoa é testada uma vez, por modelos treinados nas outras 7. A
  média (área 0,86 no EEGNet) resume 9 números, e eles variam muito (0,72 a 0,96): uma pessoa nova
  pode ficar fora dessa faixa.
- **Os testes estatísticos têm pouca força.** Com 9 pessoas, o menor p possível no Wilcoxon é 0,004;
  só diferenças que aparecem em quase todas as pessoas chegam a ser significativas. Diferenças
  pequenas (por movimento imaginado, por ruído) não seriam detectadas.
- **Três sementes, uma configuração.** As sementes variaram (Resultado 5); filtro, tamanho da
  janela e arquitetura, não.
- **O corte 0,5 não serve para todos.** A área ROC não depende do corte, mas a acurácia sim: no
  CSP + LDA, o mesmo corte faz uma pessoa receber "intenção" em quase tudo e outra quase nunca. Uso
  real exigiria calibrar o corte em cada pessoa.
- **A nota do modelo não é probabilidade.** Não foi calibrada: 0,8 não quer dizer 80% de chance.
- **Um equipamento, um laboratório.** 22 eletrodos, 250 Hz, mesma montagem. Outro equipamento não
  foi testado.

### O que não se pode concluir

| não se pode dizer que... | por quê |
|---|---|
| o modelo detecta **só** intenção motora | há informação motora, mas fraca e desigual entre pessoas; os olhos também contribuem, e não se sabe quais eletrodos e ritmos o EEGNet usa |
| o método serve para pacientes ou para uso clínico | só há voluntários saudáveis, em laboratório, com o momento da tentativa marcado pela tela |
| o modelo funciona bem em qualquer pessoa nova | a área vai de 0,72 a 0,96 entre as 9; com tão poucas pessoas, a faixa real pode ser maior |
| o EEGNet é melhor que o CSP + LDA em geral | ganhou nas 9 pessoas e com 3 sementes, mas com um filtro e uma arquitetura; outra configuração do CSP + LDA (mais filtros, outra faixa) não foi testada |
| o CBraMod não serve para esta tarefa | só foi testado congelado, com votação de vizinhos (0,54) e com uma regressão (0,64); com ajuste fino o resultado pode ser outro |
| não há vazamento nenhum | a pessoa de teste nunca entra no treino e não há trechos copiados; outros caminhos, como a ordem das tentativas, não foram testados |
| o sinal identifica uma pessoa | 25,4% dos vizinhos são da mesma pessoa (acaso: 11,1%): é um indício de "impressão digital", não um teste de reidentificação |
| o tipo de movimento ou o ruído não importam | a diferença foi pequena (82% a 86% das intenções detectadas por movimento), mas com 9 pessoas o teste tem pouca força para achar uma |

### Reprodução

- **Mesmo ambiente, mesmo resultado.** Sementes fixas e CPU: duas execuções do zero deram os mesmos
  números. Entre versões de biblioteca, sistemas ou processadores diferentes, os pesos treinados
  podem mudar nas últimas casas e alterar algum número. Por isso os modelos, as predições e o
  registro da execução ficam no repositório.
- **Dados fora do repositório.** A licença (CC BY-ND 4.0) impede redistribuir o sinal e os vetores de
  embedding. A reprodução depende de o MOABB e o Hugging Face continuarem servindo os arquivos.
- **Sem modo de amostra:** não há execução rápida com poucas pessoas; o treino leva cerca de 1 h em CPU.
- **Etapas em sequência:** `treino` e `embeddings` poderiam rodar em paralelo; o ganho seria de ~3 min.
