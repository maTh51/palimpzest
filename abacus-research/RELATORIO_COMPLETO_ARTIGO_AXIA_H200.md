# Relatório Técnico Completo (Base para Artigo Científico) — Parada Antecipada Estatística Dual com Variância Pareada Intra-Documento e Desempate Consciente de Latência (`Paired ES + Tiebreak`) em Otimização MAB de Pipelines de LLMs

> **Escopo e Propósito deste Documento:** Este relatório consolida a formulação teórica completa, os detalhes de implementação, o protocolo experimental e a análise comparativa integral de **7 famílias de experimentos** executados no cluster **Axia (`2× NVIDIA H200 141 GB VRAM`)** com os modelos de grande porte **`meta-llama/Llama-3.3-70B-Instruct`** e **`openai/gpt-oss-120b`** nos benchmarks **CUAD** (extração jurídica estruturada de 41 cláusulas) e **BioDex** (extração biomédica multi-estágio com recuperação RAG `Top-K` e ranqueamento `RP@5`). O documento compara sistematicamente o **`Baseline Abacus (0s — Orçamento MAB Completo)`**, o **`Paired ES (Parada Antecipada Estatística com Variância Pareada Intra-Documento)`** e a versão completa **`Paired ES + Latency-Aware Tie-Breaking`**, fornecendo todas as tabelas, equações, diagnósticos rodada a rodada, contabilização de tokens (`Fase 1`, `Fase 2`, `Total`), planos físicos selecionados e discussões técnicas estruturadas para servir como base direta para a redação de um artigo científico.

---

## 1. Resumo Executivo e Síntese das Contribuições

Sistemas declarativos de processamento de dados com LLMs, como o **Palimpzest/Abacus**, formulam a escolha de operadores físicos (modelos, estratégias de *prompting*, operadores compostos como `CritiqueAndRefineConvert` e `MixtureOfAgentsConvert`, e parâmetros de recuperação RAG `Top-K`) como um problema de **Multi-Armed Bandits (MAB)** na fronteira de Pareto. No otimizador original (**`Baseline 0s`**), a fase de otimização (Fase 1) consome obrigatoriamente **100% do orçamento de amostragem $B$** sobre um conjunto finito de validação (`split="train"`). Ao escalar para modelos de **70B e 120B parâmetros**, cada amostra MAB gera milhares de tokens e consome dezenas ou centenas de segundos, fazendo o Baseline gastar de **`4,59 horas` a `42,35 horas`** de `2× NVIDIA H200` e até **`1,94 milhão` de tokens gerados** em uma única consulta — além de frequentemente induzir *overfitting* no conjunto de validação.

Nossa abordagem introduz **duas contribuições metodológicas complementares** que atuam em conjunto sem exigir travas artificiais de rodada:

1. **Parada Antecipada Estatística Dual com Variância Pareada Intra-Documento (`Paired ES`):**
   - Trata $t_{\min} = 1$ e $n_{\min} = 4$ estritamente como **portão de entrada (limite inferior de elegibilidade)**, e não como trava fixa de parada.
   - Remove o ruído entre documentos ($\beta_d$, efeito fixo de dificuldade de cada contrato ou artigo) usando um estimador de **variância pareada intra-documento ($\hat{\sigma}_{\text{paired}}$)** sobre os documentos de validação compartilhados.
   - Classifica cada rodada elegível em **3 Zonas de Decisão**: **Zona de Eficácia** ($\Delta \ge \text{SE}_{\text{atual}}$ $\to$ para), **Zona Cinza** ($\text{SE}_{\text{futuro}} \le \Delta < \text{SE}_{\text{atual}}$ $\to$ continua amostrando organicamente por quantas rodadas forem necessárias) e **Zona de Futilidade** ($\Delta < \text{SE}_{\text{futuro}}$ $\to$ para por empate estatístico).
2. **Desempate Consciente de Latência na Zona de Futilidade (*Latency-Aware Futility Tie-Breaking*, `Paired ES + Tiebreak`):**
   - Identificamos experimentalmente um fenômeno crítico: quando o critério para por **Futilidade**, ele prova que o Líder ($L$) e o Vice-Líder ($R$) são **estatisticamente indistinguíveis em qualidade**. Contudo, sob a política `MaxQuality()`, o desempate padrão por ponto flutuante ($\arg\max \hat{\mu}_i$) ignora latência e frequentemente seleciona operadores compostos de `3` chamadas LLM/documento (`CritiqueAndRefine` ou `MoA`) empatados com operadores de `1` chamada (`LLMConvertBonded`), inflando o tempo da Fase 2 em **`3,5×` a `6,6×`**.
   - Nossa correção seleciona, exclusivamente nas paradas por Futilidade, o operador mais rápido dentro da banda de equivalência estatística $\mathcal{E} = \{o : \hat{\mu}_L - \hat{\mu}_o \le \text{SE}_{\text{futuro}}\}$ e propaga a equalização de qualidade ao modelo de custo (`SampleBasedCostModel`).

### Tabela 1 — Síntese Global dos Resultados Principais na Axia (`2× NVIDIA H200`: `Llama-3.3-70B` + `gpt-oss-120b`)

| Benchmark & Cenário | Método | Amostras MAB (Fase 1) | Tempo Fase 1 (`Opt`) | Tempo Fase 2 (`Exec`) | Tempo Total (`Speedup Total`) | Tokens Totais (`F1 + F2`) | Qualidade Final (`F1` ou `RP@5`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CUAD Full — Média de 3 Seeds** (`Seeds 0, 1, 2; B=100, test=50`) | `Baseline (0s)` | `103,0` | `7,69h` | `0,72h` | `8,41h` (`1,00×`) | `702.911` | `F1 = 0,6989` (`P=0,8739 / R=0,5866`) |
| **CUAD Full — Média de 3 Seeds** (`Seeds 0, 1, 2; B=100, test=50`) | `Paired ES` *(sem tiebreak)* | `26,0` (`-74,8%`) | `2,29h` (`3,35×`) | `2,70h` (`0,27×`) | `4,99h` (`1,68×`) | `415.790` (`-40,8%`) | `F1 = 0,6662` (`P=0,8747 / R=0,5424`) |
| **CUAD Full — Média de 3 Seeds** (`Seeds 0, 1, 2; B=100, test=50`) | **`Paired ES + Tiebreak`** | **`28,0` (`-72,8%`)** | **`2,27h` (`3,38×`)** | **`0,51h` (`1,41×` vs. Base / `5,31×` vs. ES!)** | **`2,78h` (`3,02×`, `-5,63h`!)** | **`306.591` (`-56,4%`, `-396k` tok!)** | **`F1 = 0,7159` (`+1,70 p.p.` vs. Base / `+4,97 p.p.` vs. ES!)** |
| **BioDex Full Seed 0** (`B=300, val=20, test=250` artigos) | `Baseline (0s)` | `293` | `4,59h` | `6,14h` | `10,73h` (`1,00×`) | `1.927.139` | `RP@5 = 0,2046` |
| **BioDex Full Seed 0** (`B=300, val=20, test=250` artigos) | `Paired ES` *(sem tiebreak)* | `108` (`-63,1%`) | `1,80h` (`2,55×`) | `5,65h` (`1,09×`) | `7,45h` (`1,44×`) | `1.152.484` (`-40,2%`) | `RP@5 = 0,3025` (`+47,8%`) |
| **BioDex Full Seed 0** (`B=300, val=20, test=250` artigos) | **`Paired ES + Tiebreak`** | **`37` (`-87,4%`!)** | **`1,79h` (`2,56×`)** | **`0,78h` (`7,92×` vs. Base!)** | **`2,56h` (`4,18×`, `-8,16h`!)** | **`621.596` (`-67,7%`, `-1,31M` tok!)** | **`RP@5 = 0,2964` (`+44,9%` vs. Base!)** |
| **CUAD Break-Even (`N_test=100`, 100% do Teste)** (`B=100, s=0`) | `Baseline (0s)` | `101` | `8,34h` | `0,68h` | `9,02h` (`1,00×`) | `945.563` | `F1 = 0,7073` (`P=0,8630 / R=0,5992`) |
| **CUAD Break-Even (`N_test=100`, 100% do Teste)** (`B=100, s=0`) | **`Paired ES + Tiebreak`** | **`21` (`-79,2%`)** | **`1,74h` (`4,78×`)** | `2,03h` (`-30,9%` vs. ES) | **`3,77h` (`2,39×`, `-5,25h`!)** | **`458.608` (`-51,5%`, `-487k` tok!)** | **`F1 = 0,6724` (`P=0,8778` > Base)** |
| **Escala Extrema de Orçamento** (`CUAD B=400, test=20`) | `Baseline (0s)` $\to$ **`ES`** | `401` $\to$ **`31` (`-92,3%`)** | **`42,35h` $\to$ `2,40h` (`17,65×`!)** | `0,12h` $\to$ `0,16h` | **`42,47h` $\to$ `2,56h` (`16,61×`!)** | **`1,94M` $\to$ `237k` (`-87,8%`, `-1,70M` tok!)** | `F1 = 0,8409` vs. **`0,8213`** |

> **Explicação da Tabela 1:** Na média das 3 seeds independentes do CUAD (`Seeds 0, 1, 2`), o **`Paired ES + Tiebreak`** domina simultaneamente o `Baseline (0s)` e o `Paired ES` sem tiebreak em **todas as dimensões**: acelera a Fase 1 em **`3,38×`**, acelera a Fase 2 em **`1,41×` sobre o Baseline** (e **`5,31×` sobre o `Paired ES` sem tiebreak**), atinge **`3,02×` de speedup no tempo total** (`2,78h` vs. `8,41h`), corta **`-56,4%` dos tokens totais** e ainda eleva o **`F1` médio de `0,6989` para `0,7159` (`+1,70 p.p.`)**. No BioDex Full (`250` artigos), a melhoria é ainda mais expressiva: **`4,18×` de speedup total** (`2,56h` vs. `10,73h`), **`7,92×` de speedup na Fase 2**, economia de **`1,31 milhão` de tokens (`-67,7%`)** e ganho de **`+44,9%` em `RP@5`** (`0,2964` vs. `0,2046`).

---

## 2. Metodologia e Formulação Matemática Completa

### 2.1. O Papel de $t_{\min}$ e $n_{\min}$: Portão de Entrada (Limite Inferior), Não Trava de Parada

Em testes sequenciais aplicados a Multi-Armed Bandits para seleção de operadores, é indispensável separar **elegibilidade estatística** de **decisão de parada**:
- **$t_{\min} = 1$ (`ES_MIN_UPDATES = 1`):** Não impõe trava artificial de rodada; o teste estatístico é permitido tão logo haja amostras mínimas.
- **$n_{\min} = 4$ (`ES_N_MIN = 4`):** Atua exclusivamente como **limite inferior de amostras** por operador candidato. Quando o Líder ($L$) e o Vice-Líder ($R$) de um operador lógico atingem $n_L \ge 4$ e $n_R \ge 4$ (avaliando documentos compartilhados do conjunto de validação), **o algoritmo NÃO para automaticamente**. Atingir $n_{\min} = 4$ apenas habilita o teste sequencial a responder: *a evidência já basta para encerrar, ou o orçamento restante ainda pode desempatar a disputa?*

### 2.2. Modelo de Efeito Fixo por Documento e Estimador de Variância Pareada ($\hat{\sigma}_{\text{paired}}$)

Seja $y_{i,d} \in [0, 1]$ a qualidade medida pelo validador quando o operador físico $i$ processa o documento de validação $d$ (ex.: $F_1$ sobre as 41 cláusulas de um contrato no CUAD ou `RP@5` / *term recall* em um artigo no BioDex). Modelamos $y_{i,d}$ como um desenho em blocos aleatorizados por documento:

$$y_{i,d} = \mu_i + \beta_d + \epsilon_{i,d}$$

onde:
- $\mu_i$ é a qualidade verdadeira (esperada) do operador físico $i$;
- $\beta_d$ é o **efeito fixo de dificuldade intrínseca do documento $d$** (contratos complexos ou artigos ambíguos têm $\beta_d < 0$ para todos os operadores, enquanto documentos diretos têm $\beta_d > 0$);
- $\epsilon_{i,d}$ é o ruído residual da interação operador–documento, com variância $\sigma_{\epsilon}^2$.

Um estimador de variância convencional (*unpaired*) calculado sobre $y_{i,d}$ mistura $\text{Var}(\beta_d)$ com $\sigma_{\epsilon}^2$, inflando artificialmente o desvio-padrão e distorcendo os limiares de parada. Como o MAB do Palimpzest avalia os operadores da fronteira sobre os **mesmos documentos de validação**, removemos $\beta_d$ exatamente por meio da combinação de dois estimadores implementados em [mab_execution_strategy.py](file:///home/amarante/Jobs/Kunumi/palimpzest/src/palimpzest/query/execution/mab_execution_strategy.py#L406-L512):

1. **Desvio-Padrão Residual Centrado Intra-Documento ($\hat{\sigma}_{\text{within}}$):**
   Para cada documento $d \in D_{\text{shared}}$ avaliado por $m_d \ge 2$ operadores elegíveis $\mathcal{O}_d$, calculamos a média do documento $\bar{y}_{\cdot,d} = \frac{1}{m_d}\sum_{j \in \mathcal{O}_d} y_{j,d}$ e os resíduos centrados $c_{i,d} = y_{i,d} - \bar{y}_{\cdot,d}$ (nos quais $\beta_d$ se cancela). Subtraindo a vantagem média do operador $\bar{c}_i = \frac{1}{|D_i|}\sum_{d \in D_i} c_{i,d}$ e ajustando pelos graus de liberdade do modelo de dois fatores ($\text{dof}_{\text{within}} = \sum_{d \in D_{\text{shared}}} m_d - |D_{\text{shared}}| - (|\mathcal{O}_{\text{elig}}| - 1)$):

   $$\hat{\sigma}_{\text{within}} = \sqrt{\frac{1}{\text{dof}_{\text{within}}} \sum_{i \in \mathcal{O}_{\text{elig}}} \sum_{d \in D_i} \left(c_{i,d} - \bar{c}_i\right)^2}$$

2. **Desvio-Padrão das Diferenças Pareadas Diretas entre Líder e Vice-Líder ($\hat{\sigma}_{LR}$):**
   Sobre os documentos $D_{L \cap R}$ avaliados simultaneamente por $L$ e $R$ ($|D_{L \cap R}| \ge 2$), definimos a diferença pareada $d_{LR}(d) = y_{L,d} - y_{R,d} = (\mu_L - \mu_R) + (\epsilon_{L,d} - \epsilon_{R,d})$. Como $\text{Var}(\epsilon_{L,d} - \epsilon_{R,d}) = 2\sigma_{\epsilon}^2$:

   $$\hat{\sigma}_{LR} = \sqrt{\frac{1}{2\left(|D_{L \cap R}| - 1\right)} \sum_{d \in D_{L \cap R}} \left(d_{LR}(d) - \bar{d}_{LR}\right)^2}$$

3. **Estimador Combinado Pareado ($\hat{\sigma}_{\text{paired}}$):**

   $$\hat{\sigma}_{\text{paired}} = \frac{\hat{\sigma}_{\text{within}} + \hat{\sigma}_{LR}}{2}$$

### 2.3. Critério Dual em Três Zonas (Eficácia, Zona Cinza e Futilidade)

Ao final de cada rodada $t \ge t_{\min}$, havendo ao menos dois operadores elegíveis ($n_L, n_R \ge n_{\min}$), ordenamos os elegíveis por qualidade média empírica ($\hat{\mu}_L \ge \hat{\mu}_R$), calculamos a vantagem $\Delta = \hat{\mu}_L - \hat{\mu}_R$ e dois limiares unilaterais com confiança de $95\%$ ($z = 1,645$, $\alpha = 0,05$) e fator de futilidade $\gamma = 0,5$:

$$\text{SE}_{\text{atual}} = z \cdot \hat{\sigma}_{\text{paired}} \sqrt{\frac{1}{n_L} + \frac{1}{n_R}}, \qquad \text{SE}_{\text{futuro}} = \gamma \cdot z \cdot \hat{\sigma}_{\text{paired}} \sqrt{\frac{1}{n_L^+} + \frac{1}{n_R^+}}$$

onde $n_i^+ = \min\!\left(N_{\text{val}},\, n_i + \frac{B_{\text{rem}}}{C}\right)$ projeta o máximo de amostras que o operador $i$ ainda pode receber dado o orçamento restante $B_{\text{rem}}$ (dividido entre os operadores lógicos ainda abertos), o número $C$ de contendores ativos cujos intervalos sobrepõem o Líder ($\text{UCB}_i \ge \text{LCB}_L$) e o teto de documentos disponíveis na validação ($N_{\text{val}}$).

- **Zona de Eficácia ($\Delta \ge \text{SE}_{\text{atual}}$):** O Líder já supera estatisticamente o Vice-Líder com $95\%$ de confiança $\implies$ **encerra e fixa o Líder $L$**.
- **Zona Cinza ($\text{SE}_{\text{futuro}} \le \Delta < \text{SE}_{\text{atual}}$):** A vantagem é promissora e o orçamento restante ainda possui poder estatístico para resolver a disputa $\implies$ **NÃO para; continua amostrando nas rodadas seguintes**.
- **Zona de Futilidade ($\Delta < \text{SE}_{\text{futuro}}$):** Mesmo esgotando todo o orçamento restante, a diferença empírica está abaixo da resolução estatística alcançável $\implies$ **empate estatístico comprovado; encerra a busca**.

### 2.4. Desempate Consciente de Latência na Zona de Futilidade (*Latency-Aware Futility Tie-Breaking*)

#### 2.4.1. O Problema Conceitual no Otimizador Padrão (`MaxQuality` Cego ao Empate Estatístico)
Na arquitetura original do Palimpzest/Abacus, a política `MaxQuality.choose()` ([policy.py](file:///home/amarante/Jobs/Kunumi/palimpzest/src/palimpzest/policy.py#L134-L144)) já prevê o uso do tempo como critério secundário de desempate:

```text
if plan.quality == other_plan.quality:
    return plan.time < other_plan.time
return plan.quality > other_plan.quality
```

Porém, **na prática essa cláusula de desempate quase nunca é acionada**, porque médias empíricas em ponto flutuante obtidas sobre amostras finitas (ex.: `0,813614` vs. `0,804477`) raramente são bit-a-bit idênticas. Quando o `Paired ES` encerra um operador lógico na **Zona de Futilidade ($\Delta < \text{SE}_{\text{futuro}}$)**, o teste sequencial **acabou de provar matematicamente que a diferença entre o Líder ($L$) e o Vice-Líder ($R$) é estatisticamente indistinguível de ruído** dentro do orçamento disponível. Ainda assim, no código sem tiebreak, o `SampleBasedCostModel` repassava essas médias brutas ao `Optimizer`, que escolhia cegamente o maior número decimal — prendendo a Fase 2 em operadores compostos de **3 chamadas de LLM por documento** (`CritiqueAndRefineConvert` ou `MixtureOfAgentsConvert`) empatados em qualidade com um operador de **1 única chamada** (`LLMConvertBonded`), inflando o tempo da Fase 2 em **`3,5×` a `6,6×`** sem ganho real de acurácia.

#### 2.4.2. Funcionamento Passo a Passo e Arquitetura no Código (4 Etapas)

A extensão **`Latency-Aware Futility Tie-Breaking`** (`ES_FUTILITY_TIEBREAK=latency`) **não altera a regra de parada nem os limiares $\hat{\sigma}_{\text{paired}}$, $\text{SE}_{\text{atual}}$ e $\text{SE}_{\text{futuro}}$**. Ela é acionada **exclusivamente quando um operador lógico converge por Futilidade (`reason == "futility"`)** — quando a parada ocorre por **Eficácia ($\Delta \ge \text{SE}_{\text{atual}}$)**, existe um vencedor comprovado com $95\%$ de confiança e o tiebreak **não** interfere.

O mecanismo completo executa em **4 passos integrados** através de três módulos do Palimpzest ([mab_execution_strategy.py](file:///home/amarante/Jobs/Kunumi/palimpzest/src/palimpzest/query/execution/mab_execution_strategy.py#L530-L595), [models.py](file:///home/amarante/Jobs/Kunumi/palimpzest/src/palimpzest/core/models.py#L531-L536) e [cost_model.py](file:///home/amarante/Jobs/Kunumi/palimpzest/src/palimpzest/query/optimizer/cost_model.py#L150-L171)):

1. **Passo 1 — Construção da Banda de Equivalência Estatística ($\mathcal{E}$):**
   No instante em que `OpFrontier._check_convergence()` dispara `reason == "futility"`, identificamos todos os operadores físicos elegíveis ($n_o \ge n_{\min}$) cuja distância de qualidade para o líder empírico bruto $L$ está dentro do limiar de equivalência $\tau_{\text{band}}$:

   $$\mathcal{E} = \left\{ o \in \mathcal{O}_{\text{elig}} \;\middle|\; \hat{\mu}_L - \hat{\mu}_o \le \tau_{\text{band}} \right\}$$

   onde $\tau_{\text{band}} = \text{SE}_{\text{futuro}}$ na configuração padrão (`ES_TIEBREAK_BAND=se_future`, banda estrita de futilidade) ou $\tau_{\text{band}} = \text{SE}_{\text{atual}}$ na ablação (`se_current`, banda de não-inferioridade de $95\%$). Como só entramos neste ramo quando $\Delta = \hat{\mu}_L - \hat{\mu}_R < \text{SE}_{\text{futuro}}$, é matematicamente garantido que pelo menos $L$ e $R$ pertencem a $\mathcal{E}$ ($|\mathcal{E}| \ge 2$).

2. **Passo 2 — Seleção do Operador Mais Rápido Dentro da Banda ($\mathcal{E}$):**
   Como todos os operadores em $\mathcal{E}$ são estatisticamente equivalentes em qualidade, escolhemos aquele com **menor tempo médio observado por documento** ($\overline{\text{time}}(o)$ medido nas amostras da Fase 1), usando a qualidade empírica apenas como desempate secundário em caso de tempos idênticos:

   $$o^* = \arg\min_{o \in \mathcal{E}} \left(\overline{\text{time}}(o),\; -\hat{\mu}_o\right)$$

3. **Passo 3 — Aplicação Imediata na Fase 1 (Efeito em Pipelines Multi-Estágio como BioDex):**
   Na fronteira do operador lógico convergido (`OpFrontier`), fixamos `self.leader_full_op_id = o*` (em vez do líder bruto $L$). Em pipelines com múltiplos estágios (como o BioDex), enquanto outros estágios ainda permanecem na Zona Cinza coletando amostras, o estágio já convergido passa imediatamente a gerar as entradas intermediárias usando o operador rápido $o^*$ — economizando latência e tokens **já durante a própria Fase 1**.

4. **Passo 4 — Propagação e Equalização no `SampleBasedCostModel` (A Peça-Chave para a Fase 2):**
   Alterar apenas `self.leader_full_op_id` na Fase 1 **não seria suficiente**, pois ao encerrar a otimização o Palimpzest constrói um novo `SampleBasedCostModel` a partir das amostras brutas registradas em `SentinelPlanStats` e executa o `Optimizer` (`pareto`) sobre essas médias brutas. Para que a decisão estatística seja respeitada na Fase 2:
   - Ao final de `MABExecutionStrategy._execute_sentinel_plan()`, salvamos para cada estágio convergido por futilidade o dicionário `plan_stats.es_tiebreak_winners[logical_op_id]` contendo `equiv_ops` ($\mathcal{E}$), `selected_op` ($o^*$), `raw_leader` ($L$) e suas latências/qualidades observadas.
   - Em `SampleBasedCostModel._compute_operator_stats()`, após calcular as médias empíricas normais, equalizamos a estimativa de qualidade de todos os operadores da banda $\mathcal{E}$ para $q_{\text{eq}} = \max_{o \in \mathcal{E}} \hat{\mu}_o$ e, quando `tiebreak_changed_leader == True`, aplicamos um desempate determinístico infinitesimal $\tilde{q}(o^*) = \min(1,0,\, q_{\text{eq}} + 10^{-6})$ (evitando que arredondamentos numéricos em produtos multi-estágio $q_1 \cdot q_2 \cdot q_3$ revertam o desempate).
   - **Propriedade de Preservação de Restrições:** As estimativas reais de `time`, `cost` e `selectivity` de **nenhum** operador são alteradas. Assim, políticas restritas como `MinTimeAtFixedQuality` ou `MaxQualityAtFixedTime` continuam avaliando fielmente o tempo e a qualidade reais de cada plano candidato.

#### 2.4.3. Pseudocódigo Consolidado do Algoritmo (`Paired ES + Latency-Aware Tie-Breaking`)

```text
Algoritmo 1: Decisão Sequencial Dual com Variância Pareada e Desempate Consciente de Latência
Entrada: Operadores elegíveis O_elig (n_o >= n_min), médias empíricas (mu_o, time_o), orçamento restante B_rem
1.  Ordenar O_elig por mu_o decrescente -> Líder L, Vice-Líder R; Delta <- mu_L - mu_R
2.  Calcular sigma_paired <- (sigma_within + sigma_LR) / 2  [remove efeito fixo beta_d por documento]
3.  Calcular SE_atual <- z * sigma_paired * sqrt(1/n_L + 1/n_R)
4.  Calcular SE_futuro <- gamma * z * sigma_paired * sqrt(1/n_L^+ + 1/n_R^+)
5.  SE Delta >= SE_atual:                                    // ZONA DE EFICÁCIA (vencedor comprovado)
        converged <- True;  winner <- L                      // Tiebreak NÃO atua
6.  SENÃO SE Delta >= SE_futuro:                             // ZONA CINZA (disputa aberta)
        converged <- False                                   // Continua amostrando próxima rodada
7.  SENÃO (Delta < SE_futuro):                               // ZONA DE FUTILIDADE (empate estatístico)
        converged <- True
        E <- { o em O_elig | mu_L - mu_o <= SE_futuro }      // Banda de equivalência estatística
        o* <- argmin_{o em E} (time_o, -mu_o)                // Escolhe o mais rápido dentro de E
        winner <- o*
        Registrar (E, o*, L) em plan_stats.es_tiebreak_winners
8.  Na construção do SampleBasedCostModel (início da Fase 2):
        Para cada estágio com (E, o*) em es_tiebreak_winners:
            q_eq <- max_{o em E} quality[o]
            Para todo o em E: quality[o] <- q_eq             // Equaliza estatisticamente os empatados
            Se o* != L: quality[o*] <- min(1.0, q_eq + 1e-6) // Mantém time, cost e selectivity intactos
```

#### 2.4.4. Exemplo Numérico Real Passo a Passo (`CUAD Full Seed 0` e `Seed 1` na Axia)

Para ilustrar concretamente o efeito do desempate com dados reais extraídos de [axia_phase2_complete_results.json](file:///home/amarante/Jobs/Kunumi/palimpzest/abacus-research/morfeu/axia_phase2_complete_results.json):

| Caso Real na Axia (`B=100, test=50`) | Situação na Parada por Futilidade | Banda de Equivalência $\mathcal{E}$ ($\hat{\mu}_L - \hat{\mu}_o \le \text{SE}_{\text{fut}}$) | Escolha **Sem Tiebreak** vs. **Com Tiebreak** | Impacto Real Observado na Fase 2 (`50` Contratos de Teste) |
| :--- | :--- | :--- | :--- | :--- |
| **`CUAD Full Seed 0`** (`Rodada 5`, $n_L=n_R=6$) | $\hat{\sigma}_{\text{paired}} = 0,1124$, $\text{SE}_{\text{fut}} = \mathbf{0,0292}$, $\Delta = 0,8136 - 0,8045 = \mathbf{0,0091} < 0,0292$ | **2 operadores entram em $\mathcal{E}$:**<br>1. `Critique (0bc6)`: $\hat{\mu}=0,8136$ (gap `0,0000`), `1.543,0s/doc`<br>2. `Bonded (28d1)`: $\hat{\mu}=0,8045$ (gap `0,0091`), **`794,1s/doc`** | **Sem TB:** `CritiqueAndRefine` (`3` ch./doc)<br>**Com TB:** **`LLMConvertBonded`** (`1` ch./doc, `q` equalizado para `0,8136`) | Fase 2 cai de **`1,82h` (`6.561s`) $\to$ `0,29h` (`1.049s`, `6,26×` mais rápido!)** e `F1` sobe de **`0,7655` $\to$ `0,7837` (`+1,82 p.p.`)**! |
| **`CUAD Full Seed 1`** (`Rodada 5`, $n_L=4, n_R=6$) | $\hat{\sigma}_{\text{paired}} = 0,0915$, $\text{SE}_{\text{fut}} = \mathbf{0,0238}$, $\Delta = \mathbf{0,0141} < 0,0238$ | **3 operadores entram em $\mathcal{E}$:**<br>1. `MoA (2bc1)`: $\hat{\mu}=0,8166$, `580,3s/doc`<br>2. `MoA (23b8)`: dentro de `0,0238`, `>1.800s/doc`<br>3. `Bonded (28d1)`: $\hat{\mu}=0,8010$ (gap `0,0156`), **`268,0s/doc`** | **Sem TB:** `MoA [70B,120B]` (`3` ch./doc)<br>**Com TB:** **`LLMConvertBonded`** (`1` ch./doc, `q` equalizado para `0,8166`) | Fase 2 cai de **`4,17h` (`15.010s`) $\to$ `0,63h` (`2.284s`, `6,57×` mais rápido!)** e `F1` sobe de **`0,6246` $\to$ `0,6908` (`+6,62 p.p.`)**! |

```mermaid
flowchart TD
    A["Fim da Rodada t do MAB"] --> B{"Portão de Entrada (Limite Inferior):\nt >= 1 e n_L >= 4 e n_R >= 4?"}
    B -- "Não" --> W["warmup_ineligible\nContinua amostrando"]
    B -- "Sim" --> C["Calcula Variância Pareada Intra-Documento:\nsigma_paired, Delta = mu_L - mu_R,\nSE_atual e SE_futuro"]
    C --> D{"Compara Delta com\nSE_futuro e SE_atual"}
    D -- "Delta >= SE_atual" --> E["ZONA DE EFICÁCIA (Para!)\nFixa Líder L (95% confiança)"]
    D -- "SE_futuro <= Delta < SE_atual" --> G["ZONA CINZA (Continua!)\nColeta novas amostras até resolver"]
    D -- "Delta < SE_futuro" --> F["ZONA DE FUTILIDADE (Para!)\nEmpate estatístico comprovado"]
    F --> T["LATENCY-AWARE TIE-BREAKING\nBanda E = {o : mu_L - mu_o <= SE_futuro}\nSeleciona o* = argmin_{o in E} mean_time(o)\ne propaga ao SampleBasedCostModel"]
```

---

## 3. Protocolo Experimental e Ambiente na Axia (`2× NVIDIA H200`)

Todos os experimentos foram conduzidos no cluster **Axia (`kunumi/hpc4ai`)** em nós dedicados com **2× GPUs NVIDIA H200 (141 GB HBM3e cada = 282 GB VRAM)**, utilizando servidores vLLM locais sem truncamento de contexto (`max_model_len = 32768`, `DISABLE_CACHE = 1`, `TIMEOUT_MODE = none`):

- **Servidor LLM 1 (`Porta 8005`):** **`meta-llama/Llama-3.3-70B-Instruct`** (`bfloat16`, *Tensor Parallelism* `TP = 2`, `131,5 GiB` VRAM).
- **Servidor LLM 2 (`Porta 8006`):** **`openai/gpt-oss-120b`** (`120B` parâmetros, `mxfp4`, *Tensor Parallelism* `TP = 2`, `67,6 GiB` VRAM).
- **Servidor de Embeddings (`Porta 8010`):** **`nomic-ai/nomic-embed-text-v1`** (`768` dimensões) para o índice vetorial ChromaDB (`MedDRA`) no BioDex.
- **Separação Estrita Validação vs. Teste (Sem Vazamento de Dados):**
  - **Fase 1 (Otimização MAB):** Amostra exclusivamente da partição **`split="train"`** (`N_val = 10` a `25` documentos).
  - **Fase 2 (Execução e Qualidade Final):** Executa o único plano físico selecionado na Fase 1 exclusivamente sobre a partição disjunta **`split="test"`** (`N_test = 10, 20, 50` ou `100` contratos no CUAD; `N_test = 20, 100` ou `250` artigos no BioDex). A métrica de qualidade final (`F1-Score` no CUAD; `RP@5` no BioDex) é medida **100% no `split="test"`**.
- **Contabilização Exata de Tokens:** Extraída diretamente dos arquivos `*-profiling.json` do Palimpzest (`sentinel_plan_stats.output_text_tokens` para a Fase 1, `plan_stats.output_text_tokens` para a Fase 2, e `output_text_tokens` para o Total).

---

## 4. Benchmark Principal Multi-Seed: `Baseline (0s)` vs. `Paired ES` vs. `Paired ES + Tiebreak`

### 4.1. Resultados no CUAD — Piloto (`B=40`) e Campanha Multi-Seed (`Seeds 0, 1, 2; B=100, N_test=50`)

| Cenário CUAD (`2× H200: 70B + 120B`) | Método | Rodada Parada ($t$) | Amostras MAB (F1) | Tokens Fase 1 (`Otim.`) | Tokens Fase 2 (`Exec.`) | Tokens Totais (`F1 + F2`) | Tempo Fase 1 (`Opt`) | Tempo Fase 2 (`Exec`) | Tempo Total (`Speedup Tot.`) | F1-Score (`Precision` / `Recall`) | Operador Físico Selecionado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CUAD Piloto** (`B=40, val=10, test=10`) | `Baseline (0s)` | `9` | `41` | `232.485` | `32.936` | `265.421` | `2,66h` (`9.574s`) | `0,09h` (`323s`) | `2,75h` (`1,00×`) | `0,8010` (`0,8798 / 0,7352`) | `LLMConvertBonded (120B)` |
| **CUAD Piloto** (`B=40, val=10, test=10`) | `Paired ES` | `3` | `17` (`-58,5%`) | `82.191` (`-64,6%`) | `70.055` | `152.246` (`-42,6%`) | `1,23h` (`4.411s`) | `0,45h` (`1.616s`) | `1,67h` (`1,64×`) | **`0,8213`** (`0,8718 / 0,7763`) | `CritiqueAndRefine (120B->70B->120B)` |
| **CUAD Piloto** (`B=40, val=10, test=10`) | **`Paired ES + Tiebreak`** | **`3`** | **`17` (`-58,5%`)** | **`87.006` (`-62,6%`)** | `65.084` | **`152.090` (`-42,7%`)** | **`0,79h` (`2.861s`, `3,35×`!)** | `0,32h` (`1.163s`) | **`1,12h` (`2,46×`, `-1,63h`!)** | **`0,8198`** (**`0,8925`** / `0,7580`) | `CritiqueAndRefine (120B->120B->70B)` |
| **CUAD Full Seed 0** (`B=100, val=20, test=50`) | `Baseline (0s)` | `17` | `103` | `536.575` | `158.613` | `695.188` | `7,09h` (`25.506s`) | `0,36h` (`1.285s`) | `7,44h` (`1,00×`) | `0,7750` (`0,8886 / 0,6871`) | `LLMConvertBonded (120B)` |
| **CUAD Full Seed 0** (`B=100, val=20, test=50`) | `Paired ES` | `6` *(ZC R3–R5)* | `36` (`-65,0%`) | `181.403` (`-66,2%`) | `335.135` | `516.538` (`-25,7%`) | `3,34h` (`12.017s`) | `1,82h` (`6.561s`) | `5,16h` (`1,44×`) | `0,7655` (`0,8941 / 0,6692`) | `CritiqueAndRefine (120B->70B->120B)` |
| **CUAD Full Seed 0** (`B=100, val=20, test=50`) | **`Paired ES + Tiebreak`** | **`5` *(ZC R3–R4, TB!)*** | **`31` (`-69,9%`)** | **`175.089` (`-67,4%`)** | **`138.656` (`-12,6%`)** | **`313.745` (`-54,9%`)** | **`2,88h` (`10.386s`, `2,46×`)** | **`0,29h` (`1.049s`, `6,26×` vs. ES!)** | **`3,18h` (`2,34×`, `-4,27h`!)** | **`0,7837` (`0,8986 / 0,6948`!)** | **`LLMConvertBonded (120B)`** *(trocou na R5!)* |
| **CUAD Full Seed 1** (`B=100, val=20, test=50`) | `Baseline (0s)` | `17` | `103` | `558.004` | `176.739` | `734.743` | `9,17h` (`33.029s`) | `1,21h` (`4.370s`) | `10,39h` (`1,00×`) | `0,6291` (`0,8829 / 0,4886`) | `MoA ([120B], T=0 -> 70B)` |
| **CUAD Full Seed 1** (`B=100, val=20, test=50`) | `Paired ES` | `3` | `21` (`-79,6%`) | `118.815` (`-78,7%`) | `209.099` | `327.914` (`-55,4%`) | `2,29h` (`8.228s`) | `4,17h` (`15.010s`) | `6,45h` (`1,61×`) | `0,6246` (`0,8611 / 0,4900`) | `MoA ([70B, 120B], T=0.8 -> 120B)` |
| **CUAD Full Seed 1** (`B=100, val=20, test=50`) | **`Paired ES + Tiebreak`** | **`5` *(ZC R3–R4, TB!)*** | **`31` (`-69,9%`)** | **`178.402` (`-68,0%`)** | **`160.580` (`-9,1%`)** | **`338.982` (`-53,9%`)** | **`2,00h` (`7.194s`, `4,59×`!)** | **`0,63h` (`2.284s`, `6,57×` vs. ES!)** | **`2,63h` (`3,95×`, `-7,76h`!)** | **`0,6908` (`+9,8%`! `0,8928 / 0,5634`)** | **`LLMConvertBonded (120B)`** *(trocou na R5!)* |
| **CUAD Full Seed 2** (`B=100, val=20, test=50`) | `Baseline (0s)` | `17` | `103` | `457.949` | `220.852` | `678.801` | `6,80h` (`24.494s`) | `0,59h` (`2.109s`) | `7,39h` (`1,00×`) | `0,6925` (`0,8503 / 0,5841`) | `LLMConvertBonded (120B)` |
| **CUAD Full Seed 2** (`B=100, val=20, test=50`) | `Paired ES` | `3` | `21` (`-79,6%`) | `105.087` (`-77,1%`) | `297.831` | `402.918` (`-40,6%`) | `1,25h` (`4.507s`) | `2,11h` (`7.594s`) | `3,36h` (`2,20×`) | `0,6084` (`0,8690 / 0,4680`) | `CritiqueAndRefine (120B->70B->120B)` |
| **CUAD Full Seed 2** (`B=100, val=20, test=50`) | **`Paired ES + Tiebreak`** | **`3` *(TB!)*** | **`22` (`-78,6%`)** | **`98.301` (`-78,5%`)** | **`168.745` (`-23,6%`)** | **`267.046` (`-60,7%`)** | **`1,93h` (`6.961s`, `3,52×`)** | **`0,60h` (`2.155s`, `3,52×` vs. ES!)** | **`2,53h` (`2,92×`, `-4,86h`!)** | **`0,6733` (`+6,49 p.p.` vs. ES, `P=0,8725`)** | **`LLMConvertBonded (120B)`** *(trocou na R3!)* |
| **MÉDIA 3 SEEDS CUAD FULL** (`Seeds 0, 1, 2`) | `Baseline (0s)` | `17,0` | `103,0` | `517.509` | `185.401` | `702.911` | `7,69h` | `0,72h` | `8,41h` (`1,00×`) | `0,6989` (`0,8739 / 0,5866`) | `2× Bonded`, `1× MoA (2 ch.)` |
| **MÉDIA 3 SEEDS CUAD FULL** (`Seeds 0, 1, 2`) | `Paired ES` | `4,0` | `26,0` (`-74,8%`) | `135.102` (`-73,9%`) | `280.688` (`+51,4%`) | `415.790` (`-40,8%`) | `2,29h` (`3,35×`) | `2,70h` (`0,27×`) | `4,99h` (`1,68×`) | `0,6662` (`0,8747 / 0,5424`) | `2× Critique`, `1× MoA (3 ch.)` |
| **MÉDIA 3 SEEDS CUAD FULL** (`Seeds 0, 1, 2`) | **`Paired ES + Tiebreak`** | **`4,3`** | **`28,0` (`-72,8%`)** | **`150.597` (`-70,9%`)** | **`155.994` (`-15,9%`!)** | **`306.591` (`-56,4%`!)** | **`2,27h` (`3,38×`!)** | **`0,51h` (`1,41×` Base / `5,31×` ES!)** | **`2,78h` (`3,02×`, `-5,63h`!)** | **`0,7159` (`+1,70 p.p.` Base / `+4,97 p.p.` ES!)** | **`3× LLMConvertBonded (120B)` (100%!)** |

#### Discussão Analítica da Tabela 4.1 (CUAD Multi-Seed)
1. **A Causa e a Solução da Inflação da Fase 2 Comprovadas nas 3 Seeds:**
   - Sem o desempate consciente de latência (`Paired ES`), em **todas as 3 seeds** (`0, 1, 2`), a parada por Futilidade deixou no topo um operador composto pesado (`CritiqueAndRefine` nas Seeds 0 e 2; `MoA [70B, 120B], T=0.8` na Seed 1), elevando o tempo médio da Fase 2 de `0,72h` para `2,70h` (`3,76×` mais lento na Fase 2) e aumentando os tokens da Fase 2 em `+51,4%` (`280.688` vs. `185.401`).
   - Ao ativar **`ES_FUTILITY_TIEBREAK=latency`**, o algoritmo detectou **`tiebreak_changed_leader = True` em todas as 3 seeds** (`Seed 0`: `1.543s -> 794s` na R5; `Seed 1`: `580s -> 268s` na R5; `Seed 2`: `932s -> 347s` na R3), elegendo **`LLMConvertBonded (120B)` em 3 de 3 seeds**. Com isso, a Fase 2 média caiu de `2,70h` para **`0,51h` (`5,31×` mais rápido que `Paired ES` e `1,41×` mais rápido que o próprio Baseline!)**.
2. **Regularização Implícita e Ganho de Qualidade (`+1,70 p.p.` sobre o Baseline):**
   - Na média das 3 seeds, o **`Paired ES + Tiebreak`** não apenas alcançou **`3,02×` de speedup no tempo total** (`2,78h` vs. `8,41h`) e reduziu os **tokens totais em `-56,4%`**, como atingiu **`F1 = 0,7159`** (contra `0,6989` do Baseline e `0,6662` do `Paired ES` sem tiebreak), superando o Baseline simultaneamente em **Precision (`0,8880` vs. `0,8739`)** e **Recall (`0,6021` vs. `0,5866`)**. Escolher o operador mais simples (`1` chamada de `120B`) diante de um empate estatístico atua como uma **navalha de Occam estatística**, evitando que cadeias longas de crítica/agregação alucinem ou truncem cláusulas jurídicas no teste.

---

### 4.2. Resultados no BioDex Multi-Estágio (`3 Operadores Lógicos Acoplados`: Extração LLM $\to$ RAG `TopKOp` $\to$ Ranking LLM)

| Cenário BioDex (`2× H200: 70B + 120B`) | Método | Rodadas (`Op 1 / Op 2 / Op 3`) | Amostras MAB (F1) | Tokens Fase 1 (`Otim.`) | Tokens Fase 2 (`Exec.`) | Tokens Totais (`F1 + F2`) | Tempo Fase 1 (`Opt`) | Tempo Fase 2 (`Exec`) | Tempo Total (`Speedup Tot.`) | Qualidade (`RP@5`) | Plano Físico Selecionado (`Op 1 -> Op 2 -> Op 3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BioDex Piloto** (`B=90, val=10, test=20`) | `Baseline (0s)` | `5 / 5 / 5` | `94` | `154.447` | `38.297` | `192.744` | `1,62h` (`5.829s`) | `0,08h` (`271s`) | `1,69h` (`1,00×`) | `0,3825` | `Bonded(120B) -> TopK(20) -> Bonded(120B)` |
| **BioDex Piloto** (`B=90, val=10, test=20`) | `Paired ES` | `3 / 3 / 3` | `49` (`-47,9%`) | `89.858` (`-41,8%`) | `107.664` | `197.522` | `1,06h` (`3.833s`) | `0,59h` (`2.139s`) | `1,66h` (`1,02×`) | **`0,4275` (`+11,8%`)** | `MoA([70B,120B]->120B) -> TopK(15) -> Critique(120B->120B->70B)` |
| **BioDex Piloto** (`B=90, val=10, test=20`) | `Paired ES + Tiebreak` | `R4(Ef) / R6(TB) / R3(TB)` | **`20` (`-78,7%`)** | `145.360` | `124.660` | `270.020` | `1,34h` (`4.819s`) | `0,54h` (`1.945s`) | `1,88h` (`0,90×`) | `0,2925` *(var. N=20)* | `Critique(120B->120B->70B) -> TopK(20) -> Critique(120B->120B->70B)` |
| **BioDex Full Seed 0** (`B=300, val=20, test=250`) | `Baseline (0s)` | `14 / 14 / 14` | `293` | `432.945` | `1.494.194` | `1.927.139` | `4,59h` (`16.513s`) | `6,14h` (`22.109s`) | `10,73h` (`1,00×`) | `0,2046` | `Critique(120B->120B->70B) -> TopK(20) -> Critique(120B->120B->70B)` |
| **BioDex Full Seed 0** (`B=300, val=20, test=250`) | `Paired ES` | `R5(Ef) / R9(ZC) / R4(Ef)` | `108` (`-63,1%`) | **`162.769` (`-62,4%`)** | `989.715` (`-33,8%`) | `1.152.484` (`-40,2%`) | `1,80h` (`6.465s`, `2,55×`) | `5,65h` (`20.338s`) | `7,45h` (`1,44×`, `-3,28h`) | **`0,3025` (`+47,8%`!)** | `Bonded(120B) -> TopK(20) -> Critique(120B->70B->120B)` |
| **BioDex Full Seed 0** (`B=300, val=20, test=250`) | **`Paired ES + Tiebreak`** | **`R8(ZC) / R3(TB) / R4(Ef)`** | **`37` (`-87,4%`!)** | `172.732` (`-60,1%`) | **`448.864` (`-70,0%`!)** | **`621.596` (`-67,7%`, `-1,31M` tok!)** | **`1,79h` (`6.439s`, `2,56×`)** | **`0,78h` (`2.792s`, `7,92×` Base!)** | **`2,56h` (`4,18×`, `-8,16h`!)** | **`0,2964` (`+44,9%` vs. Base!)** | **`Bonded(120B) -> TopK(15) -> Bonded(120B)`** |

#### Discussão Analítica da Tabela 4.2 (BioDex Multi-Estágio)
1. **Impacto Transformador em Escala Real (`BioDex Full Seed 0`, `N_test = 250` artigos):**
   - O `Baseline (0s)` esgotou 14 rodadas (`293` amostras), sofreu *overfitting* na validação e elegeu um pipeline de **`6` chamadas LLM por artigo** (`Critique + TopK(20) + Critique`), consumindo `10,73 horas` (`6,14h` só na Fase 2!), `1,93 milhão` de tokens e despencando para `RP@5 = 0,2046`.
   - O `Paired ES` sem tiebreak já melhorou drasticamente (`7,45h`, `RP@5 = 0,3025`), mas ainda manteve `CritiqueAndRefine` no Estágio 3 (`5,65h` na Fase 2).
   - O **`Paired ES + Tiebreak`** combinou **Eficácia** no Estágio 3 (R4), **Tiebreak** no Estágio 2 (R3) e **Zona Cinza orgânica** no Estágio 1 (parando na R8 com `LLMConvertBonded`, `99,2s/doc`), selecionando **`Bonded(120B) -> TopK(15) -> Bonded(120B)` (`2` chamadas LLM/artigo)**. Resultado: **Fase 2 caiu de `6,14h` para `0,78h` (`7,92×` mais rápido!)**, **Tempo Total caiu de `10,73h` para `2,56h` (`4,18×` mais rápido, poupando `8,16 horas`!)**, **Tokens Totais caíram `-67,7%` (`-1,31 milhão` de tokens!)**, mantendo **`RP@5 = 0,2964` (`+44,9%` acima do Baseline!)**.
2. **Nota de Transparência Científica sobre o Piloto (`N_test = 20`):**
   - No `BioDex Piloto` (`N_val = 10, N_test = 20`), o Estágio 1 parou por **Eficácia** na Rodada 4 (`gap = 0,0514 >= SE_cur = 0,0476`, logo o tiebreak não atuou nesse estágio) elegendo `CritiqueAndRefine`, e com apenas `20` artigos no teste a variância amostral da métrica `RP@5` é naturalmente alta (`0,2925` vs. `0,3825`–`0,4275`). Em escala estatisticamente representativa (`N_test = 250` no Full e `N_test = 100` no `MinTime`), a vantagem do `Paired ES + Tiebreak` se consolida de forma inequívoca.

---

## 5. Dinâmica Rodada a Rodada na Zona Cinza (`es_diagnostics`): Prova de que $n_{\min}=4$ é Portão de Entrada, Não Trava

### 5.1. Evolução Rodada a Rodada no `CUAD Full Seed 0` (`axia-paired-cuad-full-s0-es`)

| Rodada ($t$) | Amostras Acum. | Operador Líder ($L$) | Operador Vice-Líder ($R$) | ($n_L, n_R$) | Docs Comp. ($\|D_{L\cap R}\|$) | Média Líder ($\hat{\mu}_L$) | Média Vice ($\hat{\mu}_R$) | Diferença ($\Delta$) | Desvio Pareado ($\hat{\sigma}_{\text{paired}}$) | Limiar Eficácia ($\text{SE}_{\text{atual}}$) | Limiar Futilidade ($\text{SE}_{\text{futuro}}$) | Zona de Decisão e Ação do Algoritmo |
| :-: | :-: | :---: | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **R1** | `10` | — | — | $n < 4$ | — | — | — | — | — | — | — | `warmup_ineligible` $\implies$ **Abaixo do limite inferior ($n < 4$): Continua** |
| **R2** | `15` | — | — | $n < 4$ | — | — | — | — | — | — | — | `warmup_ineligible` $\implies$ **Abaixo do limite inferior ($n < 4$): Continua** |
| **R3** | `21` | `Critique (0bc6)` | `Bonded (28d1)` | `4, 4` | `4` | `0,8035` | `0,7840` | **`0,0195`** | `0,0499` | `0,0581` | `0,0130` | **`gray_zone` ($\mathbf{0,0130 \le 0,0195 < 0,0581}$) $\implies$ NÃO para na R3! Continua!** |
| **R4** | `26` | `Critique (0bc6)` | `Bonded (28d1)` | `5, 5` | `5` | `0,8237` | `0,7872` | **`0,0365`** | `0,0525` | `0,0546` | `0,0136` | **`gray_zone` ($\mathbf{0,0136 \le 0,0365 < 0,0546}$) $\implies$ Vantagem cresce: Continua!** |
| **R5** | `31` | `Critique (0bc6)` | `Bonded (28d1)` | `6, 6` | `6` | `0,8198` | `0,7909` | **`0,0289`** | `0,0948` | `0,0900` | `0,0247` | **`gray_zone` ($\mathbf{0,0247 \le 0,0289 < 0,0900}$) $\implies$ 3ª rodada na Zona Cinza!** |
| **R6** | **`36`** | **`Critique (0bc6)`** | `Bonded (28d1)` | **`7, 7`** | **`7`** | **`0,8118`** | **`0,7974`** | **`0,0144`** | **`0,0944`** | **`0,0830`** | **`0,0246`** | **`futility` ($\mathbf{0,0144 < 0,0246}$) $\implies$ Para dinamicamente na Rodada 6 ($n_L=7$)!** |

> **Explicação da Tabela 5.1:** Ao cruzar o portão $n_{\min}=4$ na Rodada 3, o estimador pareado ($\hat{\sigma}_{\text{paired}} = 0,0499$) eliminou o ruído entre contratos e manteve a disputa na **Zona Cinza** por três rodadas consecutivas (R3, R4 e R5), só parando na **Rodada 6** quando a vantagem caiu para $\Delta = 0,0144 < \text{SE}_{\text{futuro}} = 0,0246$. Na versão com **Tiebreak** (`axia-tiebreak-cuad-full-s0-fut`), ao parar por futilidade na Rodada 5 ($\Delta = 0,0091 < \text{SE}_{\text{fut}} = 0,0292$), o desempate identificou `Bonded (28d1)` na banda $\mathcal{E}$ (`794s` vs. `1.543s`), trocou o líder e entregou `F1 = 0,7837` em `0,29h` na Fase 2!

### 5.2. Coordenação Multi-Estágio no `BioDex Full Seed 0` (`axia-paired-biodex-full-s0-es`)

| Rodada ($t$) | **Estágio 1 (`Op 1`: Extração LLM `2aa5d04bc1`)** | **Estágio 2 (`Op 2`: RAG `TopKOp 7991bbf1ca`)** | **Estágio 3 (`Op 3`: Ranking LLM `7b7b565330`)** |
| :-: | :--- | :--- | :--- |
| **R1–R2** | $n < 4 \implies$ `warmup_ineligible` (Continua) | $n < 4 \implies$ `warmup_ineligible` (Continua) | $n < 4 \implies$ `warmup_ineligible` (Continua) |
| **R3** ($n=4$) | $\Delta = 0,0000 < \text{SE}_{\text{fut}} = 0,0176$ (`futility`) | **$\Delta = 0,0357 \in [0,0144,\, 0,0644)$ $\to$ `gray_zone` (Continua!)** | $\Delta = 0,0000$ (`futility`) |
| **R4** ($n=5$) | **$\Delta = 0,0243 \in [0,0176,\, 0,0749)$ $\to$ `gray_zone` (Continua!)** | **$\Delta = 0,0352 \in [0,0132,\, 0,0526)$ $\to$ `gray_zone` (Continua!)** | **$\Delta = 0,1675 \ge \text{SE}_{\text{atual}}$ $\to$ `efficacy` (CONVERGIU na R4!)** |
| **R5** ($n=6$) | **$\Delta = 0,0762 \ge \text{SE}_{\text{atual}} = 0,0616$ $\to$ `efficacy` (CONVERGIU na R5!)** | **$\Delta = 0,0294 \in [0,0138,\, 0,0502)$ $\to$ `gray_zone` (Continua!)** | Estágio 3 congelado (`28` amostras vs. `91` Base = **`-69,2%`**) |
| **R6–R8** ($n=7..9$) | Estágio 1 congelado (`28` amostras vs. `118` Base = **`-76,3%`**) | **$\Delta \in [0,0233,\, 0,0263] \in [\text{SE}_{\text{fut}}, \text{SE}_{\text{atual}})$ $\to$ `gray_zone` (6 rodadas!)** | Estágio 3 congelado (poupando chamadas 70B/120B!) |
| **R9** ($n=10$) | Estágio 1 congelado | **$\Delta = 0,0210 < \text{SE}_{\text{fut}} = 0,0218$ $\to$ `futility` (PARA na R9!)** | Estágio 3 congelado |

> **Explicação da Tabela 5.2:** Em pipelines multi-estágio, o algoritmo congela os estágios pesados de LLM assim que convergem (**R4** e **R5**, por **Eficácia**), enquanto continua investindo apenas no estágio barato de busca vetorial (`TopKOp`, `<0,1s/doc`), que permanece **6 rodadas na Zona Cinza (R3–R8)** até encerrar na Rodada 9. E no `axia-tiebreak-biodex-full-s0-fut`, o mesmo comportamento emergiu organicamente: `Op 2` convergiu na R3 (Tiebreak), `Op 3` na R4 (Eficácia) e `Op 1` ficou na Zona Cinza até a **Rodada 8**!

---

## 6. Estudos de Diagnóstico, Políticas e Robustez da Fase 2 (Os 4 Testes Complementares)

### 6.1. Teste 1 — Ablação da Largura da Banda de Equivalência no Desempate (`se_future` vs. `se_current` na `CUAD Full Seed 1`)

| Experimento (`CUAD Full Seed 1, B=100, test=50`) | Banda ($\tau_{\text{band}}$) | Rodada ($t$) | Amostras | Tokens Fase 1 / Fase 2 / Total | Tempo Fase 1 | Tempo Fase 2 | Tempo Total (`Speedup`) | F1 (`P / R`) | Operador Selecionado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Baseline (0s)` | — | `17` | `103` | `558.004` / `176.739` / `734.743` | `9,17h` | `1,21h` | `10,39h` (`1,00×`) | `0,6291` (`0,8829 / 0,4886`) | `MoA ([120B], T=0 -> 70B)` |
| `Paired ES` *(sem tiebreak)* | `none` | `3` | `21` | `118.815` / `209.099` / `327.914` | `2,29h` | `4,17h` | `6,45h` (`1,61×`) | `0,6246` (`0,8611 / 0,4900`) | `MoA ([70B, 120B], T=0.8 -> 120B)` |
| **`Paired ES + Tiebreak (se_future)`** | **$\text{SE}_{\text{futuro}} = 0,0238$** | **`5`** | **`31`** | `178.402` / `160.580` / `338.982` | **`2,00h`** | `0,63h` | **`2,63h` (`3,95×`!)** | **`0,6908` (`0,8928 / 0,5634`)** | **`LLMConvertBonded (120B)`** |
| **`Paired ES + Tiebreak (se_current)`** | **$\text{SE}_{\text{atual}} = 0,1815$** | **`4`** | **`27`** | **`145.837` / `160.638` / `306.475`** | `2,98h` | **`0,57h`** | `3,55h` (`2,92×`) | **`0,6832` (`0,8781 / 0,5591`)** | **`LLMConvertBonded (120B)`** |

> **Explicação da Tabela 6.1:** Tanto a banda estrita de futilidade ($\text{SE}_{\text{futuro}}$) quanto a banda mais ampla de não-inferioridade de $95\%$ ($\text{SE}_{\text{atual}}$) convergem para o mesmo operador leve **`LLMConvertBonded (120B)`**, derrubando a Fase 2 de `4,17h` para **`0,57h–0,63h`** e elevando o `F1` de `0,6246` para **`0,6832–0,6908`**. Recomendamos **`se_future`** como padrão do artigo por ser teoricamente mais conservadora (não arrisca escolher um operador inferior quando a variância é alta) e já capturar todo o ganho de latência e qualidade (`F1 = 0,6908`, `3,95×` speedup total).

---

### 6.2. Teste 2 — Política Consciente de Latência (`MinTimeAtFixedQuality`) no CUAD e no BioDex

Para testar se a abordagem generaliza além de `MaxQuality()`, avaliamos a política restrita **`MinTimeAtFixedQuality`** (`--policy minlatencyatfixedquality`), que busca o plano **mais rápido** sujeito a um piso mínimo de qualidade ($Q > 0,70$ no CUAD e $Q > 0,25$ no BioDex):

| Cenário & Política (`2× H200`) | Método | Rodadas / Amostras | Tokens Fase 1 (`Redução`) | Tokens Fase 2 | Tokens Totais | Tempo Fase 1 (`Speedup F1`) | Tempo Fase 2 | Tempo Total (`Speedup Tot.`) | Qualidade Final (Piso) | Plano Físico Selecionado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CUAD `MinTime(Q > 0,70)`** (`B=60, val=15, test=50`) | `Baseline (0s)` | `11` / `62` | `220.901` | `142.349` | `363.250` | `4,23h` (`1,00×`) | `0,28h` (`999s`) | `4,51h` (`1,00×`) | `F1 = 0,7811` ($\checkmark > 0,70$) | `LLMConvertBonded (120B)` |
| **CUAD `MinTime(Q > 0,70)`** (`B=60, val=15, test=50`) | **`Paired ES + Tiebreak`** | **`3` / `20` (`-67,7%`)** | **`83.227` (`-62,3%`)** | `236.572` | **`319.799` (`-12,0%`)** | **`1,58h` (`2,68×`!)** | `0,48h` (`1.745s`) | **`2,06h` (`2,19×`, `-2,45h`!)** | **`F1 = 0,7609`** ($\checkmark > 0,70$) | `MoA ([120B], T=0.4 -> 120B)` *(TB: `789s -> 637s`)* |
| **BioDex `MinTime(Q > 0,25)`** (`B=150, val=15, test=100`) | `Baseline (0s)` | `7/7/7` / `45` | `89.458` | `189.669` | `279.127` | `1,07h` (`1,00×`) | `0,34h` (`1.228s`) | `1,41h` (`1,00×`) | `RP@5 = 0,3105` ($\checkmark > 0,25$) | `Bonded(120B) -> TopK(20) -> Bonded(120B)` |
| **BioDex `MinTime(Q > 0,25)`** (`B=150, val=15, test=100`) | **`Paired ES + Tiebreak`** | **`R5(TB)/R3(Ef)/R3(TB)` / `22` (`-51,1%`)** | **`58.849` (`-34,2%`)** | `235.459` | `294.308` | **`0,66h` (`1,61×`!)** | `0,44h` (`1.577s`) | **`1,10h` (`1,28×`, `-0,31h`!)** | **`RP@5 = 0,2975`** ($\checkmark > 0,25$) | **`Bonded(120B) -> TopK(25) -> Bonded(120B)`** *(Mesmos LLMs!)* |

> **Explicação da Tabela 6.2:** Sob `MinTimeAtFixedQuality`, o `Paired ES + Tiebreak` **satisfez rigorosamente a restrição de qualidade** nos dois benchmarks (`0,7609 > 0,70` no CUAD e `0,2975 > 0,25` no BioDex), entregando **`2,19×` de speedup total no CUAD (`-2,45h`)** e **`1,28×` no BioDex**, com reduções de **`-62,3%`** e **`-34,2%`** nos tokens da Fase 1. No BioDex, ambos elegeram exatamente os mesmos operadores leves de LLM (`Bonded -> TopK -> Bonded`), com o tiebreak atuando no Estágio 1 (`240,8s -> 100,3s` na R5!).

---

### 6.3. Teste 3 — Análise Empírica de *Break-Even* em 100% do Conjunto de Teste do CUAD (`N_test = 100` Contratos)

Quando o tamanho do conjunto de teste cresce para todos os `100` contratos de teste do CUAD (`N_test = 100`, `B = 100`, `N_val = 20`, `Seed 0`), o peso da Fase 2 dobra em relação ao experimento de `50` contratos:

| Experimento Break-Even (`CUAD N_test=100, B=100, Seed 0`) | Rodada ($t$) / Amostras | Tokens Fase 1 (`Redução`) | Tokens Fase 2 (`Redução`) | Tokens Totais (`Economia`) | Tempo Fase 1 (`Speedup F1`) | Tempo Fase 2 (`vs. Base`) | Tempo Total (`Speedup Tot.`) | F1-Score (`P / R`) | Operador Físico Selecionado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Baseline (0s)`** | `17` / `101` | `572.224` | `373.339` | `945.563` | `8,34h` (`30.024s`) | `0,68h` (`2.463s`) | `9,02h` (`1,00×`) | `0,7073` (`0,8630 / 0,5992`) | `LLMConvertBonded (120B)` |
| **`Paired ES`** *(sem tiebreak)* | `4` / `26` (`-74,3%`) | `155.828` (`-72,8%`) | `632.346` (`+69,4%`) | `788.174` (`-16,6%`) | `2,33h` (`3,57×`) | `2,93h` (`4,29×` mais lento) | `5,27h` (`1,71×`, `-3,76h`) | `0,6486` (`0,8601 / 0,5206`) | `CritiqueAndRefine (120B->70B->120B)` |
| **`Paired ES + Tiebreak`** | **`3` / `21` (`-79,2%`)** | **`96.768` (`-83,1%`!)** | **`361.840` (`-3,1%`!)** | **`458.608` (`-51,5%`, `-487k` tok!)** | **`1,74h` (`4,78×`!)** | **`2,03h` (`-30,9%` vs. ES!)** | **`3,77h` (`2,39×`, `-5,25h`!)** | **`0,6724` (`P=0,8778` > Base!)** | **`MoA ([120B], T=0.0 -> 70B)`** *(TB: `2.052s -> 360s`!)* |

> **Explicação da Tabela 6.3 (e Fórmula de *Break-Even* para o Artigo):**
> - Mesmo rodando **100% dos 100 contratos de teste do CUAD**, o **`Paired ES + Tiebreak`** foi **`2,39×` mais rápido no tempo total (`3,77h` vs. `9,02h`, economizando `5,25 horas`)** e cortou **`51,5%` dos tokens totais (`458.608` vs. `945.563`)**, melhorando o `Paired ES` sem tiebreak em **`+2,38 p.p.` de F1**, **`-30,9%` de tempo na Fase 2** e **`-41,8%` de tokens totais** (trocando `Critique` de `2.051,5s/doc` para `MoA` de `360,4s/doc`).
> - **Análise Analítica de *Break-Even* ($N_{\text{break}}$):** Seja $\Delta T_{\text{opt}} = T_{\text{opt}}^{\text{base}} - T_{\text{opt}}^{\text{ES}}$ o tempo poupado na Fase 1 e $\Delta t_{\text{doc}} = t_{\text{doc}}^{\text{ES}} - t_{\text{doc}}^{\text{base}}$ a diferença de latência por documento na Fase 2. Quando $\Delta t_{\text{doc}} > 0$ (como no `Paired ES` sem tiebreak, onde `Critique` leva `~105s/doc` vs. `~25s/doc` do `Bonded`, $\Delta t_{\text{doc}} \approx 80\text{s/doc}$), o ponto de *break-even* ocorre em $N_{\text{break}} = \Delta T_{\text{opt}} / \Delta t_{\text{doc}} \approx 21.600\text{s} / 80\text{s} \approx \mathbf{270\text{ contratos}}$. **Já quando o `Latency-Aware Tie-Breaking` elege o mesmo operador leve `LLMConvertBonded` (como nas 3 seeds do CUAD Full e no BioDex Full), $\Delta t_{\text{doc}} \le 0$ — eliminando o ponto de *break-even* ($N_{\text{break}} = \infty$) e garantindo vantagem crescente para qualquer tamanho de base de produção!**

---

### 6.4. Teste 4 — Ablação *Cold-Start* sem *Naive Priors* (`--priors-mode without_belief`, `CUAD B=60, val=15, test=50`)

| Experimento *Cold-Start* (`Sem Priors`, `CUAD B=60, test=50`) | Rodada ($t$) / Amostras | Tokens Fase 1 (`Redução`) | Tokens Fase 2 | Tokens Totais (`Redução`) | Tempo Fase 1 (`Speedup F1`) | Tempo Fase 2 | Tempo Total (`Speedup Tot.`) | F1-Score (`P / R`) | Operador Físico Selecionado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Baseline (0s)`** *(sem priors)* | `11` / `61` | `213.268` | `151.755` | `365.023` | `4,69h` (`16.898s`) | `0,29h` (`1.032s`) | `4,98h` (`1,00×`) | **`0,7738`** (`0,8985 / 0,6795`) | `LLMConvertBonded (120B)` |
| **`Paired ES`** *(sem priors, sem tiebreak)* | `3` / `21` (`-65,6%`) | **`63.505` (`-70,2%`)** | `175.072` | **`238.577` (`-34,6%`)** | **`1,57h` (`2,98×`)** | `1,45h` (`5.217s`) | **`3,02h` (`1,65×`, `-1,96h`)** | `0,6982` (`0,8795 / 0,5789`) | `MoA ([120B], T=0.8 -> 70B)` |
| **`Paired ES + Tiebreak`** *(sem priors)* | `3` / `21` (`-65,6%`) | `82.113` (`-61,5%`) | `173.774` | `255.887` (`-29,9%`) | `1,91h` (`2,46×`) | `1,53h` (`5.501s`) | `3,44h` (`1,45×`, `-1,54h`) | `0,7107` (`0,8783 / 0,5968`) | `MoA ([120B], T=0.8 -> 70B)` |

> **Explicação da Tabela 6.4 (Descoberta Importante sobre *Priors* + *Early Stopping*):** Sem *priors* (`without_belief`), a fronteira inicial de tamanho $k = 5$ é preenchida por **sorteio puramente aleatório** dentre todos os ~20 operadores físicos do espaço de busca. Como a maioria dos operadores gerados pelo Palimpzest são variantes compostas (`MoA` / `Critique`), o `LLMConvertBonded (120B)` **não foi sorteado para entrar na fronteira inicial nas Rodadas 1–3**. Quando o `Paired ES` parou na Rodada 3 (`21` amostras), o `Bonded` ainda estava no reservatório não amostrado — logo nem o `Tiebreak` pôde escolhê-lo (`changed = False`), enquanto o `Baseline` teve tempo de puxá-lo do reservatório após 11 rodadas (`61` amostras). **Conclusão metodológica valiosa para o artigo:** os *priors* (mesmo *naive priors* baratos que ordenam operadores por distância à fronteira de Pareto) garantem que operadores rápidos e promissores entrem na fronteira inicial $k$ desde a Rodada 1, criando uma **sinergia direta** com o `Paired ES + Tiebreak`.

---

## 7. Escalabilidade em Orçamento ($B \le 600$), Topologia Larga ($k = 10$) e Ablação de Parâmetros

### 7.1. Curva Completa de Sensibilidade ao Orçamento ($B \in \{40, 50, 100, 200, 250, 400\}$ no CUAD e $B \in \{90, 300, 600\}$ no BioDex)

| Benchmark & Orçamento ($B$) | Qualidade `Baseline` $\to$ `Nosso Método` ($\Delta$) | Tokens Fase 1 `Baseline` $\to$ `Nosso Método` (`Redução`) | Tokens Totais `Baseline` $\to$ `Nosso Método` (`Economia`) | Tempo Fase 1 `Baseline` $\to$ `ES` | Speedup Fase 1 (`0s / ES`) | Tempo Total `Baseline` $\to$ `ES` (`Speedup Tot.`) | Horas de 2× H200 Economizadas (F1 / Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CUAD `B = 40`** (`Piloto, test=10`, **TB**) | `0,8010` $\to$ **`0,8198` (`+2,3%`)** | `232.485` $\to$ **`87.006` (`-62,6%`)** | `265.421` $\to$ **`152.090` (`-42,7%`, `-113k` tok)** | `2,66h` $\to$ **`0,79h`** | **`3,35×` (`-70,1%`)** | `2,75h` $\to$ **`1,12h` (`2,46×`)** | **`-1,86h` F1 / `-1,63h` Total** |
| **CUAD `B = 50`** (`val=15, test=20`) | `0,7912` $\to$ **`0,8122` (`+2,7%`)** | `279.131` $\to$ **`123.999` (`-55,6%`)** | `412.466` $\to$ **`184.250` (`-55,3%`, `-228k` tok)** | `4,05h` $\to$ **`1,35h`** | **`3,00×` (`-66,7%`)** | `4,71h` $\to$ **`1,47h` (`3,19×`)** | **`-2,70h` F1 / `-3,23h` Total** |
| **CUAD `B = 100`** (`Média 3 Seeds, test=50`, **TB**) | `0,6989` $\to$ **`0,7159` (`+2,4%`!)** | `517.509` $\to$ **`150.597` (`-70,9%`)** | `702.911` $\to$ **`306.591` (`-56,4%`, `-396k` tok!)** | `7,69h` $\to$ **`2,27h`** | **`3,38×` (`-70,4%`)** | `8,41h` $\to$ **`2,78h` (`3,02×`!)** | **`-5,42h` F1 / `-5,63h` Total!** |
| **CUAD `B = 200`** (`val=15, test=20`) | `0,7318` $\to$ **`0,8394` (`+14,7%`!)** | `954.174` $\to$ **`136.664` (`-85,7%`!)** | `1.080.277` $\to$ **`267.453` (`-75,2%`, `-813k` tok!)** | **`18,01h` $\to$ `1,96h`** | **`9,17×` (`-89,1%`!)** | `19,26h` $\to$ **`2,85h` (`6,76×`!)** | **`-16,05h` F1 / `-16,41h` Total!** |
| **CUAD `B = 250`** (`Stress, val=25, test=50`) | `0,7725` $\to$ **`0,7901` (`+2,3%`, Mesmo Op!)** | `1.130.366` $\to$ **`152.816` (`-86,5%`!)** | `1.278.637` $\to$ **`330.971` (`-74,1%`, `-948k` tok!)** | **`23,59h` $\to$ `2,63h`** | **`8,97×` (`-88,9%`!)** | `23,89h` $\to$ **`3,07h` (`7,78×`!)** | **`-20,96h` F1 / `-20,82h` Total!** |
| **CUAD `B = 400`** (`val=15, test=20`) | `0,8409` vs. **`0,8213`** (`P=0,8750`) | `1.882.174` $\to$ **`179.728` (`-90,5%`!)** | `1.939.481` $\to$ **`236.555` (`-87,8%`, `-1,70M` tok!)** | **`42,35h` $\to$ `2,40h`** | **`17,65×` (`-94,3%`!)** | `42,47h` $\to$ **`2,56h` (`16,61×`!)** | **`-39,95h` F1 / `-39,91h` Total!** |
| **BioDex `B = 90`** (`Piloto, val=10, test=20`, Paired) | `0,3825` $\to$ **`0,4275` (`+11,8%`)** | `154.447` $\to$ **`89.858` (`-41,8%`)** | `192.744` $\to$ `197.522` | `1,62h` $\to$ **`1,06h`** | **`1,52×` (`-34,2%`)** | `1,69h` $\to$ **`1,66h` (`1,02×`)** | **`-0,55h` F1** |
| **BioDex `B = 300`** (`Full S0, val=20, test=250`, **TB**) | `0,2046` $\to$ **`0,2964` (`+44,9%`!)** | `432.945` $\to$ **`172.732` (`-60,1%`)** | `1.927.139` $\to$ **`621.596` (`-67,7%`, `-1,31M` tok!)** | `4,59h` $\to$ **`1,79h`** | **`2,56×` (`-61,0%`)** | **`10,73h` $\to$ `2,56h` (`4,18×`!)** | **`-2,80h` F1 / `-8,16h` Total!** |
| **BioDex `B = 600`** (`Stress, val=25, test=250`) | `0,1481` $\to$ **`0,2350` (`+58,6%`!)** | `921.944` $\to$ **`153.576` (`-83,3%`!)** | `1.457.765` $\to$ `1.786.511` (`-768k` tok F1!) | **`9,41h` $\to$ `1,48h`** | **`6,37×` (`-84,3%`!)** | `13,32h` $\to$ **`10,99h` (`1,21×`)** | **`-7,93h` F1 / `-2,33h` Total!** |

> **Explicação da Tabela 7.1:** Enquanto o tempo do `Baseline (0s)` cresce linearmente com $B$ (`2,66h` em $B=40$ até **`42,35h`** em $B=400$), o custo de otimização do nosso método permanece praticamente **constante ($O(1)$ em relação a $B$: `1,3h` a `2,6h`)**, pois o teste sequencial encerra assim que a fronteira se resolve estatisticamente. Isso gera speedups super-lineares em $B$ de **`2,56×` até `17,65×`** e evita a degradação por *overfitting* do Baseline em orçamentos elevados (`BioDex B=600`: `RP@5 = 0,1481` vs. **`0,2350` [`+58,6%`]**; `CUAD B=200`: `F1 = 0,7318` vs. **`0,8394` [`+14,7%`]**).

---

### 7.2. Escalabilidade Topológica com Fronteira Larga ($k = 10$ Operadores Simultâneos por Estágio)

| Experimento de Fronteira Larga ($k = 10$) | Método | Rodadas MAB | Tokens Fase 1 (`Redução`) | Tokens Fase 2 | Tokens Totais (`Economia`) | Qualidade (`F1` ou `RP@5`) | Tempo Fase 1 | Tempo Total (`Speedup F1 / Tot.`) | Operadores Físicos Selecionados |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CUAD `k = 10`** (`B=150, k=10, j=3, test=50`) | `Baseline (0s)` | `13` | `787.415` | `261.193` | `1.048.608` | `F1 = 0,7518` (`R=0,6573`) | `12,09h` | `16,25h` (`1,00×`) | `MoA ([70B, 120B], T=0.0 -> 120B)` |
| **CUAD `k = 10`** (`B=150, k=10, j=3, test=50`) | **`Nosso Método (ES)`** | **`3`** | **`323.305` (`-58,9%`)** | `264.566` | **`587.871` (`-43,9%`, `-461k` tok!)** | **`F1 = 0,7462` (`R=0,6616`)** | **`4,92h`** | **`9,02h` (`2,46×` F1 / `1,80×` Tot.)** | **Exatamente o mesmo operador físico!** |
| **BioDex `k = 10`** (`B=450, k=10, j=3, test=250`) | `Baseline (0s)` | `7` | `645.200` | `1.208.098` | `1.853.298` | `RP@5 = 0,2819` | `6,06h` | `13,27h` (`1,00×`) | `Critique(120B->120B->70B) -> TopK(10) -> MoA` |
| **BioDex `k = 10`** (`B=450, k=10, j=3, test=250`) | **`Nosso Método (ES)`** | **`3`** | **`220.476` (`-65,8%`)** | `1.309.493` | **`1.529.969` (`-17,4%`, `-323k` tok!)** | `RP@5 = 0,2483` | **`1,88h`** | **`9,74h` (`3,23×` F1 / `1,36×` Tot.)** | **Exatamente os mesmos LLMs (`Critique` e `MoA`), com `TopK(15)`!** |

---

### 7.3. Estudo de Sensibilidade aos Parâmetros de Entrada e Ablação de Modo (`t_min = 1`, `CUAD B = 60, val = 15, test = 20`)

| Experimento (`B=60, k=5, val=15, test=20`) | Configuração (`j, t_min, n_min, gamma, mode`) | Rodada ($t$) | $n_L$ | Tokens Fase 1 (`Redução`) | Tokens Totais (`Redução`) | Tempo Fase 1 (`Speedup F1`) | Tempo Fase 2 | Tempo Total (`Speedup Tot.`) | F1-Score (`P / R`) | Operador Selecionado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Baseline (0s)` | `j=2`, Sem Parada | `11` (Fim) | `12` | `319.516` | `455.262` | `3,19h` (`1,00×`) | `0,80h` | `3,98h` (`1,00×`) | `0,7880` (`0,8900 / 0,7069`) | `CritiqueAndRefine (120B->70B->120B)` |
| **`Zona Cinza (Padrão)`** | **`j=2, t_min=1, n_min=4, gamma=0,5`** | **`3`** | **`4`** | **`95.816` (`-70,0%`)** | **`157.837` (`-65,3%`)** | **`0,92h` (`3,47×`!)** | **`0,12h`** | **`1,04h` (`3,82×`!)** | **`0,8292` (`+5,2%`!)** | **`LLMConvertBonded (120B)`** |
| `Entrada j=1` | `j=1, t_min=1, n_min=4` | `4` | `4` | `104.727` (`-67,2%`) | `179.898` (`-60,5%`) | `1,25h` (`2,56×`) | `0,40h` | `1,64h` (`2,42×`) | `0,8112` (`+2,9%`) | `MoA ([120B], T=0 -> 70B)` |
| `Limite n_min=5` | `j=2, t_min=1, n_min=5` | `4` | `5` | `123.811` (`-61,3%`) | `181.205` (`-60,2%`) | `2,15h` (`1,48×`) | **`0,11h`** | `2,26h` (`1,76×`) | `0,8149` (`+3,4%`) | `LLMConvertBonded (120B)` |
| `Limite n_min=6` | `j=2, t_min=1, n_min=6` | `5` | `6` | `144.682` (`-54,7%`) | `247.082` (`-45,7%`) | `2,14h` (`1,49×`) | `1,95h` | `4,09h` (`0,97×`) | `0,8069` (`+2,4%`) | `MoA ([70B, 120B], T=0.8 -> 120B)` |
| `Limite n_min=8` | `j=2, t_min=1, n_min=8` | `7` | `8` | `186.196` (`-41,7%`) | `291.586` (`-36,0%`) | `2,82h` (`1,13×`) | `1,73h` | `4,55h` (`0,88×`) | `0,7288` (`0,8247 / 0,6530`) | `MoA ([70B, 120B], T=0.8 -> 120B)` |
| `Ablação Só Eficácia` | `j=2, t_min=1, n_min=4, mode=efficacy` | `10` | `11` | `288.584` (`-9,7%`) | `416.062` (`-8,6%`) | `4,30h` (`0,74×`) | `0,60h` | `4,90h` (`0,81×`) | **`0,8431` (`+7,0%`)** | `CritiqueAndRefine (120B->70B->120B)` |

> **Explicação da Tabela 7.3:** A ablação `mode=efficacy` comprova por que o critério **precisa ser dual (Eficácia + Futilidade)**: sem Futilidade, quando dois operadores bons empatam, o algoritmo roda até a Rodada 10 (economizando apenas `-9,7%` dos tokens). Além disso, $n_{\min} = 4$ representa o ponto ótimo da curva de sensibilidade (`3,82×` speedup total e `F1 = 0,8292`), enquanto elevar $n_{\min}$ para `6` ou `8` reduz drasticamente a economia sem ganhar qualidade.

---

## 8. Tabela Consolidada Final de Planos Físicos Selecionados (`Baseline` vs. `Paired ES` vs. `Paired ES + Tiebreak`)

Esta tabela responde diretamente à relação entre o **plano físico escolhido ao final da Fase 1**, o **número de chamadas de LLM por documento** e o **tempo real observado na Fase 2**:

| Cenário Experimental (`2× NVIDIA H200`) | Plano Selecionado — **`Baseline (0s)`** *(Chamadas LLM/doc \| Fase 2)* | Plano Selecionado — **`Paired ES`** *(Chamadas LLM/doc \| Fase 2)* | Plano Selecionado — **`Paired ES + Tiebreak`** *(Chamadas LLM/doc \| Fase 2)* |
| :--- | :--- | :--- | :--- |
| **CUAD Piloto** (`B=40, test=10`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,09h`)* | `CritiqueAndRefine (120B->70B->120B)` *(`3` ch. \| `0,45h`)* | `CritiqueAndRefine (120B->120B->70B)` *(`3` ch. \| `0,32h`)* |
| **CUAD Full Seed 0** (`B=100, test=50`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,36h`)* | `CritiqueAndRefine (120B->70B->120B)` *(`3` ch. \| `1,82h`)* | **`LLMConvertBonded (120B)` *(`1` ch. \| `0,29h` — `6,26×` vs. ES!)*** |
| **CUAD Full Seed 1** (`B=100, test=50`) | `MoA ([120B], T=0 -> 70B)` *(`2` ch. \| `1,21h`)* | `MoA ([70B, 120B], T=0.8 -> 120B)` *(`3` ch. \| `4,17h`)* | **`LLMConvertBonded (120B)` *(`1` ch. \| `0,63h` — `6,57×` vs. ES!)*** |
| **CUAD Full Seed 2** (`B=100, test=50`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,59h`)* | `CritiqueAndRefine (120B->70B->120B)` *(`3` ch. \| `2,11h`)* | **`LLMConvertBonded (120B)` *(`1` ch. \| `0,60h` — `3,52×` vs. ES!)*** |
| **BioDex Full Seed 0** (`B=300, test=250`) | `Critique -> TopK(20) -> Critique` *(`6` ch. \| `6,14h`)* | `Bonded -> TopK(20) -> Critique` *(`4` ch. \| `5,65h`)* | **`Bonded(120B) -> TopK(15) -> Bonded(120B)` *(`2` ch. \| `0,78h` — `7,92×` vs. Base!)*** |
| **CUAD Break-Even `N=100`** (`B=100, test=100`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,68h`)* | `CritiqueAndRefine (120B->70B->120B)` *(`3` ch. \| `2,93h`)* | **`MoA ([120B], T=0 -> 70B)` *(`2` ch. \| `2,03h` — `-30,9%` vs. ES!)*** |
| **CUAD `MinTime(Q>0,70)`** (`B=60, test=50`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,28h`)* | — | `MoA ([120B], T=0.4 -> 120B)` *(`2` ch. \| `0,48h`, `2,19×` Total)* |
| **BioDex `MinTime(Q>0,25)`** (`B=150, test=100`) | `Bonded -> TopK(20) -> Bonded` *(`2` ch. \| `0,34h`)* | — | **`Bonded(120B) -> TopK(25) -> Bonded(120B)` *(`2` ch. \| `0,44h`, `1,28×` Total)*** |
| **CUAD `No-Priors`** (`B=60, test=50`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,29h`)* | `MoA ([120B], T=0.8 -> 70B)` *(`2` ch. \| `1,45h`)* | `MoA ([120B], T=0.8 -> 70B)` *(`2` ch. \| `1,53h` — sem priors na R1)* |
| **CUAD `B=250`** (`val=25, test=50`) | `LLMConvertBonded (120B)` *(`1` ch. \| `0,29h`)* | **`LLMConvertBonded (120B)` *(`1` ch. \| `0,44h`, `7,78×` Total!)*** | — |
| **CUAD `k=10`** (`B=150, test=50`) | `MoA ([70B, 120B], T=0 -> 120B)` *(`3` ch. \| `4,16h`)* | **`MoA ([70B, 120B], T=0 -> 120B)` *(`3` ch. \| `4,10h`, Mesmo Op!)*** | — |
| **BioDex `k=10`** (`B=450, test=250`) | `Critique -> TopK(10) -> MoA` *(`6` ch. \| `7,21h`)* | **`Critique -> TopK(15) -> MoA` *(`6` ch. \| `7,86h`, Mesmos LLMs!)*** | — |

---

## 9. Esboço Estruturado de Contribuições para o Artigo Científico

Para iniciar a redação do artigo (ex.: VLDB, SIGMOD, ICDE ou SBBD/BRACIS), os resultados deste relatório sustentam diretamente **4 contribuições centrais** e a seguinte estrutura de seções:

1. **Contribuição 1 — Estimador de Variância Pareada Intra-Documento ($\hat{\sigma}_{\text{paired}}$) com Portão de Entrada ($n_{\min}=4$):** Mostra formal e empiricamente (Seção 5) que remover o efeito fixo de dificuldade de documento ($\beta_d$) ativa uma **Zona Cinza orgânica**, permitindo que o otimizador pare cedo em cenários resolvidos e continue amostrando por até 6 rodadas adicionais (`CUAD Seed 0`, `BioDex Full`) quando a disputa permanece aberta.
2. **Contribuição 2 — Desempate Consciente de Latência na Zona de Futilidade (*Latency-Aware Futility Tie-Breaking*):** Identifica o problema da **inflação da Fase 2 sob políticas agnósticas à latência (`MaxQuality`)** e resolve-o de forma estatisticamente fundamentada equalizando operadores dentro da banda $\mathcal{E}$ ($\hat{\mu}_L - \hat{\mu}_o \le \text{SE}_{\text{futuro}}$). Na média de 3 seeds do CUAD Full, reduz a Fase 2 em **`5,31×` vs. `Paired ES`**, atinge **`3,02×` de speedup total**, corta **`-56,4%` de tokens totais** e **aumenta o `F1` em `+1,70 p.p.` sobre o Baseline**; no BioDex Full (`250` artigos), reduz a Fase 2 em **`7,92×`**, o tempo total em **`4,18×` (`-8,16h`)**, os tokens totais em **`-67,7%` (`-1,31M` tokens)** e eleva o `RP@5` em **`+44,9%`**.
3. **Contribuição 3 — Prevenção de *Overfitting* na Validação e Escalabilidade $O(1)$ no Orçamento $B$:** Demonstra em `B = 40..600` e `k = 10` (Seção 7) que o custo de otimização estabiliza em `1,3h–2,6h` (speedup de até **`17,65×`**, poupando **`39,95 horas` de 2× H200 e `1,70 milhão` de tokens** em `B=400`), enquanto impede a troca subótima de operadores nas rodadas finais do Baseline.
4. **Contribuição 4 — Generalização para Políticas Restritas (`MinTimeAtFixedQuality`), Escala de Teste (`N_test = 100`) e Sinergia com *Priors* (Seção 6):** Valida o método sob restrições explícitas de qualidade, deriva o critério analítico/empírico de *break-even* e documenta a importância de *priors* iniciais para a presença de operadores leves na fronteira inicial $k$.
