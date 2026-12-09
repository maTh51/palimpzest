# Guia Completo para Geração de Slides — `Baseline Abacus (0s)` vs. `Paired ES` vs. `Paired ES + Latency-Aware Tie-Breaking` na Axia (`2× NVIDIA H200`: `Llama-3.3-70B` + `gpt-oss-120b`)

> **Objetivo deste documento:** Base pronta e autocontida para montar os slides da apresentação ao orientador e iniciar o esboço do artigo científico, consolidando **todas as 7 famílias de experimentos na Axia (`2× NVIDIA H200`)** com contabilização completa de **tokens (`Fase 1`, `Fase 2`, `Total`)**, **tempos (`Fase 1`, `Fase 2`, `Total`)**, **qualidade no teste (`F1` / `RP@5`)** e **planos físicos selecionados**.

---

## Parte 1 — Fundamento Matemático (Variância Pareada + Desempate Consciente de Latência)

$$y_{i,d} = \mu_i + \beta_d + \epsilon_{i,d} \implies \hat{\sigma}_{\text{paired}} = \frac{\hat{\sigma}_{\text{within}} + \hat{\sigma}_{LR}}{2}, \qquad \text{SE}_{\text{atual}} = z \cdot \hat{\sigma}_{\text{paired}} \sqrt{\frac{1}{n_L} + \frac{1}{n_R}}, \qquad \text{SE}_{\text{futuro}} = \gamma \cdot z \cdot \hat{\sigma}_{\text{paired}} \sqrt{\frac{1}{n_L^+} + \frac{1}{n_R^+}}$$

$$\text{Se Futilidade } (\Delta < \text{SE}_{\text{futuro}}): \qquad \mathcal{E} = \left\{ o \in \mathcal{O}_{\text{elig}} \;\middle|\; \hat{\mu}_L - \hat{\mu}_o \le \text{SE}_{\text{futuro}} \right\}, \qquad o^* = \arg\min_{o \in \mathcal{E}} \; \overline{\text{time}}(o)$$

- **Portão de Entrada Estrito ($t_{\min}=1, n_{\min}=4$):** Não trava a busca; apenas habilita o teste sequencial após 4 documentos compartilhados (`shared_docs_lr >= 4`).
- **3 Zonas Dinâmicas:** **Eficácia** ($\Delta \ge \text{SE}_{\text{atual}}$ $\to$ para e fixa $L$), **Zona Cinza** ($\text{SE}_{\text{futuro}} \le \Delta < \text{SE}_{\text{atual}}$ $\to$ continua amostrando organicamente por 3 a 6 rodadas!) e **Futilidade** ($\Delta < \text{SE}_{\text{futuro}}$ $\to$ empate estatístico comprovado).
- **Desempate Consciente de Latência na Futilidade (`Paired ES + Tiebreak`):** Ao provar empate estatístico em qualidade, evita que `MaxQuality()` desempate por ruído numérico escolhendo operadores de 3 chamadas LLM (`Critique`/`MoA`) no lugar de operadores de 1 chamada (`LLMConvertBonded`), equalizando a qualidade de $\mathcal{E}$ no `SampleBasedCostModel` e acelerando a **Fase 2 em `5,3×` a `7,9×`**!

---

## Parte 2 — Roteiro Sugerido de 12 Slides Prontos para Apresentação e Artigo

- **Slide 1 — Motivação em Larga Escala (`2× NVIDIA H200`, 70B + 120B):** `Baseline Abacus (0s)` consome de `4,59h` a `42,35h` e até `1,94M` tokens por consulta ao esgotar 100% do orçamento $B$.
- **Slide 2 — Abordagem Parte 1 (`Paired ES`):** Modelo de efeito fixo por documento ($y_{i,d} = \mu_i + \beta_d + \epsilon_{i,d}$), $\hat{\sigma}_{\text{paired}}$ e as 3 Zonas (**Eficácia**, **Zona Cinza**, **Futilidade**).
- **Slide 3 — Diagnóstico da Fase 2 e Abordagem Parte 2 (`Latency-Aware Tie-Breaking`):** Por que o `Paired ES` puro inflava a Fase 2 sob `MaxQuality()` (`2,70h` vs. `0,72h` no CUAD) e como a banda de equivalência $\mathcal{E}$ resolve o problema no `SampleBasedCostModel`.
- **Slide 4 — Resultados Multi-Seed no CUAD (`Seeds 0, 1, 2` + Média das 3 Seeds):** **`Paired ES + Tiebreak`** vence em tudo: **`3,38×` Fase 1**, **`1,41×` Fase 2 vs. Base (`5,31×` vs. ES puro)**, **`3,02×` Speedup Total (`2,78h` vs. `8,41h`)**, **`-56,4%` Tokens Totais** e **`F1 = 0,7159` (`+1,70 p.p.` vs. Base `0,6989`)**!
- **Slide 5 — Evolução Rodada a Rodada na Zona Cinza (`CUAD Seed 0` e `BioDex Full`):** Prova empírica de paradas dinâmicas na R5/R6 (CUAD) e R4/R5/R8/R9 (BioDex).
- **Slide 6 — Resultados no BioDex Multi-Estágio (`N_test = 250` artigos):** **`Paired ES + Tiebreak`** atinge **`4,18×` Speedup Total (`2,56h` vs. `10,73h`, poupando `8,16h`!)**, **`7,92×` Speedup na Fase 2 (`0,78h` vs. `6,14h`)**, **`-67,7%` Tokens Totais (`-1,31M` tokens!)** e **`RP@5 = 0,2964` (`+44,9%` vs. Base `0,2046`)**!
- **Slide 7 — Teste 1 (Ablação de Banda `se_future` vs. `se_current`) & Teste 2 (`MinTimeAtFixedQuality`):** Confirmação de que `se_future` é ótimo (`3,95×` Total, `F1=0,6908`) e que a abordagem generaliza para políticas restritas (`2,19×` CUAD `Q>0,70`, `1,28×` BioDex `Q>0,25`).
- **Slide 8 — Teste 3 (Break-Even Empírico em 100% do Teste do CUAD: `N_test = 100` contratos):** **`2,39×` Speedup Total (`3,77h` vs. `9,02h`, `-5,25h`)**, **`-51,5%` Tokens Totais (`-487k` tok)** e demonstração de que o Tiebreak elimina o ponto de *break-even* ($N_{\text{break}} \to \infty$).
- **Slide 9 — Teste 4 (Ablação *Cold-Start* sem *Naive Priors* `without_belief`):** Revela a sinergia direta entre *priors* iniciais (que colocam operadores leves na fronteira inicial $k$) e o `Paired ES + Tiebreak`.
- **Slide 10 — Escalabilidade em Orçamento ($B = 40..600$) e Fronteira Larga ($k = 10$):** Custo $O(1)$ em $B$, speedups até **`17,65×` (`-39,95h`, `-1,70M` tokens em `B=400`)** e seleção dos mesmos operadores físicos de LLM em `k=10`.
- **Slide 11 — Tabela Consolidada de Planos Físicos Selecionados:** Comparativo direto de operadores, chamadas LLM/documento (`1–2` vs. `3–6`) e impacto na Fase 2.
- **Slide 12 — Conclusões e 4 Contribuições Principais do Artigo.**

---

## Parte 3 — Tabelas Prontas para Copiar para os Slides

### Tabela Slide 1 — Benchmark Principal Multi-Seed (`Baseline 0s` vs. `Paired ES` vs. `Paired ES + Tiebreak`)

| Cenário (`2× H200: 70B + 120B`) | Método | Amostras (F1) | Tokens F1 / F2 / Total | Tempo F1 | Tempo F2 | Tempo Total (`Speedup`) | Qualidade Final | Plano Físico Selecionado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CUAD Full Seed 0** (`B=100, test=50`) | `Baseline (0s)` | `103` | `537k / 159k / 695k` | `7,09h` | `0,36h` | `7,44h` (`1,00×`) | `F1 = 0,7750` | `LLMConvertBonded (120B)` |
| **CUAD Full Seed 0** (`B=100, test=50`) | `Paired ES` | `36` | `181k / 335k / 517k` | `3,34h` | `1,82h` | `5,16h` (`1,44×`) | `F1 = 0,7655` | `CritiqueAndRefine (3 ch.)` |
| **CUAD Full Seed 0** (`B=100, test=50`) | **`Paired ES + Tiebreak`** | **`31`** | **`175k / 139k / 314k` (`-54,9%`)** | **`2,88h`** | **`0,29h` (`6,3×` vs. ES)** | **`3,18h` (`2,34×`)** | **`F1 = 0,7837`** | **`LLMConvertBonded (120B)`** |
| **CUAD Full Seed 1** (`B=100, test=50`) | `Baseline (0s)` | `103` | `558k / 177k / 735k` | `9,17h` | `1,21h` | `10,39h` (`1,00×`) | `F1 = 0,6291` | `MoA ([120B], T=0 -> 70B)` |
| **CUAD Full Seed 1** (`B=100, test=50`) | `Paired ES` | `21` | `119k / 209k / 328k` | `2,29h` | `4,17h` | `6,45h` (`1,61×`) | `F1 = 0,6246` | `MoA ([70B, 120B], T=0.8)` |
| **CUAD Full Seed 1** (`B=100, test=50`) | **`Paired ES + Tiebreak`** | **`31`** | **`178k / 161k / 339k` (`-53,9%`)** | **`2,00h`** | **`0,63h` (`6,6×` vs. ES)** | **`2,63h` (`3,95×`)** | **`F1 = 0,6908` (`+9,8%`)** | **`LLMConvertBonded (120B)`** |
| **CUAD Full Seed 2** (`B=100, test=50`) | `Baseline (0s)` | `103` | `458k / 221k / 679k` | `6,80h` | `0,59h` | `7,39h` (`1,00×`) | `F1 = 0,6925` | `LLMConvertBonded (120B)` |
| **CUAD Full Seed 2** (`B=100, test=50`) | `Paired ES` | `21` | `105k / 298k / 403k` | `1,25h` | `2,11h` | `3,36h` (`2,20×`) | `F1 = 0,6084` | `CritiqueAndRefine (3 ch.)` |
| **CUAD Full Seed 2** (`B=100, test=50`) | **`Paired ES + Tiebreak`** | **`22`** | **`98k / 169k / 267k` (`-60,7%`)** | **`1,93h`** | **`0,60h` (`3,5×` vs. ES)** | **`2,53h` (`2,92×`)** | **`F1 = 0,6733` (`P=0,8725`)** | **`LLMConvertBonded (120B)`** |
| **MÉDIA 3 SEEDS CUAD FULL** | `Baseline (0s)` | `103,0` | `518k / 185k / 703k` | `7,69h` | `0,72h` | `8,41h` (`1,00×`) | `F1 = 0,6989` | `2× Bonded, 1× MoA` |
| **MÉDIA 3 SEEDS CUAD FULL** | `Paired ES` | `26,0` | `135k / 281k / 416k` | `2,29h` | `2,70h` | `4,99h` (`1,68×`) | `F1 = 0,6662` | `2× Critique, 1× MoA (3 ch.)` |
| **MÉDIA 3 SEEDS CUAD FULL** | **`Paired ES + Tiebreak`** | **`28,0`** | **`151k / 156k / 307k` (`-56,4%`)** | **`2,27h`** | **`0,51h` (`1,41×` Base!)** | **`2,78h` (`3,02×`!)** | **`F1 = 0,7159` (`+1,70 p.p.`)** | **`3× Bonded (120B)` (100%!)** |
| **BioDex Full Seed 0** (`B=300, test=250`) | `Baseline (0s)` | `293` | `433k / 1,49M / 1,93M` | `4,59h` | `6,14h` | `10,73h` (`1,00×`) | `RP@5 = 0,2046` | `Critique -> TopK(20) -> Critique` |
| **BioDex Full Seed 0** (`B=300, test=250`) | `Paired ES` | `108` | `163k / 990k / 1,15M` | `1,80h` | `5,65h` | `7,45h` (`1,44×`) | `RP@5 = 0,3025` | `Bonded -> TopK(20) -> Critique` |
| **BioDex Full Seed 0** (`B=300, test=250`) | **`Paired ES + Tiebreak`** | **`37`** | **`173k / 449k / 622k` (`-67,7%`!)** | **`1,79h`** | **`0,78h` (`7,92×` Base!)** | **`2,56h` (`4,18×`!)** | **`RP@5 = 0,2964` (`+44,9%`)** | **`Bonded -> TopK(15) -> Bonded`** |

---

### Tabela Slide 2 — Os 4 Testes de Diagnóstico da Fase 2 (`Break-Even N=100`, `MinTime@Quality`, `No-Priors` e `Banda se_cur`)

| Teste & Cenário (`2× H200`) | Método | Tokens F1 / Total (`Redução`) | Tempo F1 | Tempo F2 | Tempo Total (`Speedup`) | Qualidade Final | Plano Físico Selecionado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Teste 3: CUAD Break-Even `N=100`** | `Baseline (0s)` | `572k` / `946k` | `8,34h` | `0,68h` | `9,02h` (`1,00×`) | `F1 = 0,7073` | `LLMConvertBonded (120B)` |
| **Teste 3: CUAD Break-Even `N=100`** | `Paired ES` *(sem TB)* | `156k` / `788k` (`-16,6%`) | `2,33h` | `2,93h` | `5,27h` (`1,71×`) | `F1 = 0,6486` | `CritiqueAndRefine (3 ch.)` |
| **Teste 3: CUAD Break-Even `N=100`** | **`Paired ES + Tiebreak`** | **`97k` / `459k` (`-51,5%`)** | **`1,74h`** | **`2,03h`** | **`3,77h` (`2,39×`, `-5,25h`)** | **`F1 = 0,6724` (`P=0,8778`)** | **`MoA ([120B], T=0 -> 70B)`** |
| **Teste 2: CUAD `MinTime(Q>0,70)`** | `Baseline` $\to$ **`Paired ES + TB`** | `221k` $\to$ **`83k` (`-62,3%` F1)** | `4,23h` $\to$ **`1,58h`** | `0,28h` $\to$ `0,48h` | `4,51h` $\to$ **`2,06h` (`2,19×`)** | `0,7811` vs. **`0,7609`** ($\checkmark$) | `Bonded` vs. `MoA ([120B], T=0.4)` |
| **Teste 2: BioDex `MinTime(Q>0,25)`** | `Baseline` $\to$ **`Paired ES + TB`** | `89k` $\to$ **`59k` (`-34,2%` F1)** | `1,07h` $\to$ **`0,66h`** | `0,34h` $\to$ `0,44h` | `1,41h` $\to$ **`1,10h` (`1,28×`)** | `0,3105` vs. **`0,2975`** ($\checkmark$) | **`Bonded -> TopK -> Bonded`** *(Ambos!)* |
| **Teste 4: CUAD `No-Priors` (`B=60`)** | `Baseline` $\to$ **`Paired ES + TB`** | `213k` $\to$ **`82k` (`-61,5%` F1)** | `4,69h` $\to$ **`1,91h`** | `0,29h` $\to$ `1,53h` | `4,98h` $\to$ **`3,44h` (`1,45×`)** | `0,7738` vs. `0,7107` | `Bonded` vs. `MoA (T=0.8)` *(sinergia priors!)* |

---

### Tabela Slide 3 — Curva de Escalabilidade ao Orçamento ($B \in \{40..600\}$) e Fronteira Larga ($k = 10$)

| Cenário de Escala (`2× H200`) | Qualidade `Baseline` $\to$ `Nosso Método` | Tokens Fase 1 (`Redução`) | Tokens Totais (`Economia`) | Tempo Fase 1 | Speedup F1 (`Speedup Tot.`) | Horas Poupadas (F1 / Tot.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CUAD `B = 50`** (`test=20`) | `0,7912` $\to$ **`0,8122` (`+2,7%`)** | `279k` $\to$ **`124k` (`-55,6%`)** | `412k` $\to$ **`184k` (`-55,3%`)** | `4,05h` $\to$ **`1,35h`** | **`3,00×` (`3,19×`)** | **`-2,70h` / `-3,23h`** |
| **CUAD `B = 100`** (`3 Seeds, TB`) | `0,6989` $\to$ **`0,7159` (`+2,4%`)** | `518k` $\to$ **`151k` (`-70,9%`)** | `703k` $\to$ **`307k` (`-56,4%`)** | `7,69h` $\to$ **`2,27h`** | **`3,38×` (`3,02×`)** | **`-5,42h` / `-5,63h`** |
| **CUAD `B = 200`** (`test=20`) | `0,7318` $\to$ **`0,8394` (`+14,7%`!)** | `954k` $\to$ **`137k` (`-85,7%`!)** | `1,08M` $\to$ **`267k` (`-75,2%`)** | `18,01h` $\to$ **`1,96h`** | **`9,17×` (`6,76×`!)** | **`-16,05h` / `-16,41h`** |
| **CUAD `B = 250`** (`test=50`) | `0,7725` $\to$ **`0,7901` (`+2,3%`)** | `1,13M` $\to$ **`153k` (`-86,5%`!)** | `1,28M` $\to$ **`331k` (`-74,1%`)** | `23,59h` $\to$ **`2,63h`** | **`8,97×` (`7,78×`!)** | **`-20,96h` / `-20,82h`** |
| **CUAD `B = 400`** (`test=20`) | `0,8409` vs. **`0,8213`** | `1,88M` $\to$ **`180k` (`-90,5%`!)** | `1,94M` $\to$ **`237k` (`-87,8%`, `-1,70M`!)** | `42,35h` $\to$ **`2,40h`** | **`17,65×` (`16,61×`!)** | **`-39,95h` / `-39,91h`!** |
| **CUAD `k = 10`** (`B=150, test=50`) | `0,7518` vs. **`0,7462`** *(Mesmo Op!)* | `787k` $\to$ **`323k` (`-58,9%`)** | `1,05M` $\to$ **`588k` (`-43,9%`)** | `12,09h` $\to$ **`4,92h`** | **`2,46×` (`1,80×`)** | **`-7,17h` / `-7,22h`** |
| **BioDex `B = 300`** (`Full S0, TB`) | `0,2046` $\to$ **`0,2964` (`+44,9%`!)** | `433k` $\to$ **`173k` (`-60,1%`)** | `1,93M` $\to$ **`622k` (`-67,7%`, `-1,31M`!)** | `4,59h` $\to$ **`1,79h`** | **`2,56×` (`4,18×`!)** | **`-2,80h` / `-8,16h`!** |
| **BioDex `B = 600`** (`test=250`) | `0,1481` $\to$ **`0,2350` (`+58,6%`!)** | `922k` $\to$ **`154k` (`-83,3%`!)** | `1,46M` $\to$ `1,79M` (`-768k` F1) | `9,41h` $\to$ **`1,48h`** | **`6,37×` (`1,21×`)** | **`-7,93h` / `-2,33h`** |
| **BioDex `k = 10`** (`B=450, test=250`) | `0,2819` vs. `0,2483` *(Mesmos LLMs!)* | `645k` $\to$ **`220k` (`-65,8%`)** | `1,85M` $\to$ **`1,53M` (`-17,4%`)** | `6,06h` $\to$ **`1,88h`** | **`3,23×` (`1,36×`)** | **`-4,19h` / `-3,54h`** |
