# Classificação de Lesões Dermatoscópicas sob Forte Desbalanceamento (DermaMNIST 64×64)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masteryogo/pesquisa-ia-dermatoscopia/blob/main/experimento_dermamnist.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C.svg)](experimento_dermamnist.ipynb)
<!-- Após publicar a release v1.0.0 no GitHub conectada ao Zenodo, substitua o badge abaixo pelo DOI gerado:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

Estudo experimental comparando baselines clássicos de Visão Computacional (descritores de cor RGB/HSV/CIE Lab, contraste centro-borda, LBP e HOG com `LightGBM` balanceado) contra redes convolucionais pré-treinadas (`ResNet-18`, com e sem mitigação de desbalanceamento) na classificação multiclasse de lesões dermatoscópicas em baixa resolução (`DermaMNIST 64×64`, derivado do `HAM10000`).

> **Relatório científico completo (PDF, 10 páginas):** [latex/main.pdf](latex/main.pdf)

---

## Pergunta de Pesquisa

> *Em imagens dermatoscópicas de baixa resolução (64×64) com forte desbalanceamento de classes (58,7×), em que medida redes neurais convolucionais pré-treinadas (`ResNet-18`) com mitigação de desbalanceamento (perda ponderada suavizada e data augmentation fiel ao domínio) superam baselines clássicos de cor e textura, bem como a própria `ResNet-18` padrão, na detecção de lesões minoritárias e clinicamente críticas (como melanoma), considerando sensibilidade, desempenho balanceado e custo de inferência?*

---

## Resultados no Conjunto de Teste Congelado (`n = 2.005`, CPU)

Todos os modelos foram avaliados sob o split oficial do `DermaMNIST` (`7.007` treino / `1.003` validação / `2.005` teste), sem vazamento de dados (*data leakage*) e com intervalos de confiança de 95% estimados via *bootstrap* (1.000 reamostragens):

| Modelo | Accuracy | Balanced Acc (IC 95%) | Macro-F1 | Macro AUC | Recall Melanoma | Recall Malig. Médio | Treino (s) | Inferência (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dummy_Majority` | 0,6688 | 0,1429 [0,143; 0,143] | 0,1145 | 0,5000 | 0,0000 | 0,0000 | 0,0 | 0,00 |
| `Classic_LGBM_Balanced` | 0,7621 | 0,5155 [0,477; 0,552] | 0,5200 | 0,9327 | 0,5561 | 0,5292 | 91,1 | 7,10 |
| `ResNet18_Standard` | **0,8125** | 0,5933 [0,547; 0,636] | **0,6388** | 0,9414 | 0,4036 | 0,5144 | 1.069,7 | **5,86** |
| **`ResNet18_Weighted_Aug`** | 0,7327 | **0,6850 [0,644; 0,727]** | 0,5899 | **0,9480** | **0,7578** | **0,6353** | 2.025,4 | 6,06 |

### Principais achados

- **Armadilha da acurácia global:** a `ResNet18_Standard` obteve a maior acurácia (81,25%), mas detectou apenas **40,36% dos melanomas** (90/223), classificando **105 melanomas (47,1%)** como nevo benigno (`nv`).
- **Ganho significativo com perda ponderada e augmentation dermatoscópico (`hue=0`):** a `ResNet18_Weighted_Aug` elevou a **Balanced Accuracy para 0,6850** (+9,17 p.p. sobre a `ResNet18_Standard` e +16,95 p.p. sobre o `LightGBM` clássico, sem sobreposição nos ICs 95%), atingiu **Macro ROC-AUC de 0,9480** e aumentou o **Recall de Melanoma para 75,78%** (+35,42 p.p.), reduzindo falsos negativos `mel -> nv` de 105 para **13 casos (-87,6%)**.
- **Trade-off explícito:** o aumento de sensibilidade nas classes minoritárias reduz a precisão do melanoma (0,5921 para 0,4005) e o Macro-F1 (0,6388 para 0,5899), ao mesmo tempo em que eleva a precisão da classe benigna `nv` para **96,49%** (perfil coerente com triagem assistida de alta sensibilidade).

![Comparação de Modelos](latex/figuras/fig4_comparacao_modelos_clean.png)

![Matrizes de Confusão Normalizadas](latex/figuras/fig5_matrizes_confusao.png)

---

## Estrutura do Repositório

```text
pesquisa-ia-dermatoscopia/
├── experimento_dermamnist.ipynb   # Notebook completo e granular (Colab / Kaggle / local)
├── requirements.txt               # Dependências Python do experimento
├── CITATION.cff                   # Metadados de citação (GitHub / Zenodo)
├── LICENSE                        # Licença MIT (código)
├── resultados/
│   └── resumo_resultados.json     # Métricas brutas, ICs 95%, matrizes e exemplos de erro
└── latex/
    ├── main.tex                   # Código-fonte LaTeX do artigo (10 páginas)
    ├── referencias.bib            # Referências BibTeX verificadas (DOIs reais)
    ├── main.pdf                   # Relatório final compilado
    └── figuras/                   # Figuras em 300 DPI usadas no artigo
```

---

## Como Reproduzir

### 1. Google Colab (recomendado)
Clique no botão **Open in Colab** no topo desta página, ative **GPU T4** em *Ambiente de execução > Alterar o tipo de ambiente de execução* e execute todas as células (`Ctrl+F9`). O dataset `DermaMNIST` (`size=64`) é baixado automaticamente via `medmnist`, sem necessidade de credenciais externas.

### 2. Kaggle Notebooks
Importe `experimento_dermamnist.ipynb` via **File > Import Notebook** (ou diretamente pela URL do GitHub), habilite **Internet** nas configurações do notebook e selecione acelerador **GPU T4 x2** ou **CPU**.

### 3. Execução local (Python)
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook experimento_dermamnist.ipynb
```

### 4. Compilação do relatório LaTeX
```bash
cd latex
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Autoria e Contexto Acadêmico

- **Instituição / Curso:** UNINOVAFAPI, Ciência da Computação
- **Disciplina:** Introdução à Inteligência Artificial
- **Professor:** Júlio Ribeiro
- **Integrantes:** João Pedro Matos, Helton Soares, João Guilherme Magalhães, Izaque Alves, Melchisedek Lima e Thalys Henrique

## Como Citar

Use o botão **Cite this repository** no GitHub ou consulte [CITATION.cff](CITATION.cff).

## Aviso de Uso e Licenças

- **Uso estritamente acadêmico:** este repositório é um protótipo educacional e de pesquisa em Visão Computacional. Os modelos aqui apresentados **não** constituem dispositivo médico nem devem ser utilizados para diagnóstico clínico autônomo.
- **Licenças:** o código-fonte deste repositório está sob licença [MIT](LICENSE). Os dados do `DermaMNIST` (derivado do `HAM10000`, Tschandl et al., 2018; Yang et al., 2023) são distribuídos originalmente sob licença **CC BY-NC 4.0** (uso não comercial).
