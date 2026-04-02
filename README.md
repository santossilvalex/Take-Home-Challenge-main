# 📊 Klike Analytics - Take Home Challenge

Este projeto consiste em um dashboard interativo desenvolvido em **Python** utilizando **Streamlit**, focado na análise de performance de criativos de vídeo. O sistema realiza desde a análise exploratória de dados (EDA) até a entrega de um motor de recomendações baseado em modelos de **Machine Learning**.

---

## 🛠️ Como Executar o Projeto

1.  **Pré-requisitos:** Certifique-se de ter o **Python ^3** instalado e o arquivo `klike_challenge_dataset.csv` no mesmo diretório do script.
2.  **Instalação de Dependências:**
    ```bash
    pip install streamlit pandas scikit-learn matplotlib
    ```
3.  **Execução:**
    Como o código está estruturado para Streamlit, execute o comando abaixo no terminal do VS Code:
    ```bash
    streamlit run .\src\challenge.py
    ```
    *(Nota: Se estiver usando o arquivo .ipynb, exporte-o como .py ou rode as células de visualização conforme necessário).*

---

## Visão de Produto

### 1. Extração de Features Adicionais 
Se eu tivesse acesso aos arquivos originais de vídeo (além dos metadados), extrairia as seguintes variáveis técnicas para refinar o modelo:
* **Ritmo de Edição:** Frequência de cortes por segundo. Vídeos dinâmicos costumam ter maior retenção em plataformas como TikTok.
* **Análise de Sentimento Visual:** Identificar expressões faciais (alegria, urgência) do apresentador para medir o impacto emocional e conexão.
* **Hook Efficiency:** Avaliar os primeiros 3 segundos do vídeo (OCR para textos na tela e análise de movimento) para correlacionar com o CTR inicial.
* **Speech-to-Text (NLP):** Transcrever o áudio para identificar palavras-chave e "gatilhos mentais" que geram mais conversões.

### 2. Recommendations Engine em Produção
Para colocar o motor de recomendações em produção de forma escalável, eu seguiria esta arquitetura:
* **Ingestão de Dados:** Pipelines automatizados (ETL) consumindo APIs das plataformas (Meta Ads, TikTok Business, LinkedIn) para coleta em tempo real.
* **Orquestração:** Uso de **Airflow** para garantir que os dados sejam limpos (Camadas Silver/Gold) e o modelo seja re-treinado periodicamente.
* **Serving (API):** O modelo de Árvore de Decisão seria exposto via **FastAPI** dentro de um container **Docker**.
* **Integração de Produto:** O sistema seria integrado diretamente no fluxo de criação. Ao subir um vídeo para revisão, o motor já forneceria o "Plano de Ação" e a nota estimada antes do investimento em mídia.

### 3. Melhorias Futuras e Experimentos
Com mais tempo de desenvolvimento, eu focaria em:
* **Clusterização de Criativos:** Usar **K-Means** para agrupar vídeos por "estilo" (ex: Unboxing, Tutorial, Meme) e identificar o que funciona melhor por nicho.
* **Análise de Ad Fatigue:** Um modelo de série temporal para prever quando o ROAS começará a cair, sugerindo o momento exato da troca do criativo.
* **Interpretabilidade:** Adicionar valores de SHAP para explicar visualmente ao usuário por que aquela recomendação foi feita (ex: "Sua nota subiu 15% devido à presença de rosto humano").

---

## 📈 Resumo do Processo de Pensamento 

### Parte 1: Análise Exploratória (EDA)
* **Qualidade dos Dados:** O script trata valores faltantes e identifica outliers de investimento (`spend`) através do cálculo de **IQR (Intervalo Interquartil)**.
* **Insights de Performance:** O código comprovou que a presença de **rostos humanos** aumenta o CTR médio e que o formato **Vertical** domina o ROAS.
* **Segmentação por Plataforma:** Analisamos que o TikTok performa melhor com vídeos curtos e rápidos, enquanto o LinkedIn permite vídeos mais extensos para o público corporativo.

### Parte 2: Modelagem Preditiva
* **Modelos:** Implementação de **Regressão Linear** para tendências e **Árvore de Decisão** para capturar relações complexas entre CTR, Engajamento e o Klike Score.
* **Avaliação:** Utilizamos métricas de erro (**MAE**) e taxa de acerto (**R²**) para comparar os modelos, demonstrando a importância das variáveis de engajamento na nota final.

### Parte 3: Motor de Recomendações
* **Diferencial:** As recomendações não são genéricas. O script possui uma função `calcular_impacto` que compara a campanha atual com a média da **plataforma específica**, priorizando ações baseadas em ganho real (ex: adaptação para 9:16 ou inclusão de rostos).

---
**Desenvolvido por:** Alexsander  
*Estudante de Ciência de Dados*
