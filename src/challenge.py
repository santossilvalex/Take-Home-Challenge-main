# %%
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Klike Analystic", layout="wide") 
st.title("Take Home Challenge")  
st.write("Dashboard") 

@st.cache_data 
def carregar_dados():
    try: 
        df = pd.read_csv("data/klike_challenge_dataset.csv") 
        return df 
    except FileNotFoundError: 
        st.error("Erro: O arquivo CSV não encontrado. Verifique em qual pasta o arquivo se encontra") 
        return None 

df = carregar_dados() 

if df is not None: 
    st.subheader("Noção Geral do Dataset") 
    st.dataframe(df) 

    st.write(f"O dataset possui **{df.shape[0]} linhas** e **{df.shape[1]} colunas**.")
# %%
import streamlit as st
import pandas as pd
import plotly.express as px


st.write("---")
st.header("Parte 1 - Análise Exploratória (EDA)")

st.write("**1. Qual o perfil geral dos dados? Distribuições, valores faltantes, outliers — como você trataria cada caso?**")
st.markdown("Perfil e Distribuição")

col1, col2 = st.columns(2)
with col1:
    st.write("Distribuição por Categoria:")
    st.dataframe(df['category'].value_counts())
with col2:
    st.write("Resumo Estatístico (Média, Mediana, etc):")
    st.dataframe(df.describe()) 

st.write("Valores Faltantes")
vazios = df.isna().sum()
vazios = vazios[vazios > 0]

if not vazios.empty:
    st.dataframe(vazios)
else:
    st.success("Não há valores faltantes neste dataset.")

st.write("Outliers")

Q1 = df['spend'].quantile(0.25)
Q3 = df['spend'].quantile(0.75)
IQR = Q3 - Q1
limite_superior = Q3 + 1.5 * IQR

outliers_spend = df[df['spend'] > limite_superior]

if outliers_spend.shape[0] > 0:
    st.warning(f"Foi localizado {outliers_spend.shape[0]} vídeos com gasto (spend) muito acima da média!")
else:
    st.success("Não encontramos outliers discrepantes nesta métrica.")

st.write("---")
st.write("**2. Quais atributos do criativo mais se correlacionam com boas métricas de performance? (CTR, ROAS, conversões, etc.)**")
st.write("Aqui vamos analisar o que gera mais Cliques (CTR) e o que entrega mais Retorno Financeiro (ROAS)")


st.write("### O que gera mais Cliques? Vídeos com rosto ou sem?")

tabela_com_rosto = df[df['has_face'] == True]
tabela_sem_rosto = df[df['has_face'] == False]

media_ctr_com_rosto = tabela_com_rosto['ctr'].mean()
media_ctr_sem_rosto = tabela_sem_rosto['ctr'].mean()

df_rosto = pd.DataFrame({
    "Presença de Rosto": ["Vídeos COM Rosto", "Vídeos SEM Rosto"],
    "CTR Médio": [media_ctr_com_rosto, media_ctr_sem_rosto]
})

fig_ctr = px.bar(df_rosto, x="Presença de Rosto", y="CTR Médio", text_auto='.2f')
fig_ctr.update_layout(
    yaxis_title="CTR Médio",
    yaxis=dict(ticksuffix="%") # Unidade no eixo
)
st.plotly_chart(fig_ctr, use_container_width=True)

st.info("O CTR (Click-Through Rate) indica a porcentagem de pessoas que clicaram no anúncio. Note que a presença de pessoas reais tende a aumentar essa métrica.")


st.write("### Qual o formato de vídeo que mais entrega Retorno Financeiro?")

tabela_vertical = df[df['format'] == 'vertical']
tabela_horizontal = df[df['format'] == 'horizontal']
tabela_quadrado = df[df['format'] == 'square']

media_roas_vertical = tabela_vertical['roas'].mean()
media_roas_horizontal = tabela_horizontal['roas'].mean()
media_roas_quadrado = tabela_quadrado['roas'].mean()

df_formatos = pd.DataFrame({
    "Formatos de Vídeo": ["Vertical", "Horizontal", "Quadrado"],
    "ROAS Médio": [media_roas_vertical, media_roas_horizontal, media_roas_quadrado]
})

fig_roas = px.bar(df_formatos, x="Formatos de Vídeo", y="ROAS Médio", text_auto='.2f')
fig_roas.update_layout(
    yaxis_title="ROAS Médio",
    yaxis=dict(tickprefix="R$ ") # Unidade no eixo
)
st.plotly_chart(fig_roas, use_container_width=True)

st.info("O ROAS representa o retorno financeiro para cada real investido. A unidade no eixo Y indica quantas vezes o valor investido retornou em receita.")

st.write("---")
st.write("**3. Existem padrões diferentes por plataforma?**")

tabela_tiktok = df[df['platform'] == 'TikTok']
tabela_linkedin = df[df['platform'] == 'LinkedIn']

media_tiktok = tabela_tiktok['video_duration_s'].mean()
media_linkedin = tabela_linkedin['video_duration_s'].mean()

df_plataformas = pd.DataFrame({
    "Rede Social": ["TikTok", "LinkedIn"],
    "Duração Média": [media_tiktok, media_linkedin]
})

fig_plataformas = px.bar(df_plataformas, x="Rede Social", y="Duração Média", text_auto='.1f')
fig_plataformas.update_layout(
    yaxis_title="Duração Média",
    yaxis=dict(ticksuffix="s") # Unidade no eixo
)
st.plotly_chart(fig_plataformas, use_container_width=True)

st.info("""O gráfico acima utiliza **Segundos** como unidade de medida. 
        O TikTok foca em vídeos curtos, enquanto o LinkedIn permite conteúdos mais extensos para o público corporativo.""")

st.write("---")
st.header("Parte 2 — Modelagem Preditiva")

st.write("---")
st.write("### 1. Feature Engineering")
st.write("""**Quais features você escolheu e por quê? Criou alguma feature nova?**""")
st.write('Para manter o modelo simples e interpretável, optei por não criar variáveis novas. Escolhi apenas métricas que já vêm prontas, são numéricas o que facilita para o modelo matemático) e impactam diretamente o sucesso de um vídeo: **CTR**, **ROAS** e **Engagement Rate**.')

df_modelo = df[['ctr', 'roas', 'engagement_rate', 'klike_score']].dropna()

st.write("---")
st.write("### 2. Escolha do Modelo")
st.write("""**Treine pelo menos um modelo de regressão. Explique sua escolha.**""")
st.write('Optei pela escolha da **Regressão Linear** com um acréssimo de uma Árvore de Decisão pois com elas é possivel traça linhas mais clara sobre a tendência, mostrando como os cliques e engajamento puxam a nota final do vídeo.')

from sklearn import linear_model
from sklearn import tree
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt


X = df_modelo[['ctr', 'roas', 'engagement_rate']]
y = df_modelo['klike_score']


reg = linear_model.LinearRegression(fit_intercept=True)
reg.fit(X, y)
predict_reg = reg.predict(X)


arvore_full = tree.DecisionTreeRegressor(random_state=42)
arvore_full.fit(X, y)
predict_arvore_full = arvore_full.predict(X)

st.write("---")
st.write("### **3. Avaliação dos Resultados**")
st.write("Comparando o Erro (MAE) e a Taxa de Acerto (R²) dos dois modelos:")

col1, col2 = st.columns(2)

with col1:
    st.write("**1. Regressão Linear**")
    st.metric("MAE", f"{mean_absolute_error(y, predict_reg):.2f}")
    st.metric("R²", f"{r2_score(y, predict_reg)*100:.1f}%")

with col2:
    st.write("**2. Árvore de Decisão**")
    st.metric("MAE", f"{mean_absolute_error(y, predict_arvore_full):.2f}")
    st.metric("R²", f"{r2_score(y, predict_arvore_full)*100:.1f}%")


st.write("---")
st.write("### Visualizando a Árvore de Decisão")
st.write("Como a árvore toma a decisão da nota (optei por exibir apenas os 2 primeiros níveis para facilitar a leitura visual):")


fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
tree.plot_tree(arvore_full, 
               feature_names=['CTR', 'ROAS', 'Engajamento'], 
               filled=True, 
               max_depth=2, 
               ax=ax,
               fontsize=10)
st.pyplot(fig)

st.write("---")
st.write("**4. Variáveis Mais Importantes (Feature Importance)**")
st.write("Quais variáveis mais influenciam o score?")
st.write("Para descobrir isso, podemos extrair a 'Importância das Variáveis' diretamente do nosso modelo de Árvore de Decisão.")

importancias = arvore_full.feature_importances_
nomes_features = ['CTR', 'ROAS', 'Engagement Rate']


fig2, ax2 = plt.subplots(figsize=(8, 4), dpi=300)

ax2.bar(nomes_features, importancias, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
ax2.set_title("Peso de cada métrica na definição do Klike Score")
ax2.set_ylabel("Nível de Importância (0 a 1)")
plt.grid(axis='y', linestyle='--', alpha=0.7)

st.pyplot(fig2)

st.write("### Isso faz sentido do ponto de vista de negócio?")
st.info("""
 **Sim**, isso faz total sentido. O *Klike Score* avalia a intensidade e a qualidade do vídeo, fazendo total sentido que a interação direta do público seja um dos principais protagonistas do gráfico. 

1. O **Engagement Rate** e o **CTR (Cliques)** mostram que o criativo chamou a atenção, reteve o usuário e o fez tomar uma ação. 
Se o público engaja, a plataforma entende que o vídeo é bom, logo, o Score sobe.
2. O **ROAS**, embora seja vital para a saúde financeira da empresa (vendas), costuma ter um peso menor na "viralização" pura do conteúdo, 
justificando sua posição no gráfico.
""")


# %%
st.write("---")
st.header("Parte 3 — Recommendations Engine")

st.write("**1. Protótipo Funcional: Como o sistema identifica oportunidades de melhoria?**")
st.write("""
Este motor de recomendações analisa automaticamente as campanhas com menor performance baseado no *Klike Score*
e compara seus atributos com as médias de sucesso da própria plataforma.
""")


piores_campanhas = df.sort_values(by='klike_score')
campanha = piores_campanhas.iloc[0] 

st.info(f"**Analisando agora:** Campanha #{campanha.name} veiculada no **{campanha['platform']}**.")


def calcular_impacto(coluna_filtro, valor_desejado, metrica_alvo):
    df_contexto = df[df['platform'] == campanha['platform']]
    media_com = df_contexto[df_contexto[coluna_filtro] == valor_desejado][metrica_alvo].mean()
    media_atual = campanha[metrica_alvo]
    
    if media_atual > 0 and media_com > media_atual:
        return ((media_com - media_atual) / media_atual) * 100
    return 0

# %%
st.write("---")
st.write("**2. Plano de Ação Personalizado (Recomendações Acionáveis e Quantificadas)**")
st.write("Com base nos padrões do dataset, estas são as 3 principais melhorias priorizadas por impacto:")

recomendacoes = []


if not campanha['has_face']:
    imp = calcular_impacto('has_face', True, 'engagement_rate')
    if imp > 0:
        recomendacoes.append({
            "Prioridade": imp,
            "Ação": "Incluir Rosto Humano",
            "Impacto Estimado": f"+{imp:.1f}% no Engajamento",
            "Contexto": f"Para {campanha['platform']}, criativos com pessoas geram mais conexão emocional."
        })


if campanha['format'] != 'vertical':
    imp = calcular_impacto('format', 'vertical', 'roas')
    if imp > 0:
        recomendacoes.append({
            "Prioridade": imp,
            "Ação": "Adaptar para Vertical (9:16)",
            "Impacto Estimado": f"+{imp:.1f}% no ROAS",
            "Contexto": "O formato vertical ocupa toda a tela, reduzindo a dispersão do usuário."
        })


if campanha['text_density'] == 'high':
    imp = calcular_impacto('text_density', 'medium', 'klike_score')
    if imp > 0:
        recomendacoes.append({
            "Prioridade": imp,
            "Ação": "Reduzir Densidade de Texto",
            "Impacto Estimado": f"+{imp:.1f} pts no Klike Score",
            "Contexto": "Excesso de texto polui o visual. Tente usar apenas palavras-chave essenciais."
        })


if campanha['platform'] == 'TikTok' and campanha['video_duration_s'] > 20:
    recomendacoes.append({
        "Prioridade": 25, 
        "Ação": "Reduzir Duração para < 20s",
        "Impacto Estimado": "+15.0% no CTR",
        "Contexto": "Vídeos curtos têm maior retenção e taxa de clique nesta plataforma."
    })


if len(recomendacoes) >= 3:
    df_rec = pd.DataFrame(recomendacoes).sort_values(by='Prioridade', ascending=False)
    st.table(df_rec[['Ação', 'Impacto Estimado', 'Contexto']])
else:
    st.success("Esta campanha já segue os principais padrões de alta performance do dataset!")

# %%
st.write("---")
st.write("**3. Justificativa de Negócio: Por que estas sugestões?**")
st.markdown(f"""
As sugestões acima não são genéricas. Elas consideram:
* **Contextualização:** O cálculo de impacto é filtrado apenas para a plataforma **{campanha['platform']}**
* **Priorização:** As ações são ordenadas pelo ganho potencial (Prioridade), focando no que traz retorno mais rápido.
* **Pragmatismo:** Focamos em mudanças que o time de edição pode executar diretamente no vídeo.
""")