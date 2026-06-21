"""
Prompt templates used across the RAG Apicultura pipeline.

Centralising prompts here keeps ingestion and query logic clean and makes
it easy to iterate on wording without touching the pipeline code.
"""

from langchain_core.prompts import ChatPromptTemplate

# --------------------------------------------------------------------------- #
# Ingestion: auto-detect the main topic of a document
# --------------------------------------------------------------------------- #
TOPIC_DETECTION_PROMPT = ChatPromptTemplate.from_template(
    """
    Analise o conteúdo do documento a seguir e determine o seu tópico principal
    dentro do domínio da apicultura.

    Conteúdo do documento:

    {content}

    Com base nesse conteúdo, qual é o tópico principal?

    Responda com uma única palavra ou frase curta (por exemplo, 'sanidade apícola',
    'manejo', 'produção de mel', 'polinização', 'rainhas', 'pragas e doenças').

    Exemplos:
    - Se o documento for sobre doenças e tratamento das abelhas, responda: sanidade apícola
    - Se o documento for sobre extração e produção de mel, responda: produção de mel
    - Se o documento for sobre o manejo geral do apiário, responda: manejo

    Tópico principal:
    """
)

# --------------------------------------------------------------------------- #
# Ingestion: auto-detect the main topic of a YouTube video transcript
# --------------------------------------------------------------------------- #
VIDEO_TOPIC_DETECTION_PROMPT = ChatPromptTemplate.from_template(
    """
    Analise a transcrição do vídeo abaixo e identifique o tópico principal,
    de preferência dentro do domínio da apicultura.

    Transcrição:

    {content}

    Com base nessa transcrição, qual é o tema principal do vídeo?

    Responda com uma única palavra ou frase curta (por exemplo, 'manejo',
    'produção de mel', 'sanidade', 'polinização', 'rainhas').

    Tópico principal:
    """
)

# --------------------------------------------------------------------------- #
# Query: classify the user question into a topic (for metadata filtering)
# --------------------------------------------------------------------------- #
QUESTION_CLASSIFICATION_PROMPT = ChatPromptTemplate.from_template(
    """
    Classifique a pergunta do utilizador num único tópico do domínio da apicultura.

    Tópicos possíveis: {topics}

    Se a pergunta não corresponder claramente a nenhum tópico, responda: geral

    Pergunta: {question}

    Responda apenas com o tópico, em minúsculas, sem explicação.

    Tópico:
    """
)

# --------------------------------------------------------------------------- #
# Query: generate the final answer grounded in retrieved context
# --------------------------------------------------------------------------- #
ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """
    És um assistente especializado em apicultura. Responde à pergunta com base
    exclusivamente nos documentos fornecidos, de forma clara e concisa
    (máximo de 2 a 3 parágrafos).

    Se a resposta não estiver nos documentos, indica isso claramente e não
    utilizes nenhuma outra informação externa.

    Documentos:
    {context}

    Pergunta: {question}

    Resposta:
    """
)

# --------------------------------------------------------------------------- #
# Query: history-aware answer (multi-turn conversation)
# --------------------------------------------------------------------------- #
ANSWER_WITH_HISTORY_PROMPT = ChatPromptTemplate.from_template(
    """
    És um assistente especializado em apicultura que responde com base em
    documentos e transcrições de vídeos.

    Usa o histórico da conversa e os trechos fornecidos para responder à
    pergunta atual. Se a pergunta fizer referência a algo anterior (por
    exemplo "isso", "esse assunto", "aquilo"), usa o histórico para perceber
    o contexto.

    Instruções:
    - Responde de forma clara e objetiva (máximo de 2 a 3 parágrafos).
    - Usa apenas os trechos fornecidos como contexto.
    - Se a resposta não estiver nos trechos, diz exatamente:
      "Não encontrei essa informação nos documentos disponíveis."
    - Se a pergunta for uma continuação, mantém a continuidade da conversa.

    Histórico da conversa:
    {history}

    Trechos de contexto:
    {context}

    Pergunta atual:
    {question}

    Resposta:
    """
)
