# RAG Apicultura 🐝

Assistente de perguntas e respostas sobre **apicultura**, construído com
**Retrieval-Augmented Generation (RAG)** usando LangChain, OpenAI e Chroma.

O sistema ingere conteúdo de **duas fontes** — PDFs e transcrições de vídeos do
YouTube — deteta automaticamente o tópico, divide o texto em chunks, gera
embeddings e armazena-os numa base vetorial. Depois responde a perguntas com
base apenas nesse conteúdo, com **memória de conversa** e **filtros de metadados**.

## Funcionalidades

- 📄 **Ingestão de PDFs** (caminho local ou URL)
- 🎥 **Ingestão de vídeos do YouTube** (via transcrição automática)
- 🏷️ **Deteção automática de tópico** por LLM (com normalização)
- 🧠 **Memória de conversa** (respostas com contexto do histórico)
- 🔎 **Filtros de metadados** — nível de acesso (`public`/`premium`), fonte, tópico, vídeo
- ♻️ **Ingestão idempotente** (IDs determinísticos + reset → reingerir nunca duplica)
- 🌐 **API REST (FastAPI)** e **interface de chat (Gradio)**

## Estrutura do projeto

```
rag-apicultura/
├─ app/
│  ├─ ingest.py     # Ingestão de PDFs, vídeos do YouTube e pastas (biblioteca)
│  ├─ query.py      # Pergunta/resposta com memória e filtros de metadados
│  ├─ youtube.py    # Extração de ID e transcrição do YouTube
│  ├─ api.py        # API HTTP (FastAPI)
│  ├─ ui.py         # Interface de chat (Gradio)
│  ├─ config.py     # Configuração central (modelos, chunking, vector store, env)
│  ├─ prompts.py    # Templates de prompts (deteção de tópico, resposta)
│  └─ utils.py      # Helpers de texto (limpeza, normalização, erros amigáveis)
├─ data/
│  ├─ public/       # PDFs de acesso PÚBLICO  (ingeridos ao iniciar)
│  └─ premium/      # PDFs de acesso PREMIUM  (ingeridos ao iniciar)
├─ storage/
│  └─ chroma_db/    # Base vetorial local (criada quando não se usa Chroma Cloud)
├─ tests/           # Testes unitários (pytest)
├─ .env             # Credenciais (preencher manualmente — git-ignored)
├─ requirements.txt
└─ README.md
```

> **Nota:** as pastas `data/public` e `data/premium` contêm um `.gitkeep` para
> serem versionadas mesmo vazias. A pasta `storage/chroma_db` é criada
> automaticamente na primeira ingestão local.

## Instalação

```bash
# 1. Criar e ativar um ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Configurar credenciais
#    Cria um ficheiro .env na raiz e preenche pelo menos OPENAI_API_KEY
```

### Credenciais e configuração (`.env`)

| Variável | Obrigatória | Descrição |
|----------|-------------|-----------|
| `OPENAI_API_KEY` | ✅ | Chave da API OpenAI (embeddings + chat) |
| `CHROMA_API_KEY` + `CHROMA_TENANT` | ❌ | Para usar Chroma Cloud. Se não preencheres, usa armazenamento local em `storage/chroma_db`. |
| `CHROMA_DATABASE` | ❌ | Base de dados no Chroma Cloud (default: `projeto`) |
| `COLLECTION_NAME` | ❌ | Nome da coleção Chroma (default: `apicultura`) |
| `LANGCHAIN_API_KEY` | ❌ | Ativa o tracing no LangSmith |
| `EMBEDDING_MODEL` | ❌ | Modelo de embeddings (default: `text-embedding-3-small`) |
| `CHAT_MODEL` | ❌ | Modelo de resposta (default: `gpt-4o-mini`) |
| `CLASSIFICATION_MODEL` | ❌ | Modelo leve para classificação (default: `gpt-3.5-turbo`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | ❌ | Tamanho/sobreposição dos chunks (default: `1000` / `200`) |
| `RETRIEVER_K` | ❌ | Nº de chunks recuperados por pergunta (default: `3`) |
| `YOUTUBE_LANGUAGES` | ❌ | Idiomas de transcrição preferidos (default: `pt,pt-PT,pt-BR,en`) |

> Sem `CHROMA_API_KEY` **e** `CHROMA_TENANT`, a base vetorial é persistida
> localmente em `storage/chroma_db`.

## Utilização

### 0. Biblioteca por pastas (acesso)

Coloca os PDFs nas pastas certas — o **nível de acesso é definido pela pasta**:

| Pasta | Nível de acesso | Quem vê |
|-------|-----------------|---------|
| `data/public/` | `public` | Todos (Standard e Premium) |
| `data/premium/` | `premium` | Apenas Premium |

Ao iniciar a app (`python -m app.ui`), **ambas as pastas são ingeridas
automaticamente**. A reingestão é idempotente (não duplica) graças a IDs
determinísticos por ficheiro.

```bash
# Ingerir as pastas manualmente (public + premium)
python -m app.ingest folders
```

### 1. Ingerir conteúdo avulso

```bash
# PDF (caminho local ou URL) — o 3.º argumento é o nível de acesso (default: public)
python -m app.ingest pdf "data/public/M1 APIC PROT.pdf"
python -m app.ingest pdf "data/premium/M2 APIC PROT.pdf" premium

# Vídeo do YouTube (URL ou ID)
python -m app.ingest youtube "https://www.youtube.com/watch?v=XXXXXXXXXXX"
```

### 2. Fazer perguntas (linha de comandos)

```bash
python -m app.ingest pdf "data/public/M1 APIC PROT.pdf"
python -m app.query "Explica a legislação apícola?"
```

### 3. Interface de chat (Gradio)

```bash
python -m app.ui            # inicia como Standard (público)
python -m app.ui premium    # inicia já com o perfil Premium selecionado
```

Ao iniciar, a app **ingere automaticamente** `data/public` (público) e
`data/premium` (premium). O perfil pode ser passado por linha de comandos
(`premium`/`standard`) e fica pré-selecionado — e visível — na interface:

- **👤 Standard** → consulta apenas conteúdo público (`data/public`)
- **⭐ Premium** → consulta conteúdo público **+** premium (`data/public` + `data/premium`)

Conteúdo adicionado manualmente na interface é ingerido no nível do perfil
selecionado. (Por segurança, a interface só mostra o perfil com que foi lançada,
para um utilizador não se autopromover a um nível que não tem.)

### 4. Servir via API HTTP

```bash
uvicorn app.api:app --reload
```

Endpoints:

| Método | Rota | Descrição |
|--------|------|-----------|
| `GET` | `/health` | Verificação de saúde |
| `POST` | `/ingest/pdf` | Ingestão de um PDF (caminho ou URL) |
| `POST` | `/ingest/youtube` | Ingestão da transcrição de um vídeo |
| `POST` | `/query` | Pergunta + resposta fundamentada |

```bash
# Ingestão de PDF
curl -X POST http://localhost:8000/ingest/pdf \
  -H "Content-Type: application/json" \
  -d '{"document_path": "data/public/M1 APIC PROT.pdf", "access_level": "public"}'

# Ingestão de vídeo do YouTube
curl -X POST http://localhost:8000/ingest/youtube \
  -H "Content-Type: application/json" \
  -d '{"url_or_id": "https://www.youtube.com/watch?v=XXXXXXXXXXX"}'

# Pergunta (com filtros opcionais)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual a melhor época para a colheita de mel?", "source_type": "youtube"}'
```

Documentação interativa (Swagger) em `http://localhost:8000/docs`.

## Testes

```bash
pytest
```

Os testes cobrem os helpers que **não exigem credenciais**: limpeza/normalização
de texto, mensagens de erro amigáveis, extração de ID do YouTube, construção do
filtro de metadados e formatação do histórico de conversa.

## Como funciona

### Ingestão (`app/ingest.py`)

1. **Carrega** o PDF (`PyPDFLoader`) ou a transcrição do YouTube (`app/youtube.py`).
2. **Deteta o tópico** automaticamente (LLM de classificação + `normalize_topic`).
3. **Limpa o texto** (`clean_documents`: normaliza espaços, remove números de página).
4. **Divide em chunks** (`RecursiveCharacterTextSplitter`, `CHUNK_SIZE`/`CHUNK_OVERLAP`).
5. **Enriquece com metadados** (`source_type`, `topic`, `access_level`, `doc_id`/`video_id`, `chunk_index`...).
6. **Gera embeddings e armazena no Chroma** com **IDs determinísticos** e um
   `delete` prévio do mesmo ficheiro/vídeo → reingerir é um *upsert*, nunca duplica.

### Inferência (`app/query.py`)

1. **Formata o histórico** da conversa (memória multi-turno, `format_chat_history`).
2. **Constrói o filtro de metadados** (`build_metadata_filter`): nível de acesso,
   fonte, tópico e/ou vídeo.
3. **Faz *similarity search*** no Chroma (`RETRIEVER_K` chunks).
4. **Gera a resposta** com o modelo de chat, fundamentada apenas no contexto
   recuperado (`ANSWER_WITH_HISTORY_PROMPT`). Se nada for encontrado, responde
   *"Não encontrei essa informação nos documentos disponíveis."*

### Filtros de acesso

- Utilizadores **premium** veem conteúdo `premium` **e** `public`.
- Os restantes veem apenas conteúdo `public`.

A regra é implementada em `build_metadata_filter`: para `premium` aplica
`access_level $in ["premium", "public"]`; caso contrário `access_level $eq "public"`.
