"""
RAG Facultad - Streamlit UI
Ejecutar: streamlit run app.py
"""

import tempfile
from pathlib import Path

import streamlit as st

from src.db import VectorStoreSQLite
from src.embedder import LocalEmbeddingProvider
from src.ingest import ChunkingConfig, PDFIngestor
from src.ollama_provider import OllamaProvider
from src.query import QAService
from src.reranker import CrossEncoderReranker

# ======================================================================
# Configuracion de pagina
# ======================================================================
st.set_page_config(
    page_title="RAG Facultad",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ======================================================================
# Inicializacion de estado (session_state)
# ======================================================================
DB_PATH = "study_vectors.db"


@st.cache_resource
def get_db() -> VectorStoreSQLite:
    return VectorStoreSQLite(DB_PATH)


@st.cache_resource
def get_embedder() -> LocalEmbeddingProvider:
    return LocalEmbeddingProvider(
        model_name="BAAI/bge-m3",
        batch_size=32,
        fp16=True,
        normalize_embeddings=True,
    )


@st.cache_resource
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        fp16=True,
        batch_size=32,
    )


@st.cache_resource
def get_ollama() -> OllamaProvider:
    return OllamaProvider()


def get_qa(use_reranker: bool = True) -> QAService:
    reranker = get_reranker() if use_reranker else None
    return QAService(
        embedding_provider=get_embedder(),
        db=get_db(),
        ollama=get_ollama(),
        reranker=reranker,
        retrieval_k=20,  # candidatos antes del reranking
    )


def get_ingestor() -> PDFIngestor:
    cfg = ChunkingConfig(
        mode=st.session_state.get("chunking_mode", "paragraph"),
        max_chunk_chars=st.session_state.get("max_chunk_chars", 2000),
        split_chunk_chars=st.session_state.get("split_chunk_chars", 800),
        overlap_chars=st.session_state.get("overlap_chars", 150),
    )
    return PDFIngestor(get_embedder(), get_db(), cfg)


# inicializar chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_subject" not in st.session_state:
    st.session_state.selected_subject = None

if "use_reranker" not in st.session_state:
    st.session_state.use_reranker = True

# ======================================================================
# Sidebar
# ======================================================================
with st.sidebar:
    st.title("RAG Facultad")
    st.caption("Herramienta de estudio con RAG")

    # ------------------------------------------------------------------
    # Seccion: materia
    # ------------------------------------------------------------------
    st.header("Materia")

    db = get_db()
    subjects = db.list_subjects()
    subject_names = [s["nombre"] for s in subjects]
    subject_slugs = {s["nombre"]: s["slug"] for s in subjects}

    # dropdown con search para seleccionar materia
    selected_name = st.selectbox(
        "Seleccionar materia",
        options=[""] + subject_names,
        index=0,
        placeholder="Buscar o seleccionar materia...",
    )

    if selected_name:
        st.session_state.selected_subject = subject_slugs[selected_name]
    else:
        st.session_state.selected_subject = None

    # crear nueva materia
    with st.expander("Crear nueva materia"):
        new_name = st.text_input("Nombre de la materia", key="new_subject_name")
        new_desc = st.text_input(
            "Descripcion (opcional)", key="new_subject_desc"
        )
        if st.button("Crear materia", use_container_width=True):
            if new_name.strip():
                slug = db.create_subject(new_name.strip(), new_desc.strip())
                st.success(f"Materia '{new_name}' creada (slug: {slug})")
                st.rerun()
            else:
                st.warning("Ingresa un nombre para la materia.")

    # mostrar info de la materia seleccionada
    if st.session_state.selected_subject:
        slug = st.session_state.selected_subject
        units = db.list_units(slug)
        n_chunks = db.count_chunks(slug)
        sources = db.get_sources(slug)

        st.markdown("---")
        st.markdown(f"**Materia activa:** {selected_name}")
        st.markdown(f"**Chunks totales:** {n_chunks}")
        if units:
            st.markdown(f"**Unidades:** {', '.join(str(u) for u in units)}")
        if sources:
            with st.expander("PDFs indexados"):
                for s in sources:
                    st.markdown(f"- {s}")

    # ------------------------------------------------------------------
    # Seccion: vectorizar nuevo contenido
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Vectorizar contenido")

    if not st.session_state.selected_subject:
        st.info("Selecciona o crea una materia primero.")
    else:
        unit_number = st.number_input(
            "Numero de unidad", min_value=1, value=1, step=1
        )
        uploaded_file = st.file_uploader(
            "Subir PDF para vectorizar",
            type=["pdf"],
            accept_multiple_files=False,
        )

        if uploaded_file and st.button(
            "Vectorizar PDF", use_container_width=True, type="primary"
        ):
            slug = st.session_state.selected_subject
            with st.spinner("Procesando PDF..."):
                # guardar archivo temporal
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf", delete=False
                ) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                progress_bar = st.progress(0, text="Iniciando...")

                def _progress(step: str, current: int, total: int):
                    progress_bar.progress(
                        current / total if total > 0 else 0, text=step
                    )

                ingestor = get_ingestor()
                stats = ingestor.ingest_pdf(
                    subject_slug=slug,
                    unit=unit_number,
                    pdf_path=tmp_path,
                    progress_callback=_progress,
                    source_name=uploaded_file.name,
                )

                # limpiar temp
                Path(tmp_path).unlink(missing_ok=True)

            st.success(
                f"PDF '{stats['source']}' vectorizado: {stats['n_chunks']} chunks creados."
            )
            st.rerun()

    # ------------------------------------------------------------------
    # Seccion: configuracion de chunking
    # ------------------------------------------------------------------
    st.markdown("---")
    with st.expander("Configuracion de chunking"):
        st.session_state["chunking_mode"] = st.selectbox(
            "Modo de chunking",
            ["paragraph", "chars", "tokens"],
            index=0,
        )
        st.session_state["max_chunk_chars"] = st.number_input(
            "Max chunk chars", value=2000, min_value=500, step=100
        )
        st.session_state["split_chunk_chars"] = st.number_input(
            "Split chunk chars", value=800, min_value=200, step=100
        )
        st.session_state["overlap_chars"] = st.number_input(
            "Overlap chars", value=150, min_value=0, step=50
        )

    # ------------------------------------------------------------------
    # Seccion: configuracion del retrieval
    # ------------------------------------------------------------------
    st.markdown("---")
    with st.expander("Configuracion del retrieval", expanded=True):
        st.caption("Modelo de embedding: **BAAI/bge-m3** (dim=1024, multilingual)")
        st.caption("Reranker: **BAAI/bge-reranker-v2-m3** (cross-encoder)")

        st.session_state["use_reranker"] = st.toggle(
            "Activar reranker (recomendado)",
            value=True,
            help="2 etapas: cosine similarity (top-20) + cross-encoder reranking. "
                 "Agrega ~1-3s de latencia pero mejora significativamente la precision.",
        )
        if st.session_state["use_reranker"]:
            st.success("Reranker activo: cosine (top-20) → cross-encoder → top-k")
        else:
            st.info("Solo cosine similarity (mas rapido, menos preciso)")

    # ------------------------------------------------------------------
    # Seccion: eliminar materia
    # ------------------------------------------------------------------
    if st.session_state.selected_subject:
        st.markdown("---")
        with st.expander("Zona peligrosa"):
            if st.button(
                f"Eliminar materia '{selected_name}'",
                use_container_width=True,
                type="secondary",
            ):
                db.delete_subject(st.session_state.selected_subject)
                st.session_state.selected_subject = None
                st.success(f"Materia '{selected_name}' eliminada.")
                st.rerun()


# ======================================================================
# Area principal: Chat
# ======================================================================

st.header("Chat - Preguntas sobre el material")

# ------------------------------------------------------------------
# Detectar modelos Ollama
# ------------------------------------------------------------------
ollama = get_ollama()
ollama_available = ollama.is_available()

if ollama_available:
    models_list = ollama.list_models()
    model_names = [m["name"] for m in models_list]
else:
    model_names = []

# controles del chat: modelo y filtro de unidad
col_model, col_unit, col_topk = st.columns([3, 2, 1])

with col_model:
    if model_names:
        selected_model = st.selectbox(
            "Modelo LLM",
            options=model_names,
            index=0,
        )
    else:
        st.warning(
            "Ollama no detectado o sin modelos. Asegurate de que Ollama este corriendo (`ollama serve`)."
        )
        selected_model = None

with col_unit:
    unit_filter = None
    if st.session_state.selected_subject:
        slug = st.session_state.selected_subject
        available_units = db.list_units(slug)
        unit_options = ["Todas las unidades"] + [
            f"Unidad {u}" for u in available_units
        ]
        unit_choice = st.selectbox("Filtrar por unidad", unit_options)
        if unit_choice != "Todas las unidades":
            unit_filter = int(unit_choice.replace("Unidad ", ""))
    else:
        st.selectbox("Filtrar por unidad", ["Selecciona una materia"], disabled=True)

with col_topk:
    top_k = st.number_input("Top K", min_value=1, max_value=20, value=5)

# ------------------------------------------------------------------
# Renderizar historial de chat
# ------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            reranked_label = " (rerankeado)" if msg.get("reranked") else ""
            with st.expander(f"Fuentes utilizadas{reranked_label}"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** — pag. {src['page']}, unidad {src['unit']} — score: `{src['score']:.3f}`"
                    )
                    st.caption(src.get("text", ""))

# ------------------------------------------------------------------
# Input del usuario
# ------------------------------------------------------------------
if prompt := st.chat_input("Hacele una pregunta al material..."):
    # validaciones
    if not st.session_state.selected_subject:
        st.error("Selecciona una materia en la barra lateral primero.")
    elif not selected_model:
        st.error(
            "No hay modelo LLM disponible. Asegurate de que Ollama este corriendo."
        )
    else:
        # agregar mensaje del usuario
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # generar respuesta
        with st.chat_message("assistant"):
            use_reranker = st.session_state.get("use_reranker", True)
            spinner_msg = (
                "Buscando en el material (cosine + reranker) y generando respuesta..."
                if use_reranker
                else "Buscando en el material y generando respuesta..."
            )
            with st.spinner(spinner_msg):
                qa = get_qa(use_reranker=use_reranker)
                result = qa.answer(
                    subject_slug=st.session_state.selected_subject,
                    question=prompt,
                    model=selected_model,
                    unit=unit_filter,
                    top_k=top_k,
                )

            st.markdown(result.answer)

            sources_data = []
            if result.chunks_used:
                sources_data = [
                    {
                        "source": c.source,
                        "page": c.page,
                        "unit": c.unit,
                        "score": c.score,
                        "text": c.text,
                    }
                    for c in result.chunks_used
                ]
                reranked_label = " (rerankeado)" if result.reranked else ""
                with st.expander(f"Fuentes utilizadas{reranked_label}"):
                    for src in sources_data:
                        st.markdown(
                            f"**{src['source']}** — pag. {src['page']}, unidad {src['unit']} — score: `{src['score']:.3f}`"
                        )
                        st.caption(src["text"])

        # guardar respuesta en historial
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": sources_data,
                "reranked": result.reranked,
            }
        )

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
if not st.session_state.selected_subject:
    st.info(
        "Para comenzar: selecciona o crea una materia en la barra lateral, "
        "subi un PDF para vectorizar, y despues hace preguntas en el chat."
    )
