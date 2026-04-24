# Estrategia de Chunking - RAG Facultad

## Modos de chunking soportados

### `paragraph` (por defecto - recomendado)
- Cada parrafo se trata como un chunk independiente.
- Si un parrafo excede `max_chunk_chars`, se subdivide en sub-chunks de
  `split_chunk_chars` con `overlap_chars` de solapamiento.
- **Recomendado para PDFs con definiciones por parrafo** (mantiene la unidad semantica).
- Limpieza automatica de artefactos de PDF: numeros de pagina sueltos (ej. `7/82`),
  URLs repetidas, timestamps y headers repetidos del exportador.

### `chars`
- Acumula texto hasta `split_chunk_chars` caracteres; aplica `overlap_chars` entre chunks.
- Util cuando los documentos no tienen saltos de parrafo confiables.

### `tokens`
- Basado en tokens calculados por un tokenizer (ej. tiktoken o HF tokenizer).
- Usa `max_chunk_tokens` y `overlap_tokens`.
- Recomendado si necesitas garantizar limites estrictos de tokens para un LLM destino.

## Parametros configurables (valores por defecto)

| Parametro              | Default      | Descripcion                                      |
|------------------------|-------------|--------------------------------------------------|
| `chunking_mode`        | `paragraph` | Modo de chunking                                 |
| `max_chunk_chars`      | `3500`      | Si un parrafo excede esto, se subdivide          |
| `split_chunk_chars`    | `1200`      | Tamano objetivo para sub-chunks                  |
| `overlap_chars`        | `200`       | Solapamiento entre sub-chunks                    |
| `max_chunk_tokens`     | `800`       | Solo en mode="tokens"                            |
| `overlap_tokens`       | `150`       | Solo en mode="tokens"                            |
| `batch_size_embeddings`| `128`       | Recomendado para GPU 3090                        |
| `embedding_dtype`      | `float32`   | Tipo de dato de los embeddings                   |

## Algoritmo de chunking (paragraph-mode)

1. Extraer texto por pagina con PyMuPDF.
2. Limpiar artefactos del PDF:
   - Remover lineas que solo contengan numeros de pagina (ej. `7/82`).
   - Remover URLs repetidas del exportador.
   - Remover timestamps y headers repetidos.
   - Normalizar espacios multiples y saltos de linea excesivos.
3. Separar por saltos de linea dobles (`\n\n`) como delimitador de parrafo.
4. Filtrar parrafos vacios o con menos de 20 caracteres.
5. Para cada parrafo:
   - Si `len(parrafo) <= max_chunk_chars` -> emitir como chunk.
   - Si `len(parrafo) > max_chunk_chars` -> dividir en ventanas de `split_chunk_chars`
     con `overlap_chars`. Intentar cortar en fronteras de oracion (`.`, `?`, `!`).
6. Guardar metadata: subject, unit, source (nombre PDF), page, chunk_index.

## Recomendaciones para este caso (20 PDFs, definiciones cortas)

- **Modo**: `paragraph` (cada definicion/seccion queda como chunk independiente).
- **Valores iniciales**: los defaults de la tabla de arriba.
- Si las respuestas son muy genericas: reducir `split_chunk_chars` a 800.
- Si faltan contexto: aumentar `split_chunk_chars` a 2000.
- **GPU**: `device='cuda'` y `batch_size=128` (3090, 24GB VRAM).

## Almacenamiento

- Embeddings guardados como JSON (lista de floats, float32) en SQLite.
- Cada chunk almacena: `subject`, `unit`, `source`, `page`, `chunk_index`.
- Para ~20 PDFs, SQLite + busqueda numpy (cosine similarity) es suficiente.
- Si escala: migrar a Faiss o extension vectorial de SQLite.
