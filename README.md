# RAG Facultad

> Estudiá mejor: subí tus PDFs de la facultad y hacele preguntas como si fuera un tutor que leyó todo el material.

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.37+-red) ![Ollama](https://img.shields.io/badge/Ollama-local-green) ![100% Local](https://img.shields.io/badge/100%25-local-brightgreen)

---

## ¿Qué es y para qué sirve?

RAG Facultad es una herramienta de estudio que te permite cargar tus apuntes y libros en PDF y después hacerles preguntas en lenguaje natural, como si le hablaras a un tutor que ya leyó todo el material.

**¿Cómo funciona en simple?**

1. Subís un PDF de la facultad (apunte, libro, presentación)
2. La herramienta lo procesa y "aprende" lo que dice
3. Le hacés preguntas en el chat
4. Te responde basándose únicamente en lo que dice el material, citando exactamente de qué página sacó la información

**Todo corre en tu computadora.** No se sube nada a internet, no hace falta pagar ningún servicio, y tus apuntes quedan privados.

---

## ¿Qué necesita tu computadora?

Antes de empezar, revisá que tu PC cumpla con estos requisitos:

| | Requisito | Por qué hace falta |
|---|---|---|
| ✅ | **Windows 10 u 11** (64 bits) | El sistema operativo soportado |
| ✅ | **16 GB de RAM** como mínimo | Los modelos de IA consumen bastante memoria |
| ✅ | **5 GB de espacio libre en disco** | Para los modelos que se descargan la primera vez |
| ✅ | **Conexión a internet** (solo para instalar) | Para descargar los programas y modelos. Después todo es local |
| ⭐ | **Placa de video NVIDIA** (recomendado) | Si tenés GPU, todo va mucho más rápido. Sin GPU funciona igual pero más lento |

> **Si no tenés GPU NVIDIA:** la herramienta funciona igual usando el procesador (CPU). Solo va a tardar un poco más al procesar PDFs y al responder preguntas.

---

## Instalación paso a paso

Seguí los pasos en orden. No saltes ninguno.

---

### Paso 1 — Instalá Python 3.11

**¿Qué es Python?** Es el lenguaje de programación con el que está hecha la herramienta. Sin él, nada funciona.

1. Abrí tu navegador y entrá a: **https://www.python.org/downloads/release/python-3119/**
2. Bajá hasta el final de la página y hacé click en **"Windows installer (64-bit)"**
3. Abrí el archivo descargado
4. **MUY IMPORTANTE:** Antes de hacer click en "Install Now", marcá la casilla que dice **"Add python.exe to PATH"**

   ```
   ☑ Add python.exe to PATH   <-- esta casilla, marcala antes de continuar
   ```

5. Hacé click en **"Install Now"** y esperá que termine

**¿Cómo sé que salió bien?**
Abrí PowerShell (ver Paso 3 si no sabés cómo) y escribí:
```
python --version
```
Tendrías que ver algo como: `Python 3.11.9`

⚠️ **Si ves un error:** cerrá PowerShell, volvé a abrirlo y probá de nuevo. Si sigue fallando, desinstalá Python y volvé a instalarlo asegurándote de marcar "Add to PATH".

---

### Paso 2 — Descargá el proyecto

Tenés dos opciones, elegí la que te resulte más fácil:

**Opción A — Descargar como ZIP (más fácil)**

1. Andá a la página del proyecto en GitHub
2. Hacé click en el botón verde que dice **"Code"**
3. Elegí **"Download ZIP"**
4. Descomprimí el ZIP en una carpeta que recuerdes fácil, por ejemplo: `C:\Users\TuNombre\Desktop\RAG-Facultad`

**Opción B — Con Git**

Si ya tenés Git instalado, abrí PowerShell y ejecutá:
```
git clone https://github.com/tu-usuario/rag-facultad.git
cd rag-facultad
```

---

### Paso 3 — Abrí PowerShell en la carpeta del proyecto

PowerShell es la consola de comandos de Windows. La vamos a usar para instalar todo.

1. Abrí la carpeta del proyecto en el Explorador de archivos
2. Hacé click en la barra de dirección (donde dice el path de la carpeta), escribí `powershell` y presioná Enter

   ```
   [ C:\Users\TuNombre\Desktop\RAG-Facultad ]  <-- hacé click acá, borrá el texto, escribí "powershell" y Enter
   ```

3. Se va a abrir una ventana de PowerShell **ya parada dentro de la carpeta del proyecto**

> Alternativamente: buscá "PowerShell" en el menú inicio, abrilo, y luego escribí `cd "C:\Users\TuNombre\Desktop\RAG-Facultad"` para moverte a la carpeta.

---

### Paso 4 — Instalá CUDA Toolkit (solo si tenés GPU NVIDIA)

**¿Qué es CUDA?** Es un software de NVIDIA que le permite a Python hablar con tu placa de video. Sin esto, la herramienta va a funcionar pero sin aprovechar la GPU.

**¿Cómo sé si tengo GPU NVIDIA?**
Abrí el Administrador de tareas (Ctrl + Shift + Esc), andá a la pestaña "Rendimiento" y fijate si aparece una GPU con nombre de NVIDIA (GeForce, RTX, GTX, etc.).

**Si tenés GPU NVIDIA:**

1. Abrí: **https://developer.nvidia.com/cuda-12-1-0-download-archive**
2. Seleccioná:
   - Operating System: **Windows**
   - Architecture: **x86_64**
   - Version: **11** (o la versión de tu Windows)
   - Installer Type: **exe (local)**
3. Descargá e instalá con todas las opciones por defecto
4. **Reiniciá la computadora** cuando te lo pida

**Si NO tenés GPU NVIDIA:** saltá este paso, la instalación del Paso 6 va a detectar automáticamente que tiene que usar el procesador.

---

### Paso 5 — Creá el entorno virtual

**¿Qué es un entorno virtual?** Es una "cajita" aislada donde viven todas las librerías de este proyecto. Así no interfiere con otros programas de Python que puedas tener instalados.

En PowerShell (dentro de la carpeta del proyecto), ejecutá:

```powershell
python -m venv .venv
```

**¿Cómo sé que salió bien?**
Tendrías que ver una nueva carpeta llamada `.venv` dentro de la carpeta del proyecto. No pasa nada más visible en la consola, eso es normal.

---

### Paso 6 — Activá el entorno virtual

Cada vez que quieras usar la herramienta, primero tenés que activar el entorno virtual. Ejecutá:

```powershell
.venv\Scripts\activate
```

**¿Cómo sé que se activó?**
El comienzo de la línea en PowerShell va a cambiar y va a aparecer `(.venv)`:

```
(.venv) PS C:\Users\TuNombre\Desktop\RAG-Facultad>
```

Ese `(.venv)` al principio es la señal de que está activo. Si no aparece, el entorno no está activado.

⚠️ **Si ves un error de "ejecución de scripts deshabilitada":** ejecutá este comando primero y después intentá activar de nuevo:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

### Paso 7 — Instalá PyTorch (el motor de inteligencia artificial)

Este es el paso más importante. Primero instalamos PyTorch porque necesita un comando especial dependiendo de si usás GPU o CPU.

**Con GPU NVIDIA (recomendado):**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Sin GPU (solo procesador):**
```powershell
pip install torch torchvision torchaudio
```

⚠️ **Este paso puede demorar varios minutos** dependiendo de tu conexión a internet. PyTorch pesa alrededor de 2 GB. Es normal que tarde.

**¿Cómo sé que salió bien?**
Al terminar tendrías que ver algo como:
```
Successfully installed torch-2.x.x ...
```

---

### Paso 8 — Instalá el resto de las librerías

Con PyTorch ya instalado, ahora instalamos todo lo demás:

```powershell
pip install -r requirements.txt
```

Este proceso también puede tardar unos minutos. Cuando termine, tendrías que ver:
```
Successfully installed ...
```

---

### Paso 9 — Verificá que la GPU fue detectada (opcional pero recomendado)

Para confirmar que Python puede usar tu placa de video, ejecutá:

```powershell
python -c "import torch; print('GPU disponible:', torch.cuda.is_available()); print('Nombre GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No aplica')"
```

**Si la GPU está detectada verás algo así:**
```
GPU disponible: True
Nombre GPU: NVIDIA GeForce RTX 3090
```

**Si no tenés GPU o no fue detectada:**
```
GPU disponible: False
Nombre GPU: No aplica
```

Ambos resultados son válidos. Con GPU va más rápido, sin GPU funciona igual.

---

### Paso 10 — Instalá Ollama

**¿Qué es Ollama?** Es el programa que corre el modelo de inteligencia artificial que responde tus preguntas. Es completamente local, no manda nada a internet.

1. Abrí: **https://ollama.com/download**
2. Hacé click en **"Download for Windows"**
3. Instalá con todas las opciones por defecto
4. Una vez instalado, **Ollama queda corriendo en segundo plano** como un ícono en la barra de tareas

---

### Paso 11 — Descargá el modelo de lenguaje

Ahora descargamos el modelo de IA que va a responder las preguntas. En PowerShell ejecutá:

```powershell
ollama pull llama3.2
```

**Este paso descarga aproximadamente 2 GB.** Puede tardar varios minutos dependiendo de tu conexión. Vas a ver una barra de progreso:

```
pulling manifest
pulling xxxxxxxx... 100% ████████████████ 2.0 GB
verifying sha256 digest
writing manifest
success
```

Cuando aparezca `success`, el modelo está listo.

**¿Cómo verifico que Ollama tiene el modelo?**
```powershell
ollama list
```
Tendrías que ver `llama3.2` en la lista.

---

## ¡Listo! Cómo correr la herramienta

### Cada vez que quieras usarla:

**1.** Abrí PowerShell en la carpeta del proyecto

**2.** Activá el entorno virtual:
```powershell
.venv\Scripts\activate
```

**3.** Arrancá la herramienta:
```powershell
streamlit run app.py
```

**4.** Automáticamente se va a abrir tu navegador con la herramienta en:
```
http://localhost:8501
```

> Si el navegador no se abre solo, copiá esa dirección y pegala en tu navegador manualmente.

---

### ⏳ La primera vez que arranca va a tardar más de lo normal

La primera vez que ejecutás `streamlit run app.py`, la herramienta descarga dos modelos de inteligencia artificial para procesar los PDFs:

- **Modelo de embeddings** `BAAI/bge-m3` — aproximadamente 570 MB
- **Modelo de reranking** `BAAI/bge-reranker-v2-m3` — aproximadamente 570 MB

Esto puede demorar **entre 5 y 20 minutos** dependiendo de tu conexión a internet.

Vas a ver en la consola mensajes como:
```
Downloading bge-m3: 100%|████████████| 570M/570M
```

**Esto solo pasa la primera vez.** Las veces siguientes arranca en segundos.

---

## Primer uso — cómo empezar

Una vez que la herramienta está abierta en el navegador, seguí estos pasos:

### 1. Crear una materia

En la barra lateral izquierda, buscá la sección **"Crear nueva materia"**, hacé click para expandirla y:

- Escribí el nombre de la materia (ej: `Diseño de Videojuegos`)
- Opcionalmente agregá una descripción
- Hacé click en **"Crear materia"**

La materia va a aparecer en el desplegable de arriba. Seleccionala.

---

### 2. Subir y vectorizar un PDF

Con la materia seleccionada, en la sección **"Vectorizar contenido"**:

1. Elegí el número de unidad del apunte
2. Hacé click en **"Browse files"** y seleccioná el PDF desde tu computadora
3. Hacé click en **"Vectorizar PDF"**

Vas a ver una barra de progreso con tres etapas:
```
Extrayendo texto...   ████░░░░
Chunkeando texto...   ████████░░
Generando embeddings... ████████████
```

Cuando termine, aparece un mensaje de éxito con la cantidad de fragmentos procesados.

> **¿Por qué tarda?** La herramienta está leyendo el PDF, dividiéndolo en fragmentos y calculando representaciones matemáticas de cada fragmento usando la GPU. Un PDF de 80 páginas puede tardar entre 10 y 60 segundos.

---

### 3. Hacer preguntas

Una vez vectorizado el PDF, usá el chat en la parte principal de la pantalla:

- **Modelo LLM:** seleccioná `llama3.2` (o el modelo que hayas descargado en Ollama)
- **Filtrar por unidad:** podés hacer preguntas sobre todas las unidades o solo una
- **Top K:** cuántos fragmentos del material usa para responder (5 es un buen valor por defecto)

Escribí tu pregunta en el campo de texto y presioná Enter.

---

### 4. Interpretar la respuesta

Debajo de cada respuesta aparece el botón **"Fuentes utilizadas (rerankeado)"**. Al expandirlo ves exactamente qué fragmentos del PDF usó el modelo para responder, incluyendo:

- El nombre del archivo PDF
- El número de página
- La unidad
- Un **score** (número entre 0 y 1 — cuanto más cercano a 1, más relevante es ese fragmento)
- El **texto exacto** del fragmento que usó

Esto te permite verificar que la respuesta está basada en tu material y encontrar la fuente original rápidamente.

---

## Descripción de la interfaz

### Barra lateral (izquierda)

| Sección | Para qué sirve |
|---|---|
| **Materia** | Crear, seleccionar y ver info de cada materia |
| **Vectorizar contenido** | Subir nuevos PDFs para que la herramienta los aprenda |
| **Configuración de chunking** | Ajustar cómo se dividen los textos (usuarios avanzados) |
| **Configuración del retrieval** | Activar/desactivar el reranker y ver los modelos usados |
| **Zona peligrosa** | Eliminar una materia y todos sus datos |

### Chat (área principal)

| Control | Para qué sirve |
|---|---|
| **Modelo LLM** | El modelo de IA que responde (debe estar descargado en Ollama) |
| **Filtrar por unidad** | Limitar las respuestas a una unidad específica |
| **Top K** | Cuántos fragmentos del material se le dan al modelo para responder |

---

## Problemas frecuentes

### "Ollama no detectado o sin modelos"

**Causa:** Ollama no está corriendo o no descargaste ningún modelo.

**Solución:**
1. Buscá el ícono de Ollama en la barra de tareas (abajo a la derecha del escritorio)
2. Si no está, abrí Ollama desde el menú inicio
3. Si ya está abierto pero no aparecen modelos, abrí PowerShell y ejecutá: `ollama list`
4. Si la lista está vacía: `ollama pull llama3.2`

---

### "La GPU no aparece detectada"

**Causa:** CUDA no está instalado correctamente o la versión no es compatible.

**Solución:**
1. Verificá que tenés CUDA 12.1 instalado (Paso 4 de la instalación)
2. Reiniciá la computadora
3. Volvé a activar el entorno virtual y probá el comando de verificación del Paso 9
4. Si sigue sin detectarse, reinstalá PyTorch con el comando del Paso 7

---

### "Subí el mismo PDF dos veces"

**Causa:** El mismo archivo fue vectorizado más de una vez (queda duplicado en la base de datos).

**Cómo detectarlo:** En la barra lateral, en la sección de info de la materia, expandí "PDFs indexados" y fijate si aparece el mismo nombre de archivo repetido.

**Solución:** La forma más limpia es eliminar la materia desde "Zona peligrosa" y volver a crearla subiendo cada PDF una sola vez.

---

### "El modelo no responde o la respuesta es muy lenta"

**Causa:** El modelo de Ollama es muy grande para tu computadora.

**Solución:** Probá un modelo más liviano. En PowerShell:
```powershell
ollama pull qwen2.5:3b
```
Después seleccioná `qwen2.5:3b` en el selector de modelo del chat.

---

### "El PDF fue procesado pero el modelo dice que no encontró información"

**Posibles causas y soluciones:**

1. **El PDF está escaneado (es una imagen, no texto):** Abrí el PDF y tratá de seleccionar texto con el mouse. Si no podés seleccionar nada, el PDF es una imagen y la herramienta no puede leerlo. Necesitás un PDF con texto seleccionable.

2. **El Top K es muy bajo:** Probá aumentar el valor de Top K a 8 o 10 en el chat.

3. **La pregunta no coincide con cómo está redactado el material:** Intentá reformular la pregunta usando términos que probablemente estén en el apunte.

---

### "La herramienta tardó mucho en iniciar la primera vez"

Esto es completamente normal. La primera vez que ejecutás `streamlit run app.py`, se descargan los modelos de procesamiento de texto (~1.1 GB en total). Las siguientes veces arranca en menos de 30 segundos.

---

## Arquitectura técnica (para los curiosos)

Esta sección explica cómo funciona la herramienta por dentro. No hace falta leerla para usarla.

### Pipeline completo

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTIÓN DE PDF                             │
│                                                                     │
│  PDF  →  PyMuPDF  →  Limpieza de texto  →  Chunking  →  bge-m3    │
│          (extrae       (elimina               (divide       (genera  │
│           texto)        artefactos)            en partes)   vectores)│
│                                                     │               │
│                                               SQLite (guarda)       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        RESPUESTA A PREGUNTA                         │
│                                                                     │
│  Pregunta  →  bge-m3  →  SQLite cosine  →  bge-reranker  →  Ollama │
│              (vectoriza   (top-20          (reordena por    (genera  │
│               la query)    candidatos)      relevancia)     respuesta│
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Componentes

| Componente | Tecnología | Descripción |
|---|---|---|
| Extracción de texto | PyMuPDF | Lee el PDF y extrae el texto por página |
| Chunking | Custom Python | Divide el texto en fragmentos con superposición para no perder contexto entre partes |
| Modelo de embeddings | `BAAI/bge-m3` | Convierte texto en vectores numéricos. Dimension 1024, multilingual, corre en GPU con fp16 |
| Base de datos vectorial | SQLite + NumPy | Guarda los fragmentos y sus vectores, calcula similitud coseno para buscar |
| Reranker | `BAAI/bge-reranker-v2-m3` | Cross-encoder que reordena los candidatos por relevancia real a la pregunta |
| Modelo de lenguaje | Ollama (local) | Genera la respuesta en lenguaje natural a partir del contexto recuperado |
| Interfaz | Streamlit | UI web que corre localmente en el navegador |

### Estructura de archivos

```
RAG-Facultad/
│
├── app.py                  # Interfaz web (Streamlit) — punto de entrada
│
├── src/
│   ├── embedder.py         # Modelo de embeddings (bge-m3)
│   ├── reranker.py         # Reranker de 2da etapa (bge-reranker-v2-m3)
│   ├── ingest.py           # Extracción de PDF, chunking y vectorización
│   ├── query.py            # Pipeline de pregunta → recuperación → respuesta
│   ├── db.py               # Base de datos SQLite con búsqueda vectorial
│   └── ollama_provider.py  # Comunicación con Ollama
│
├── study_vectors.db        # Base de datos local (se crea automáticamente)
├── requirements.txt        # Librerías necesarias
└── README.md               # Esta documentación
```

### ¿Por qué estos modelos?

- **`BAAI/bge-m3`** para embeddings: es el modelo de embeddings multilingüe con mejor rendimiento en benchmarks públicos. Entiende español nativo, tiene dimensión 1024 (mucho más rico que modelos más chicos) y con fp16 ocupa ~1 GB de VRAM.

- **`BAAI/bge-reranker-v2-m3`** para reranking: el retrieval por similitud coseno es rápido pero no entiende el contexto completo de la pregunta. El reranker lee cada par (pregunta, fragmento) juntos y evalúa la relevancia real, mejorando significativamente la precisión de los resultados.

- **`llama3.2`** como LLM por defecto: buen equilibrio entre calidad de respuesta y velocidad en hardware de consumo.

---

## Configuración avanzada del chunking

Los valores por defecto funcionan bien para la mayoría de los casos. Si querés ajustar:

| Parámetro | Default | Cuándo cambiarlo |
|---|---|---|
| **Max chunk chars** | 2000 | Bajarlo (ej. 1000) si las respuestas son demasiado genéricas |
| **Split chunk chars** | 800 | Subirlo (ej. 1200) si el modelo siempre dice que le falta contexto |
| **Overlap chars** | 150 | Subirlo si hay preguntas sobre temas que cruzan párrafos |
| **Top K** | 5 | Subirlo a 8-10 para preguntas que requieren más contexto |

---

*RAG Facultad — 100% local, 100% privado.*
