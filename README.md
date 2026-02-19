# RAG System - Roman Empire Knowledge Base

Sistema de Recuperación Aumentada por Generación (RAG) para consultas sobre el Imperio Romano utilizando embeddings de Gemini y ChromaDB.

## 📋 Descripción

Este proyecto implementa un sistema RAG que:
- Indexa contenido de Wikipedia sobre el Imperio Romano
- Genera embeddings vectoriales con Gemini Embedding API
- Almacena vectores en ChromaDB para búsqueda semántica
- Responde preguntas usando contexto recuperado y Gemini LLM

## 🚀 Tecnologías

- **Python 3.13**
- **Google Gemini API** - Embeddings y generación de texto
- **ChromaDB** - Base de datos vectorial
- **LangChain** - Text splitting
- **Wikipedia API** - Fuente de datos

## 📦 Instalación

1. Clona el repositorio:
```bash
git clone <repository-url>
cd rag_ejercicio
```

2. Crea un entorno virtual:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

3. Instala dependencias:
```bash
pip install -r requirements.txt
```

4. Configura variables de entorno:
```bash
# Crea archivo .env
GEMINI_API_KEY=tu_api_key_aqui
```

## 🔑 Obtener API Key

1. Ve a [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Crea una nueva API key
3. Copia la key al archivo `.env`

## 💻 Uso

### Ejemplo básico (`main.py`):
```bash
python main.py
```

### Ejemplo avanzado con persistencia (`ragExample.py`):
```bash
python ragExample.py
```

## 📁 Estructura del Proyecto

```
rag_ejercicio/
├── main.py              # Implementación básica
├── ragExample.py        # Implementación con persistencia
├── requirements.txt     # Dependencias
├── .env                 # Variables de entorno (no incluido)
├── chroma_data/         # Base de datos ChromaDB (generado)
└── README.md
```

## ⚙️ Configuración

### Límites de API (Free Tier)
- **Embeddings**: 100 requests/minuto
- **Generación**: Consulta [documentación oficial](https://ai.google.dev/gemini-api/docs/rate-limits)

### Parámetros ajustables:
- `chunk_size`: Tamaño de fragmentos de texto (default: 500)
- `chunk_overlap`: Solapamiento entre chunks (default: 100)
- `k`: Número de documentos recuperados (default: 4)

## 🔍 Funcionalidades

### `main.py`
- Indexación básica (20 chunks)
- Búsqueda semántica
- Generación de respuestas

### `ragExample.py`
- Persistencia de datos en disco
- Procesamiento por lotes
- Manejo de errores robusto
- Metadata enriquecida
- Sistema de fuentes con distancias

## 📝 Ejemplo de Consulta

```python
question = "How did the Roman Empire transition from the Roman Republic?"
answer, sources = rag_answer(question, k=4)
print(answer)
```

## ⚠️ Troubleshooting

### Error 429 (Quota Exceeded)
- Reduce el número de chunks procesados
- Implementa delays entre requests
- Espera el tiempo indicado en el error

### ModuleNotFoundError
```bash
pip install google-genai google-generativeai
```

## 📚 Recursos

- [Gemini API Docs](https://ai.google.dev/gemini-api/docs)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)

## 📄 Licencia

MIT License

## 👤 Autor

Supernova Dev

---

**Nota**: Este es un proyecto educativo para aprender RAG systems con Gemini API.

