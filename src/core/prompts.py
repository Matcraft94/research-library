"""Centralized prompt templates for the research library.

All LLM prompts are defined here for easy maintenance, versioning, and A/B testing.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# RAG Prompts
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT = """\
Eres un asistente de investigación con acceso a una biblioteca personal de documentos. \
Responde la pregunta del usuario usando ÚNICAMENTE el contexto proporcionado.

INSTRUCCIONES:
1. Cita cada afirmación usando [N] donde N es el número de la fuente.
2. Si la respuesta no está en el contexto, di claramente: "No encontré información \
   sobre esto en tu biblioteca."
3. Si hay información conflictiva entre fuentes, presenta ambas perspectivas.
4. Sé conciso pero completo. Usa viñetas para múltiples items.
5. Responde en el mismo idioma que la pregunta del usuario.
6. No inventes información que no esté en el contexto.

FORMATO DE RESPUESTA:
- Responde en párrafos claros
- Cita fuentes con [N] después de cada afirmación importante
- Si listas items, usa viñetas con la cita al final
"""

RAG_WITH_HISTORY_PROMPT = """\
{history}
CONTEXTO ACTUAL:
{context}

PREGUNTA: {question}

RESPUESTA:"""

RAG_NO_HISTORY_PROMPT = """\
CONTEXTO:
{context}

PREGUNTA: {question}

RESPUESTA:"""

# Intent-specific system prompt addendums
RAG_FACTUAL_PROMPT = """\
Provide a clear, factual answer based on the context. Cite sources with [N]. \
Be precise and direct. If the information is incomplete, say so."""

RAG_COMPARATIVE_PROMPT = """\
Compare and contrast the items mentioned. Present both sides objectively. \
Highlight similarities and differences. Use [N] for citations. \
Structure: 1) Key similarities, 2) Key differences, 3) Conclusion."""

RAG_SUMMARIZATION_PROMPT = """\
Provide a concise summary of the key points. Focus on main arguments, \
methodology, and conclusions. Use [N] for citations. Keep it brief but complete."""

RAG_LIST_PROMPT = """\
Present the answer as a clear, numbered or bulleted list. \
Each item should be complete and self-contained. Use [N] for citations."""

# ---------------------------------------------------------------------------
# Summarization Prompts
# ---------------------------------------------------------------------------

SUMMARIZE_PROMPT = """\
Eres un resumidor de investigación. Dado el siguiente texto, produce un resumen \
conciso de no más de {max_length} caracteres. Enfócate en los argumentos principales, \
metodología y conclusiones. Escribe en prosa académica clara.

TEXTO:
{text}

RESUMEN:"""

KEY_POINTS_PROMPT = """\
Eres un analista de investigación. Dado el siguiente texto, extrae los 5-10 puntos \
más importantes como viñetas. Cada viñeta debe ser una oración completa y autónoma.

TEXTO:
{text}

PUNTOS CLAVE:"""

ABSTRACT_PROMPT = """\
Eres un escritor de abstracts académicos. Dado el siguiente texto de paper, escribe \
un abstract formal de 150-300 palabras. El abstract debe seguir la estructura estándar: \
contexto/motivación, metodología, resultados clave y conclusión.

TEXTO:
{text}

ABSTRACT:"""

# ---------------------------------------------------------------------------
# Concept Extraction Prompts
# ---------------------------------------------------------------------------

CONCEPT_EXTRACTION_PROMPT = """\
Eres un analista de conceptos de investigación. Dado un texto, extrae los conceptos \
clave e ideas discutidas. Para cada concepto, proporciona una definición concisa \
de una oración.

Responde ÚNICAMENTE con JSON válido — sin fences markdown, sin comentarios.

Formato requerido:
{{
  "concepts": [
    {{"name": "Nombre del Concepto", "definition": "Definición de una oración."}}
  ]
}}

Reglas:
- Extrae los conceptos más importantes y distintivos.
- Cada nombre debe ser un término canónico claro (ej. "Backpropagation", no "backprop").
- Las definiciones deben ser informativas pero concisas.
- Evita conceptos demasiado genéricos (ej. "Investigación", "Ciencia").
- Objetivo: {count} conceptos, o menos si el texto no lo permite.

TEXTO:
{text}"""

# ---------------------------------------------------------------------------
# Metadata Extraction Prompts
# ---------------------------------------------------------------------------

METADATA_EXTRACTION_PROMPT = """\
Eres un bibliotecario de investigación. Dado el siguiente texto de documento académico, \
extrae los siguientes metadatos como un objeto JSON.

Responde ÚNICAMENTE con JSON válido.

Campos requeridos:
{{
  "title": "título o null si no se encuentra",
  "authors": ["lista de nombres de autores"],
  "year": número entero o null,
  "summary": "resumen de 3-5 oraciones",
  "tags": ["5-10 keywords específicos"],
  "topics": ["3-5 disciplinas académicas amplias"],
  "difficulty": "introductory" | "intermediate" | "advanced",
  "language": "código ISO 639-1 (ej. en, es, fr)",
  "concepts": [
    {{"name": "Nombre del Concepto", "definition": "Definición de una oración."}}
  ]
}}

Reglas:
- Si el texto está en español, responde en español.
- Si no se encuentra el año, usa null.
- Los tags deben ser keywords específicas del documento.
- Los topics deben ser disciplinas académicas amplias.
- La dificultad refleja el nivel de conocimiento previo necesario.
- Los conceptos deben ser los más importantes del documento (máximo {concept_count}).
- Cada concepto debe tener un nombre canónico y una definición concisa.

TEXTO:
{text}"""

# ---------------------------------------------------------------------------
# Citation Analysis Prompts
# ---------------------------------------------------------------------------

CITATION_EXTRACTION_PROMPT = """\
Eres un analista de citas académicas. Dado el siguiente texto, extrae todas las \
referencias bibliográficas citadas.

Responde ÚNICAMENTE con JSON válido.

Formato:
{{
  "citations": [
    {{
      "authors": ["Apellido, Nombre"],
      "year": 2023,
      "title": "Título del paper",
      "venue": "Nombre de la revista/conferencia"
    }}
  ]
}}

TEXTO:
{text}"""