# Multiverse Debate Arena

Aplicación en **Streamlit + LangGraph** que monta un debate entre dos contendientes (reales o ficticios) usando un flujo multiagente:

1. Investiga datos reales en web.
2. Extrae perfiles de personalidad a partir de esa investigación.
3. Genera un debate narrativo en 3 rondas.
4. Un juez puntúa y dicta el ganador.

---

## Qué hace la app

- Toma un prompt tipo: `Personaje A vs Personaje B sobre X`.
- Busca información de ambos con Tavily.
- Construye perfiles de personalidad útiles para debatir.
- Simula un enfrentamiento en 3 rondas con estilos coherentes.
- Cierra con veredicto final (carisma, argumentos y lore/personaje).

---

## Stack

- **Frontend:** Streamlit
- **Orquestación:** LangGraph
- **LLM:** Gemini (`langchain-google-genai`)
- **Búsqueda web:** Tavily (`langchain-community` + `tavily-python`)

---

## Arquitectura del flujo (LangGraph)

La app ejecuta este pipeline:

`researcher -> (call_tools) -> researcher -> persona_builder -> debater -> jury`

- `researcher`: investiga hechos relevantes de ambos contendientes.
- `call_tools`: ejecuta búsquedas web con Tavily cuando el agente las solicita.
- `persona_builder`: deriva rasgos, fortalezas y debilidades argumentativas.
- `debater`: crea debate de 3 rondas usando datos + personalidad.
- `jury`: evalúa y entrega ganador con puntuaciones y razones.

---

## Requisitos

- Python 3.10+
- API Key de **Google Gemini**
- API Key de **Tavily**

Instala dependencias:

```bash
pip install -r requirements.txt
```

---

## Ejecución local

```bash
streamlit run app.py
```

Luego en la sidebar:

- Pega tu `Gemini API Key`
- Pega tu `Tavily API Key`
- Elige modelo Gemini
- Escribe el enfrentamiento y pulsa `¡EMPEZAR DEBATE!`

---

## Ejemplos de prompts

- `Max Verstappen vs Batman sobre quién conduce mejor bajo lluvia`
- `Messi vs Luffy sobre liderazgo en momentos críticos`
- `Fernando Alonso vs Goku sobre mentalidad competitiva`

---

## Estructura del proyecto

```text
.
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Notas

- La calidad del resultado depende de la disponibilidad de datos en web y de la claridad del prompt.
- Si falta contexto para un contendiente, el sistema puede producir una comparación menos equilibrada.
