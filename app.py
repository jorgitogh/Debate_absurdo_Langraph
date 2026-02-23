import functools
import os
import time
from typing import Annotated, TypedDict
import streamlit as st
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

PHASE_META = {
    "researcher": ("Escaneo de Lore", "Stats, hazañas y datos canon en tiempo real.", "🛰️"),
    "persona_builder": ("Perfil Psicológico", "Personalidades y estilo de combate verbal.", "🧠"),
    "debater": ("Combate PvP", "Round a round: argumentos, pique y épica.", "⚡"),
    "jury": ("Final Boss Judge", "Cierra la partida con un veredicto definitivo.", "👑"),
}

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context_data: str

SEARCH_PROMPT = """Eres un analista experto en cultura pop, deportes y anime. 
Tu misión es investigar hechos reales de DOS contendientes para alimentar un debate.
Usa herramientas para obtener datos verificables, pero evita bucles: máximo 2 búsquedas.

Devuelve SIEMPRE en este formato:
1) Contendiente A
2) Contendiente B
3) Tema del debate
4) Evidencia de A (2-4 bullets concretos)
5) Evidencia de B (2-4 bullets concretos)
6) Comparativa breve (2-3 líneas)

Si faltan datos de uno de los dos, dilo explícitamente."""

PERSONA_PROMPT = """Eres un psicólogo narrativo para debates.
Con la investigación previa, construye perfiles de personalidad útiles para debatir.
No inventes hechos nuevos fuera de lo investigado; solo infiere tono y estilo.

Formato obligatorio:
## Perfil A
- Rasgos dominantes (3)
- Fortalezas argumentativas (2)
- Debilidades argumentativas (2)
- Estilo de debate (1 línea)

## Perfil B
- Rasgos dominantes (3)
- Fortalezas argumentativas (2)
- Debilidades argumentativas (2)
- Estilo de debate (1 línea)

## Reglas de la Arena
- 3 reglas breves que ambos deben seguir en el debate."""

DEBATER_PROMPT = """Eres el moderador de la 'Arena del Multiverso'. 
Tu trabajo es generar un debate de 3 rondas usando:
1) Datos investigados.
2) Personalidad de cada contendiente.

Formato obligatorio:
## Ronda 1 - Apertura
- A argumenta
- B responde

## Ronda 2 - Choque
- A contraataca
- B contraataca

## Ronda 3 - Cierre
- Alegato final de A
- Alegato final de B

## Resumen para el Juez
- 3 bullets con momentos clave del debate.

No respondas corto: mínimo 180 palabras."""

JURY_PROMPT = """Eres el Juez Supremo. Analiza el debate anterior. 
Dictamina un ganador basándote en:
1) Carisma
2) Solidez de argumentos
3) Coherencia con personalidad/lore

Formato obligatorio:
1) Ganador: **NOMBRE**
2) Puntuación (0-10):
- Carisma: A vs B
- Argumentos: A vs B
- Lore/personaje: A vs B
3) 3 razones del resultado (bullets)
4) Veredicto final (2-4 líneas)

No respondas solo con el nombre; mínimo 120 palabras."""

# --- Funciones de Nodo ---
def create_agent(llm, tools, system_message: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message),
        MessagesPlaceholder(variable_name="messages"),
    ])
    if tools:
        return prompt | llm.bind_tools(tools)
    return prompt | llm

def agent_node(state, agent, name):
    last_error = None
    for attempt in range(2):
        try:
            result = agent.invoke(state)
            return {"messages": [result]}
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1)

    raise RuntimeError(f"Fallo en fase {name}: {last_error}") from last_error


def persona_node(state, agent, name):
    last_error = None
    for attempt in range(2):
        try:
            result = agent.invoke(state)
            context = message_to_display_text(result)
            return {"messages": [result], "context_data": context}
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1)

    raise RuntimeError(f"Fallo en fase {name}: {last_error}") from last_error


def debate_node(state, agent, name):
    context = state.get("context_data", "").strip()
    enriched_messages = list(state["messages"])
    if context:
        enriched_messages.append(
            HumanMessage(
                content=(
                    "Usa estos perfiles para mantener personalidad y estilo durante las 3 rondas:\n"
                    f"{context}"
                )
            )
        )

    last_error = None
    for attempt in range(2):
        try:
            result = agent.invoke({"messages": enriched_messages})
            return {"messages": [result]}
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1)

    raise RuntimeError(f"Fallo en fase {name}: {last_error}") from last_error


def message_to_display_text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        stripped = content.strip()
        if stripped:
            return stripped

    if isinstance(content, list):
        fragments = []
        for block in content:
            if isinstance(block, str):
                text = block.strip()
                if text:
                    fragments.append(text)
                continue
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    fragments.append(text.strip())
        if fragments:
            return "\n".join(fragments)

    if getattr(message, "tool_calls", None):
        return "_Consultando fuentes externas..._"
    return "_Sin contenido textual._"

def inject_custom_css():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Oxanium:wght@500;700;800&family=Rajdhani:wght@400;500;600;700&display=swap');

            :root {
                --bg-0: #070b1d;
                --bg-1: #101737;
                --text: #e9f1ff;
                --text-soft: #a9b7da;
                --panel-bg: rgba(12, 19, 49, 0.78);
                --panel-border: rgba(98, 255, 247, 0.34);
                --neon-cyan: #62fff7;
                --neon-pink: #ff5fd2;
                --shadow: 0 18px 42px rgba(2, 8, 28, 0.52);
            }

            html, body, [class*="css"]  {
                font-family: "Rajdhani", sans-serif;
            }

            [data-testid="stAppViewContainer"] {
                position: relative;
                background:
                    radial-gradient(circle at 10% -5%, rgba(98, 255, 247, 0.18) 0%, rgba(98, 255, 247, 0) 34%),
                    radial-gradient(circle at 98% 0%, rgba(255, 95, 210, 0.16) 0%, rgba(255, 95, 210, 0) 38%),
                    linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 100%);
            }

            [data-testid="stAppViewContainer"]::before {
                content: "";
                position: fixed;
                inset: 0;
                pointer-events: none;
                background: repeating-linear-gradient(
                    to bottom,
                    rgba(200, 225, 255, 0.045) 0px,
                    rgba(200, 225, 255, 0.045) 1px,
                    rgba(0, 0, 0, 0) 3px,
                    rgba(0, 0, 0, 0) 4px
                );
                opacity: 0.22;
                z-index: 0;
            }

            [data-testid="stHeader"] {
                background: transparent;
            }

            [data-testid="stMain"] {
                position: relative;
                z-index: 1;
            }

            [data-testid="stSidebar"] > div:first-child {
                background: linear-gradient(170deg, #090d24 0%, #121a43 58%, #1a1247 100%);
                border-right: 1px solid rgba(98, 255, 247, 0.24);
            }

            [data-testid="stSidebar"] * {
                color: #dbe6ff !important;
            }

            [data-testid="stSidebar"] .stMarkdown strong {
                color: var(--neon-cyan) !important;
            }

            [data-testid="stMain"],
            [data-testid="stMain"] p,
            [data-testid="stMain"] li,
            [data-testid="stMain"] label,
            [data-testid="stMain"] div,
            [data-testid="stMain"] span,
            [data-testid="stMain"] h1,
            [data-testid="stMain"] h2,
            [data-testid="stMain"] h3,
            [data-testid="stMain"] h4 {
                color: var(--text) !important;
            }

            .hero-box {
                position: relative;
                overflow: hidden;
                background: linear-gradient(132deg, rgba(9, 14, 36, 0.92) 0%, rgba(21, 31, 85, 0.9) 50%, rgba(56, 17, 102, 0.86) 100%);
                border: 1px solid rgba(98, 255, 247, 0.36);
                border-radius: 22px;
                box-shadow:
                    0 0 0 1px rgba(255, 95, 210, 0.18) inset,
                    var(--shadow),
                    0 0 38px rgba(98, 255, 247, 0.12);
                padding: 1.8rem 1.6rem;
                margin-bottom: 1.3rem;
                color: #f2f6ff;
                animation: panel-enter 0.45s ease-out;
            }

            .hero-box::after {
                content: "";
                position: absolute;
                width: 420px;
                height: 420px;
                right: -180px;
                bottom: -250px;
                background: radial-gradient(circle, rgba(255, 95, 210, 0.34) 0%, rgba(255, 95, 210, 0) 68%);
                pointer-events: none;
            }

            .hero-box,
            .hero-box * {
                color: #f2f5ff !important;
            }

            .hero-kicker {
                margin: 0 0 0.5rem 0;
                font-family: "Oxanium", sans-serif;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                color: var(--neon-cyan) !important;
            }

            .hero-title {
                margin: 0 0 0.4rem 0;
                font-family: "Oxanium", sans-serif;
                font-size: 2.1rem;
                line-height: 1.05;
                letter-spacing: -0.005em;
                text-shadow: 0 0 18px rgba(98, 255, 247, 0.22);
            }

            .hero-subtitle {
                margin: 0;
                color: #d9e2ff !important;
                font-size: 1.05rem;
                max-width: 850px;
            }

            .chip-row {
                display: flex;
                gap: 0.5rem;
                margin-top: 1rem;
                flex-wrap: wrap;
            }

            .chip {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                background: rgba(11, 25, 63, 0.68);
                border: 1px solid rgba(98, 255, 247, 0.34);
                border-radius: 999px;
                padding: 0.35rem 0.8rem;
                font-size: 0.8rem;
                font-weight: 600;
                box-shadow: 0 0 12px rgba(98, 255, 247, 0.16);
            }

            .stTextInput > div > div > input {
                border-radius: 14px;
                border: 1px solid rgba(98, 255, 247, 0.36);
                box-shadow:
                    0 0 0 1px rgba(255, 95, 210, 0.13) inset,
                    0 10px 24px rgba(2, 8, 28, 0.45);
                background: rgba(9, 14, 37, 0.88);
                color: var(--text) !important;
            }

            .stTextInput > label,
            .stTextInput p {
                color: var(--text) !important;
            }

            .stTextInput input::placeholder {
                color: var(--text-soft) !important;
                opacity: 1;
            }

            .stTextInput > div > div > input:focus {
                border-color: rgba(255, 95, 210, 0.72) !important;
                box-shadow:
                    0 0 0 1px rgba(255, 95, 210, 0.58),
                    0 0 18px rgba(255, 95, 210, 0.22);
            }

            .stButton > button {
                border: 1px solid rgba(98, 255, 247, 0.42);
                border-radius: 14px;
                background: linear-gradient(90deg, #0a3f78 0%, #4f2ea4 50%, #99218f 100%);
                color: #f7fbff !important;
                font-family: "Oxanium", sans-serif;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                min-height: 2.9rem;
                box-shadow:
                    0 14px 26px rgba(0, 0, 0, 0.45),
                    0 0 18px rgba(98, 255, 247, 0.22);
                transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.2s ease;
            }

            .stButton > button:hover {
                filter: brightness(1.08);
                transform: translateY(-2px) scale(1.01);
                box-shadow:
                    0 18px 34px rgba(0, 0, 0, 0.52),
                    0 0 24px rgba(255, 95, 210, 0.3);
            }

            div[data-testid="stExpander"] {
                background: var(--panel-bg);
                border: 1px solid var(--panel-border);
                border-radius: 16px;
                box-shadow: var(--shadow);
                overflow: hidden;
                backdrop-filter: blur(6px);
                animation: panel-enter 0.35s ease-out;
            }

            div[data-testid="stExpander"] details summary {
                background: linear-gradient(90deg, rgba(98, 255, 247, 0.1), rgba(255, 95, 210, 0.08));
            }

            div[data-testid="stExpander"] details summary p {
                font-family: "Oxanium", sans-serif;
                font-weight: 700;
                color: #f2f6ff !important;
                letter-spacing: 0.02em;
            }

            div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
                color: var(--text) !important;
            }

            div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong {
                color: var(--neon-cyan) !important;
            }

            .phase-caption {
                color: var(--text-soft) !important;
                font-size: 0.92rem;
                letter-spacing: 0.02em;
                margin-bottom: 0.3rem;
            }

            .result-title {
                margin: 1.2rem 0 0.7rem 0;
                color: #f7fbff !important;
                font-family: "Oxanium", sans-serif;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                text-shadow: 0 0 14px rgba(98, 255, 247, 0.2);
            }

            @keyframes panel-enter {
                from {
                    opacity: 0;
                    transform: translateY(10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }

            @media (max-width: 768px) {
                .hero-box {
                    padding: 1.3rem 1.1rem;
                }
                .hero-title {
                    font-size: 1.65rem;
                }
                .hero-subtitle {
                    font-size: 0.98rem;
                }
                .chip {
                    font-size: 0.75rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

# --- Construcción del Grafo ---
def build_multiverse_graph(gemini_key, tavily_key, model_name):
    os.environ["GOOGLE_API_KEY"] = gemini_key
    os.environ["TAVILY_API_KEY"] = tavily_key

    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.3)
    tools = [TavilySearchResults(max_results=2)]

    # Definición de Agentes
    search_agent = create_agent(llm, tools, SEARCH_PROMPT)
    persona_agent = create_agent(llm, [], PERSONA_PROMPT)
    debater_agent = create_agent(llm, [], DEBATER_PROMPT)
    jury_agent = create_agent(llm, [], JURY_PROMPT)

    # Nodos
    workflow = StateGraph(AgentState)
    
    workflow.add_node("researcher", functools.partial(agent_node, agent=search_agent, name="Researcher"))
    workflow.add_node("call_tools", ToolNode(tools))
    workflow.add_node("persona_builder", functools.partial(persona_node, agent=persona_agent, name="PersonaBuilder"))
    workflow.add_node("debater", functools.partial(debate_node, agent=debater_agent, name="Debater"))
    workflow.add_node("jury", functools.partial(agent_node, agent=jury_agent, name="Jury"))

    # Lógica de flujo (Routing)
    workflow.set_entry_point("researcher")
    
    def should_continue(state):
        last_msg = state["messages"][-1]
        tool_call_msgs = sum(1 for msg in state["messages"] if getattr(msg, "tool_calls", None))
        if getattr(last_msg, "tool_calls", None) and tool_call_msgs < 3:
            return "call_tools"
        return "persona_builder"

    workflow.add_conditional_edges("researcher", should_continue)
    workflow.add_edge("call_tools", "researcher")
    workflow.add_edge("persona_builder", "debater")
    workflow.add_edge("debater", "jury")
    workflow.add_edge("jury", END)

    return workflow.compile()

# --- Interfaz Streamlit ---
def main():
    st.set_page_config(
        page_title="Multiverse Debate Arena",
        page_icon="⚔️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.markdown(
        """
        <section class="hero-box">
            <p class="hero-kicker">Arena Mode // Online</p>
            <h1 class="hero-title">⚔️ Multiverse Debate Arena</h1>
            <p class="hero-subtitle">
                Enfrenta personajes reales o ficticios y deja que una mesa de agentes investigue, debata y decida.
            </p>
            <div class="chip-row">
                <span class="chip">🎮 Matchmaking de personajes</span>
                <span class="chip">📚 Lore + facts reales</span>
                <span class="chip">👑 Final Boss verdict</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    
    with st.sidebar:
        st.markdown("## Configuración")
        st.caption("Las claves se usan solo para esta sesión.")
        g_key = st.text_input("Gemini API Key", type="password")
        t_key = st.text_input("Tavily API Key", type="password")
        model_name = st.selectbox(
            "Modelo Gemini",
            ["gemini-2.0-flash", "gemini-2.5-flash"],
            index=0,
        )
        st.markdown("---")
        st.markdown(
            """
            **Build recomendada**
            - Cruza universos: deporte + anime + cine.
            - Define el mapa: lluvia, ciudad, torneo, etc.
            - Elige modo: meme, serio, dramático o troll.
            """
        )
    
    user_input = st.text_input("¿Quiénes se enfrentan y sobre qué?", 
                               placeholder="Ej: Max Verstappen vs Batman sobre quién conduce mejor en lluvia")

    if st.button("¡EMPEZAR DEBATE!", use_container_width=True):
        if not g_key or not t_key:
            st.error("Faltan las APIs, crack.")
            return
        if not user_input.strip():
            st.warning("Describe primero el enfrentamiento para iniciar el debate.")
            return
            
        graph = build_multiverse_graph(g_key, t_key, model_name)
        phase_outputs: dict[str, str] = {}
        phase_order = ["researcher", "persona_builder", "debater", "jury"]

        try:
            with st.spinner("Inicializando la arena... cargando personajes..."):
                events = graph.stream(
                    {"messages": [HumanMessage(content=user_input)], "context_data": ""},
                    config={"recursion_limit": 35}
                )
                
                for event in events:
                    for node, value in event.items():
                        if node == "call_tools":
                            continue
                        if "messages" not in value or not value["messages"]:
                            continue

                        rendered = message_to_display_text(value["messages"][-1])
                        previous = phase_outputs.get(node, "")
                        if (
                            not previous
                            or previous == "_Consultando fuentes externas..._"
                            or (rendered and len(rendered) > len(previous))
                        ):
                            phase_outputs[node] = rendered
        except Exception as exc:
            st.error(f"No se pudo completar el flujo completo: {exc}")
            return

        if phase_outputs:
            st.markdown('<h3 class="result-title">Battle Log</h3>', unsafe_allow_html=True)
            missing = [node for node in phase_order if node not in phase_outputs]
            if missing:
                st.warning(f"Fases sin salida completa: {', '.join(missing)}")

            display_nodes = phase_order + [node for node in phase_outputs if node not in phase_order]
            for node in display_nodes:
                if node not in phase_outputs:
                    continue
                content = phase_outputs[node]
                phase_title, phase_caption, phase_icon = PHASE_META.get(
                    node, (node.title(), "Fase del pipeline.", "🧠")
                )
                with st.expander(f"{phase_icon} {phase_title}", expanded=(node == "jury")):
                    st.markdown(f'<p class="phase-caption">{phase_caption}</p>', unsafe_allow_html=True)
                    st.markdown(content)

if __name__ == "__main__":
    main()
