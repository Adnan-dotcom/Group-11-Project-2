"""ChronoGraph: Temporal GraphRAG for Enterprise Forensics — Streamlit UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

# Ensure chronograph/ root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import ENTITY_TYPE_COLORS, THEME, settings
from src.data_generator import generate_breach_dataset, load_dataset, save_dataset
from src.graph_store import TemporalGraphStore
from src.memory import ConversationMemory
from src.retriever import HybridTemporalRetriever
from src.schemas import EvidenceDocument, SourceType
from src.synthesizer import ForensicSynthesizer, export_forensic_markdown
from src.temporal_extractor import TemporalExtractor
from src.vector_store import ChronoVectorStore

# ---------------------------------------------------------------------------
# Page Config & High-Contrast Light-Mode CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ChronoGraph — Enterprise Temporal GraphRAG",
    page_icon="🕒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    code, pre {{
        font-family: 'JetBrains Mono', monospace !important;
    }}
    @keyframes fadeSlideIn {{
        from {{ opacity: 0; transform: translateY(12px) scale(0.985); }}
        to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}
    @keyframes pulseGlow {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }}
        50% {{ box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }}
    }}
    @keyframes liquidAmbient {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    .stApp {{
        background: linear-gradient(125deg, #EEF2FF 0%, #F8FAFC 35%, #ECFEFF 70%, #F1F5F9 100%);
        background-size: 250% 250%;
        animation: liquidAmbient 18s ease infinite;
        color: {THEME['text_primary']};
    }}
    section[data-testid="stSidebar"] {{
        background: rgba(255, 255, 255, 0.72);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border-right: 1px solid rgba(255, 255, 255, 0.6);
        box-shadow: 4px 0 24px rgba(15, 23, 42, 0.04);
    }}
    .cg-header {{
        padding: 1.45rem 1.75rem;
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 58, 138, 0.88) 100%);
        backdrop-filter: blur(24px) saturate(180%);
        -webkit-backdrop-filter: blur(24px) saturate(180%);
        color: #FFFFFF;
        box-shadow: 0 16px 36px rgba(15, 23, 42, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.22);
        margin-bottom: 1.15rem;
        animation: fadeSlideIn 0.55s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .cg-header-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }}
    .cg-header h1 {{
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #FFFFFF;
    }}
    .cg-header p {{
        margin: 0.4rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }}
    .cg-header code {{
        background: rgba(255, 255, 255, 0.14);
        color: #93C5FD;
        padding: 0.1rem 0.4rem;
        border-radius: 5px;
    }}
    .cg-live-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #6EE7B7;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }}
    .cg-live-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34D399;
        animation: pulseGlow 2s infinite;
    }}
    .cg-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.1rem;
        animation: fadeSlideIn 0.55s ease-out;
    }}
    .cg-kpi {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid {THEME['accent_primary']};
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .cg-kpi:hover {{
        transform: translateY(-3px);
        box-shadow: 0 10px 22px rgba(29, 78, 216, 0.1);
    }}
    .cg-kpi-label {{
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
    }}
    .cg-kpi-val {{
        font-size: 1.5rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.15rem;
    }}
    .cg-chain-bar {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        padding: 0.75rem 1rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        margin-bottom: 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        animation: fadeSlideIn 0.65s ease-out;
    }}
    .cg-chain-title {{
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569;
        margin-right: 0.35rem;
    }}
    .cg-hop {{
        background: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        transition: background 0.15s ease, transform 0.15s ease;
    }}
    .cg-hop:hover {{
        background: #DBEAFE;
        transform: scale(1.03);
    }}
    .cg-hop-danger {{
        background: #FEF2F2;
        color: #B91C1C;
        border-color: #FECACA;
    }}
    .cg-arrow {{
        color: #94A3B8;
        font-weight: 700;
    }}
    .cg-card {{
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4ED8;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        background-color: #FFFFFF;
        margin-bottom: 0.7rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        animation: fadeSlideIn 0.35s ease-out;
    }}
    .cg-card-graph {{ border-left-color: #0F766E; }}
    .cg-card-vector {{ border-left-color: #B45309; }}
    .cg-card:hover {{
        transform: translateY(-2px);
        border-color: #60A5FA;
        box-shadow: 0 8px 20px rgba(29, 78, 216, 0.09);
    }}
    .cg-badge {{
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 0.35rem;
    }}
    .badge-hybrid {{ background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }}
    .badge-graph {{ background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }}
    .badge-vector {{ background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background: #FFFFFF;
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 0.45rem 0.9rem;
        font-weight: 600;
    }}
    button[kind="primary"] {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }}
    button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(29, 78, 216, 0.28) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Engine Initialization & Indexing Helpers
# ---------------------------------------------------------------------------

def build_index(force_reset: bool = False) -> tuple[TemporalGraphStore, ChronoVectorStore]:
    """Ensure synthetic breach dataset is extracted and persisted into Graph + Chroma."""
    graph_store = TemporalGraphStore()
    vector_store = ChronoVectorStore()

    if force_reset or graph_store.graph.number_of_nodes() == 0 or vector_store.count() == 0:
        docs = generate_breach_dataset()
        save_dataset(docs)
        graph_store.reset()
        vector_store.reset()

        extractor = TemporalExtractor()
        for doc in docs:
            extraction = extractor.extract(doc)
            graph_store.add_extraction(extraction, save=False)
        graph_store.save()
        vector_store.ingest_documents(docs)

    return graph_store, vector_store


@st.cache_resource(show_spinner="Initializing ChronoGraph stores...")
def get_stores() -> tuple[TemporalGraphStore, ChronoVectorStore]:
    return build_index(force_reset=False)


def render_pyvis_graph(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    height_px: int = 520,
) -> str:
    """Render a high-contrast light-mode PyVis HTML network string."""
    net = Network(
        height=f"{height_px}px",
        width="100%",
        bgcolor="#FFFFFF",
        font_color="#0F172A",
        directed=True,
        cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-3200, central_gravity=0.35, spring_length=145, spring_strength=0.04)

    for node in nodes:
        nid = node["id"]
        etype = node.get("entity_type", "EVENT")
        color = ENTITY_TYPE_COLORS.get(etype, "#475569")
        net.add_node(
            nid,
            label=nid,
            title=f"<b>{nid}</b><br>Type: {etype}",
            color={"background": color, "border": "#0F172A"},
            font={"color": "#FFFFFF", "size": 12, "face": "Inter, Arial"},
            shape="box",
            margin=8,
        )

    for edge in edges:
        src = edge["source"]
        dst = edge["target"]
        pred = edge.get("predicate", "REL")
        vf = edge.get("valid_from", "")
        vt = edge.get("valid_to") or "open"
        sid = edge.get("source_id", "")
        is_state = bool(edge.get("is_state", False))
        desc = edge.get("description", "")
        title = (
            f"<b>{pred}</b><br>{desc}<br>"
            f"Source: {sid}<br>Valid: {vf} → {vt}"
        )
        net.add_edge(
            src,
            dst,
            label=pred,
            title=title,
            color="#4338CA" if is_state else "#1D4ED8",
            dashes=is_state,
            width=2.0 if is_state else 1.5,
            font={"size": 9, "color": "#334155", "strokeWidth": 2, "strokeColor": "#FFFFFF"},
            arrows="to",
        )

    return net.generate_html(notebook=False)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

SAMPLE_QUERIES = [
    "Who had admin access to prod-db-01 on 2025-10-08T21:00:00Z?",
    "How did EMAIL-401 lead to data exfiltration to 185.220.101.42?",
    "Was firewall rule FW-442 active during the 42 GB exfiltration on Oct 8?",
    "What happened first: Alice Chen's Lead_SRE revocation or Bob Martinez's Temp_Admin_Role grant?",
    "How long was svc-deploy-bot API key key-9f3a valid before rotation?",
]

graph_store, vector_store = get_stores()
retriever = HybridTemporalRetriever(graph_store, vector_store)
synthesizer = ForensicSynthesizer()

with st.sidebar:
    st.markdown("### 🕒 ChronoGraph Control")
    stats = graph_store.get_stats()

    col_a, col_b = st.columns(2)
    col_a.metric("Graph Nodes", stats["node_count"])
    col_b.metric("Temporal Edges", stats["edge_count"])
    col_c, col_d = st.columns(2)
    col_c.metric("Chroma Docs", vector_store.count())
    col_d.metric("Mode", settings.llm_mode.split("-")[0].upper())

    st.caption(
        f"**Backend:** `{stats['backend']}`  \n"
        f"**Extraction Model:** `{settings.gemini_flash_model}`  \n"
        f"**Synthesis Model:** `{settings.gemini_pro_model}`  \n"
        f"**Embeddings:** `{settings.gemini_embedding_model if settings.has_gemini_key else 'local-hashed-256d'}`"
    )

    if st.button("🔄 Rebuild Synthetic Breach Index", use_container_width=True):
        with st.spinner("Re-extracting temporal graph and ChromaDB vectors..."):
            st.cache_resource.clear()
            build_index(force_reset=True)
        st.success("Index rebuilt cleanly!")
        st.rerun()

    st.divider()
    st.markdown("#### Retrieval Settings")
    retrieval_mode = st.radio(
        "Engine Mode",
        ["ChronoGraph (Temporal GraphRAG)", "Baseline Vector RAG", "Side-by-Side Comparison"],
        index=0,
    )
    max_hops = st.slider("Max Graph Hops", min_value=1, max_value=5, value=3)
    top_k = st.slider("Top-K Evidence", min_value=3, max_value=12, value=8)

    use_time_override = st.checkbox("Override Time Window", value=False)
    override_start: Optional[str] = None
    override_end: Optional[str] = None
    if use_time_override:
        override_start = st.text_input("Start (ISO UTC)", value="2025-10-07T00:00:00Z")
        override_end = st.text_input("End (ISO UTC)", value="2025-10-09T23:59:59Z")

    st.divider()
    st.markdown("#### Sample Forensic Queries")
    for idx, q in enumerate(SAMPLE_QUERIES):
        if st.button(q, key=f"sample_{idx}", use_container_width=True):
            st.session_state["active_query"] = q


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="cg-header">
        <div class="cg-header-top">
            <h1>ChronoGraph: Temporal GraphRAG for Enterprise Forensics</h1>
            <span class="cg-live-pill"><span class="cg-live-dot"></span>{settings.llm_mode.upper()} READY</span>
        </div>
        <p>Time-constrained hybrid retrieval over NetworkX/Neo4j Temporal Knowledge Graphs &amp; ChromaDB with mandatory <code>[Source_ID, Timestamp]</code> citations.</p>
    </div>
    <div class="cg-kpi-grid">
        <div class="cg-kpi"><div class="cg-kpi-label">Graph Nodes</div><div class="cg-kpi-val">{stats['node_count']}</div></div>
        <div class="cg-kpi"><div class="cg-kpi-label">Temporal Edges</div><div class="cg-kpi-val">{stats['edge_count']}</div></div>
        <div class="cg-kpi"><div class="cg-kpi-label">Indexed Artifacts</div><div class="cg-kpi-val">{vector_store.count()}</div></div>
        <div class="cg-kpi"><div class="cg-kpi-label">Graph Backend</div><div class="cg-kpi-val">{stats['backend'].upper()}</div></div>
    </div>
    <div class="cg-chain-bar">
        <span class="cg-chain-title">Incident Chain:</span>
        <span class="cg-hop">EMAIL-401</span><span class="cg-arrow">→</span>
        <span class="cg-hop">ws-evance-14</span><span class="cg-arrow">→</span>
        <span class="cg-hop">vpn-gateway-eu</span><span class="cg-arrow">→</span>
        <span class="cg-hop">bastion-02</span><span class="cg-arrow">→</span>
        <span class="cg-hop">staging-api-01</span><span class="cg-arrow">→</span>
        <span class="cg-hop">prod-db-01</span><span class="cg-arrow">→</span>
        <span class="cg-hop cg-hop-danger">185.220.101.42 (42.1 GB)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_investigate, tab_graph, tab_timeline, tab_ingest = st.tabs(
    ["🔍 Investigate", "🕸️ Temporal Graph", "📅 Chronological Timeline", "📥 Ingest & Evaluation"]
)

# ---------------------------------------------------------------------------
# Tab 1: Investigate
# ---------------------------------------------------------------------------

with tab_investigate:
    if "conversation_memory" not in st.session_state:
        st.session_state["conversation_memory"] = ConversationMemory(max_turns=10)
    conv_memory: ConversationMemory = st.session_state["conversation_memory"]

    mem_col1, mem_col2, mem_col3 = st.columns([3, 1.5, 1])
    with mem_col1:
        active_ents = conv_memory.get_active_entities(limit=4)
        if len(conv_memory) > 0:
            ent_badges = " ".join(
                f'<span class="cg-badge badge-hybrid">{e}</span>' for e in active_ents
            )
            st.markdown(
                f"**Session Memory:** `{len(conv_memory)}/{conv_memory.max_turns}` turn(s) "
                f"{ent_badges}",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Ask an initial forensic question, then follow up (e.g., *'Who approved that?'* or *'What happened next?'*).")
    with mem_col2:
        use_memory = st.checkbox("Use follow-up memory", value=True, key="use_conv_memory")
    with mem_col3:
        if st.button("Clear Chat", use_container_width=True, disabled=len(conv_memory) == 0):
            conv_memory.clear()
            st.session_state.pop("last_answer", None)
            st.rerun()

    default_q = st.session_state.get("active_query", SAMPLE_QUERIES[1])
    query = st.text_area("Forensic Investigation Question", value=default_q, height=80)
    run_btn = st.button("Run Forensic Investigation", type="primary")
    active_mem = conv_memory if use_memory else None

    if run_btn and query.strip():
        if retrieval_mode == "Side-by-Side Comparison":
            col_cg, col_base = st.columns(2)
            with col_cg:
                st.markdown("#### ✅ ChronoGraph (Temporal GraphRAG)")
                cg_ret = retriever.retrieve_chronograph(
                    query,
                    top_k=top_k,
                    override_start=override_start,
                    override_end=override_end,
                    max_hops=max_hops,
                    memory=active_mem,
                )
                cg_ans = synthesizer.synthesize(query, cg_ret, memory=active_mem)
                conv_memory.add_from_answer(cg_ans)
                st.info(cg_ans.confidence_note)
                st.markdown(cg_ans.answer)
                with st.expander("Query Plan & Graph Edges"):
                    st.json(cg_ans.query_plan.model_dump())
                    st.dataframe(pd.DataFrame(cg_ans.subgraph_edges), use_container_width=True)

            with col_base:
                st.markdown("#### ⚠️ Baseline Vector RAG")
                base_ret = retriever.retrieve_baseline_vector(query, top_k=min(top_k, 5))
                base_ans = synthesizer.synthesize(query, base_ret)
                st.warning("No temporal validity filtering or multi-hop graph traversal applied.")
                st.markdown(base_ans.answer)
        else:
            if retrieval_mode.startswith("ChronoGraph"):
                ret = retriever.retrieve_chronograph(
                    query,
                    top_k=top_k,
                    override_start=override_start,
                    override_end=override_end,
                    max_hops=max_hops,
                    memory=active_mem,
                )
                ans = synthesizer.synthesize(query, ret, memory=active_mem)
                conv_memory.add_from_answer(ans)
            else:
                ret = retriever.retrieve_baseline_vector(query, top_k=top_k)
                ans = synthesizer.synthesize(query, ret)

            st.session_state["last_answer"] = ans

            st.markdown(f"**Execution Mode:** `{ans.mode}` &nbsp;|&nbsp; {ans.confidence_note}")
            st.markdown(ans.answer)

            dl_col1, dl_col2 = st.columns(2)
            dl_col1.download_button(
                "📄 Export Forensic Report (Markdown)",
                data=export_forensic_markdown(ans),
                file_name="chronograph_forensic_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            dl_col2.download_button(
                "🧾 Export Raw Findings (JSON)",
                data=json.dumps(ans.model_dump(), indent=2),
                file_name="chronograph_forensic_report.json",
                mime="application/json",
                use_container_width=True,
            )

            with st.expander("🧭 Decomposed Temporal Query Plan", expanded=False):
                st.json(ans.query_plan.model_dump())

            st.markdown("#### Retrieved Evidence Artifacts")
            for ev in ans.retrieved_evidence:
                badge_cls = f"badge-{ev.channel}" if ev.channel in {"hybrid", "graph", "vector"} else "badge-hybrid"
                card_cls = f"cg-card cg-card-{ev.channel}" if ev.channel in {"graph", "vector"} else "cg-card"
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <span class="cg-badge {badge_cls}">{ev.channel.upper()}</span>
                        <strong>{ev.source_id}</strong> &nbsp;·&nbsp; <code>{ev.timestamp}</code>
                        &nbsp;·&nbsp; <em>{ev.source_type}</em> &nbsp;·&nbsp; score: <code>{ev.score}</code>
                        <br><strong>{ev.title}</strong>
                        <p style="margin:0.35rem 0 0 0;color:#334155;">{ev.content}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if ans.subgraph_edges:
                st.markdown("#### Matched Temporal Subgraph")
                html = render_pyvis_graph(ans.subgraph_nodes, ans.subgraph_edges, height_px=420)
                components.html(html, height=440, scrolling=True)

    turns = conv_memory.get_recent_turns()
    if turns:
        with st.expander(f"💬 Conversation History ({len(turns)} turn{'s' if len(turns) != 1 else ''})", expanded=not run_btn):
            for turn in turns:
                with st.chat_message("user"):
                    st.markdown(turn.query)
                with st.chat_message("assistant"):
                    st.markdown(turn.answer)
                    meta_parts = [f"turn `{turn.turn_id}`", f"intent `{turn.intent}`"]
                    if turn.entities:
                        meta_parts.append("entities: " + ", ".join(f"`{e}`" for e in turn.entities[:4]))
                    if turn.citations:
                        meta_parts.append("citations: " + ", ".join(f"`{c}`" for c in turn.citations[:6]))
                    st.caption(" · ".join(meta_parts))


# ---------------------------------------------------------------------------
# Tab 2: Full Temporal Graph Explorer
# ---------------------------------------------------------------------------

with tab_graph:
    st.markdown("#### Interactive Temporal Knowledge Graph")
    all_nodes = graph_store.get_all_nodes()
    all_edges = graph_store.get_all_edges()

    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        entity_options = ["All Entities"] + sorted(n["id"] for n in all_nodes)
        selected_entity = st.selectbox("Focus Entity (1-hop neighborhood)", options=entity_options)
    with filter_col2:
        state_only = st.checkbox("Show validity-window state edges only", value=False)

    if selected_entity != "All Entities":
        disp_nodes, disp_edges = graph_store.traverse_causal_chain([selected_entity], max_hops=1)
    else:
        disp_nodes, disp_edges = all_nodes, all_edges

    if state_only:
        disp_edges = [e for e in disp_edges if e.get("is_state")]
        node_ids = {e["source"] for e in disp_edges} | {e["target"] for e in disp_edges}
        disp_nodes = [n for n in disp_nodes if n["id"] in node_ids]

    # Color legend
    legend_html = " ".join(
        f'<span class="cg-badge" style="background:{color};color:#fff;">{etype}</span>'
        for etype, color in list(ENTITY_TYPE_COLORS.items())[:8]
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    html_full = render_pyvis_graph(disp_nodes, disp_edges, height_px=540)
    components.html(html_full, height=560, scrolling=True)

    st.markdown("#### Temporal Edges Table")
    if disp_edges:
        df_edges = pd.DataFrame(disp_edges)[
            ["source_id", "source", "predicate", "target", "valid_from", "valid_to", "is_state", "description"]
        ]
        st.dataframe(df_edges, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Trace Chronological Attack Path")
    node_list = sorted(n["id"] for n in all_nodes)
    if len(node_list) >= 2:
        pcol1, pcol2, pcol3 = st.columns([2, 2, 1])
        src_default = node_list.index("bastion-02") if "bastion-02" in node_list else 0
        dst_default = node_list.index("185.220.101.42") if "185.220.101.42" in node_list else 1
        path_src = pcol1.selectbox("Source Entity", options=node_list, index=src_default)
        path_dst = pcol2.selectbox("Target Entity", options=node_list, index=dst_default)
        path_hops = pcol3.number_input("Max Hops", min_value=1, max_value=8, value=6)
        if st.button("Trace Chronological Path"):
            path_edges = graph_store.find_temporal_path(path_src, path_dst, max_hops=int(path_hops))
            if path_edges:
                for step_idx, pe in enumerate(path_edges, start=1):
                    ev_ts = pe.get("event_time") or pe.get("valid_from")
                    st.markdown(
                        f"{step_idx}. `{pe['source']}` —**`{pe['predicate']}`**→ `{pe['target']}` "
                        f"(`{pe['source_id']}`, `{ev_ts}`)"
                    )
            else:
                st.warning(f"No chronologically non-decreasing path found from `{path_src}` to `{path_dst}`.")


# ---------------------------------------------------------------------------
# Tab 3: Chronological Timeline & Validity Windows
# ---------------------------------------------------------------------------

with tab_timeline:
    st.markdown("#### State Validity Windows (`valid_from` → `valid_to`)")
    all_edges = graph_store.get_all_edges()
    timeline_entities = ["All Entities"] + sorted(
        {e["source"] for e in all_edges} | {e["target"] for e in all_edges}
    )
    selected_tl_entity = st.selectbox("Filter Timeline by Entity", options=timeline_entities)
    filtered_edges = (
        all_edges
        if selected_tl_entity == "All Entities"
        else graph_store.get_entity_timeline(selected_tl_entity)
    )
    state_rows = [
        {
            "Fact": f"{e['source']} {e['predicate']} {e['target']}",
            "Source": e["source_id"],
            "Start": e["valid_from"],
            "End": e.get("valid_to") or "2025-10-16T00:00:00Z",
            "Entity": e["source"],
        }
        for e in filtered_edges
        if e.get("is_state")
    ]
    if state_rows:
        df_states = pd.DataFrame(state_rows)
        fig_gantt = px.timeline(
            df_states,
            x_start="Start",
            x_end="End",
            y="Fact",
            color="Source",
            hover_data=["Entity", "Source"],
            title="Active Roles, Credentials & Firewall Rules Over Time",
            template="plotly_white",
        )
        fig_gantt.update_yaxes(autorange="reversed")
        fig_gantt.update_layout(height=380, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_gantt, use_container_width=True)

    st.markdown("#### Chronological Event Stream")
    docs = load_dataset()
    event_rows = [
        {
            "Timestamp": d.timestamp,
            "Source_ID": d.source_id,
            "Type": d.source_type.value,
            "Author": d.author,
            "Title": d.title,
        }
        for d in sorted(docs, key=lambda x: x.timestamp)
    ]
    df_events = pd.DataFrame(event_rows)
    fig_scatter = px.scatter(
        df_events,
        x="Timestamp",
        y="Type",
        color="Type",
        hover_data=["Source_ID", "Title", "Author"],
        title="Enterprise Forensic Evidence Timeline (UTC)",
        template="plotly_white",
    )
    fig_scatter.update_traces(marker=dict(size=12, line=dict(width=1, color="#0F172A")))
    fig_scatter.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.dataframe(df_events, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 4: Ingest New Evidence & Evaluation Results
# ---------------------------------------------------------------------------

with tab_ingest:
    st.markdown("#### Ingest New Forensic Evidence Artifact")
    with st.form("ingest_form"):
        c1, c2, c3 = st.columns(3)
        new_sid = c1.text_input("Source ID", value="DOC-025")
        new_type = c2.selectbox("Source Type", [t.value for t in SourceType])
        new_ts = c3.text_input("Timestamp (ISO UTC)", value="2025-10-14T10:00:00Z")
        new_author = st.text_input("Author", value="marcus.reid")
        new_title = st.text_input("Title", value="Follow-up Endpoint Scan on ws-evance-14")
        new_content = st.text_area(
            "Content",
            value="ws-evance-14 scan confirmed no residual persistence linked to 185.220.101.42.",
        )
        submitted = st.form_submit_button("Extract & Ingest into ChronoGraph")

    if submitted:
        doc = EvidenceDocument(
            source_id=new_sid.strip(),
            source_type=SourceType(new_type),
            timestamp=new_ts.strip(),
            author=new_author.strip(),
            title=new_title.strip(),
            content=new_content.strip(),
        )
        extractor = TemporalExtractor()
        res = extractor.extract(doc)
        graph_store.add_extraction(res, save=True)
        vector_store.ingest_documents([doc])
        retriever.refresh_entities()
        st.success(f"Ingested {doc.source_id}: extracted {len(res.triplets)} temporal triplets.")

    st.divider()
    st.markdown("#### Evaluation Suite Benchmark Summary")
    summary_path = settings.eval_output_dir / "eval_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        m1, m2, m3 = st.columns(3)
        cg_m = summary["chronograph"]
        bl_m = summary["baseline_vector_rag"]
        m1.metric(
            "Temporal Precision",
            f"{cg_m['temporal_precision']:.1%}",
            delta=f"{(cg_m['temporal_precision'] - bl_m['temporal_precision']):+.1%}",
        )
        m2.metric(
            "Multi-Hop Causal Recall",
            f"{cg_m['multi_hop_causal_recall']:.1%}",
            delta=f"{(cg_m['multi_hop_causal_recall'] - bl_m['multi_hop_causal_recall']):+.1%}",
        )
        m3.metric(
            "Citation Faithfulness",
            f"{cg_m['citation_faithfulness']:.1%}",
            delta=f"{(cg_m['citation_faithfulness'] - bl_m['citation_faithfulness']):+.1%}",
        )
        chart_path = settings.eval_output_dir / "benchmark_comparison.png"
        if chart_path.exists():
            st.image(str(chart_path), caption="Baseline Vector RAG vs. ChronoGraph Benchmark")
    else:
        st.info("Run `python eval/run_eval.py` to generate the benchmark metrics and comparison chart.")
