"""
Multi-Hop Knowledge Graph RAG for AI Research Discovery
Streamlit UI — Multi-modal RAG + Knowledge Graph + LangChain Agent over arXiv papers
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import json
import time
import re
from engine import LLMClient, ArXivMindStore, ArXivMindAgent, ARXIV_CATEGORIES

st.set_page_config(
    page_title="Multi-Hop KG RAG — AI Research Discovery",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styles ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --bg:       #050510;
    --surface:  #0a0a1a;
    --border:   #1a1a3a;
    --accent:   #6366f1;
    --accent2:  #06b6d4;
    --green:    #10b981;
    --red:      #f43f5e;
    --yellow:   #f59e0b;
    --text:     #e2e8f0;
    --muted:    #64748b;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: var(--bg) !important;
    color: var(--text) !important;
}
.stApp { background: var(--bg) !important; }

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #08081a !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.82rem !important;
    border-radius: 6px !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: white !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    letter-spacing: 0.04em !important;
    font-size: 0.75rem !important;
    padding: 0.55rem 1.5rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; transform: translateY(-1px) !important; }

.paper-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    padding: 1rem 1.2rem;
    border-radius: 6px;
    margin-bottom: 0.7rem;
}
.paper-title {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.paper-meta {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    margin-bottom: 0.5rem;
}
.paper-abstract {
    font-size: 0.8rem;
    color: #94a3b8;
    line-height: 1.6;
}

.stat-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.stat-val {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent2);
}
.stat-lbl {
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}

.answer-box {
    background: #080818;
    border: 1px solid var(--accent);
    border-radius: 6px;
    padding: 1.4rem 1.6rem;
    font-size: 0.88rem;
    line-height: 1.75;
    margin-top: 1rem;
}

.step-card {
    background: #080818;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.7rem 1rem;
    margin-bottom: 0.4rem;
    font-size: 0.8rem;
}
.step-tool {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.step-thought {
    color: var(--muted);
    font-size: 0.78rem;
    margin-top: 0.25rem;
    font-style: italic;
}

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: -0.3rem;
    font-family: 'Space Mono', monospace;
}

.concept-tag {
    display: inline-block;
    background: #1a1a3a;
    border: 1px solid var(--accent);
    color: #818cf8;
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    padding: 0.15rem 0.5rem;
    border-radius: 3px;
    margin: 0.1rem;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    background: var(--surface) !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────────────────────────────────────
if 'store'   not in st.session_state: st.session_state.store   = None
if 'agent'   not in st.session_state: st.session_state.agent   = None
if 'llm'     not in st.session_state: st.session_state.llm     = None
if 'history' not in st.session_state: st.session_state.history = []


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">KG·RAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Multi-Hop Knowledge Graph RAG</div>', unsafe_allow_html=True)
    st.markdown('---')

    api_key = st.text_input('Groq API Key', type='password',
                             placeholder='gsk_...',
                             help='Free at console.groq.com')

    if api_key and api_key != st.session_state.get('_last_key'):
        try:
            llm   = LLMClient(api_key)
            store = ArXivMindStore()
            agent = ArXivMindAgent(llm, store.vector_store, store.graph)
            st.session_state.llm     = llm
            st.session_state.store   = store
            st.session_state.agent   = agent
            st.session_state._last_key = api_key
            st.success('✓ Connected')
        except Exception as e:
            st.error(f'Error: {e}')

    st.markdown('---')
    st.markdown('**Load Research Papers**')

    topic_query = st.text_input('Search topic', placeholder='e.g. RAG retrieval augmented generation')
    category = st.selectbox('Category filter', ['Any'] + list(ARXIV_CATEGORIES.keys()))
    num_papers = st.slider('Papers to fetch', 5, 30, 15)

    if st.button('FETCH PAPERS', use_container_width=True):
        if not st.session_state.store:
            st.error('Enter your API key first.')
        elif not topic_query.strip():
            st.warning('Enter a topic.')
        else:
            cat_code = ARXIV_CATEGORIES.get(category) if category != 'Any' else None
            status_ph = st.empty()
            msgs = []
            def on_progress(msg):
                msgs.append(msg)
                status_ph.markdown('\n\n'.join([f'`{m}`' for m in msgs[-5:]]))

            with st.spinner('Fetching from arXiv...'):
                try:

                    # Always create a fresh store so new topic replaces old papers
                    fresh_store = ArXivMindStore()
                    n = fresh_store.ingest(
                        topic_query.strip(),
                        max_results=num_papers,
                        category=cat_code,
                        llm=st.session_state.llm,
                        progress_cb=on_progress
                    )
                    # Save fresh store and rebuild agent
                    st.session_state.store = fresh_store
                    st.session_state.agent = ArXivMindAgent(
                        st.session_state.llm,
                        fresh_store.vector_store,
                        fresh_store.graph
                    )
                    status_ph.empty()
                    st.success(f'✓ Loaded {n} papers for "{topic_query.strip()}"')
                    st.rerun()
                except Exception as e:
                    st.error(f'Error: {e}')

    # Stats
    if st.session_state.store and st.session_state.store.papers:
        s = st.session_state.store.stats
        st.markdown('---')
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{s["papers"]}</div><div class="stat-lbl">Papers</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{s["concepts"]}</div><div class="stat-lbl">Concepts</div></div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{s["authors"]}</div><div class="stat-lbl">Authors</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{s["graph_edges"]}</div><div class="stat-lbl">KG Edges</div></div>', unsafe_allow_html=True)

        if s['topics']:
            st.markdown('**Loaded topics:**')
            for t in s['topics']:
                st.markdown(f'`{t}`')

    st.markdown('---')
    st.markdown(
        '<div style="font-size:0.62rem;color:#475569;font-family:Space Mono">'
        'LLM: llama-3.1-8b-instant<br>'
        'Embeddings: all-MiniLM-L6-v2<br>'
        'Vector DB: FAISS<br>'
        'Graph: NetworkX<br>'
        'Data: arXiv API (free)'
        '</div>',
        unsafe_allow_html=True
    )


# ── Main Tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    '🤖 Agent Q&A', '🗺️ Knowledge Graph', '📄 Papers', '🔬 Compare', '📚 History'
])


# ━━━ TAB 1: Agent Q&A ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.markdown('### Ask the Research Agent')
    st.markdown(
        '<div style="font-size:0.75rem;color:#64748b;margin-bottom:1rem">'
        'The agent plans retrieval, traverses the knowledge graph via multi-hop reasoning, '
        'and synthesizes answers grounded in real arXiv papers.'
        '</div>',
        unsafe_allow_html=True
    )

    example_qs = [
        'What are the main approaches to retrieval-augmented generation?',
        'Who are the most prolific authors on LLM fine-tuning?',
        'What is the connection between attention mechanisms and transformers?',
        'Compare the methodologies of the top 3 papers on instruction tuning',
        'What are the latest trends in efficient LLM inference?',
        'Summarize the state of research on knowledge graph integration with LLMs',
    ]

    with st.expander('💡 Example questions'):
        for q in example_qs:
            if st.button(q, key=f'eq_{q[:15]}'):
                st.session_state['_pq'] = q

    question = st.text_area(
        'Question',
        value=st.session_state.pop('_pq', ''),
        height=80,
        placeholder='Ask anything about the loaded papers...',
        label_visibility='collapsed'
    )

    col_btn, _ = st.columns([1, 5])
    with col_btn:
        run_btn = st.button('ASK AGENT', use_container_width=True)

    if run_btn:
        if not st.session_state.agent:
            st.error('Enter your Groq API key.')
        elif not st.session_state.store or not st.session_state.store.papers:
            st.error('Load papers first using the sidebar.')
        elif not question.strip():
            st.warning('Enter a question.')
        else:
            steps_ph = st.empty()
            steps_rendered = []

            tool_colors = {
                'search_papers':      '#6366f1',
                'graph_lookup':       '#06b6d4',
                'multi_hop_reasoning':'#f59e0b',
                'compare_papers':     '#10b981',
                'summarize_topic':    '#8b5cf6',
                'find_authors':       '#f43f5e',
                'final_answer':       '#10b981',
            }

            def on_step(step):
                steps_rendered.append(step)
                html = ''
                for s in steps_rendered:
                    color = tool_colors.get(s['tool'], '#64748b')
                    html += (
                        f'<div class="step-card">'
                        f'<span class="step-tool" style="color:{color}">{s["tool"]}</span>'
                        f'<div class="step-thought">{s.get("thought","")[:140]}</div>'
                        f'</div>'
                    )
                steps_ph.markdown(html, unsafe_allow_html=True)

            with st.spinner('Agent reasoning...'):
                result = st.session_state.agent.run(question, progress_cb=on_step)

            steps_ph.empty()

            st.markdown(
                f'<div class="answer-box">{result["answer"]}</div>',
                unsafe_allow_html=True
            )

            with st.expander(f'🔍 Reasoning trace ({len(result["steps"])} steps)'):
                for i, step in enumerate(result['steps']):
                    st.markdown(f'**Step {i+1}: `{step["tool"]}`**')
                    if step.get('thought'):
                        st.markdown(f'*{step["thought"]}*')
                    if step.get('params'):
                        st.code(json.dumps(step['params'], indent=2), language='json')
                    if step.get('result') and step['tool'] != 'final_answer':
                        with st.expander('Result preview'):
                            st.text(str(step['result'])[:800])
                    st.divider()

            st.session_state.history.append({
                'question': question,
                'answer':   result['answer'],
                'steps':    len(result['steps']),
                'time':     pd.Timestamp.now().strftime('%H:%M:%S')
            })


# ━━━ TAB 2: Knowledge Graph ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.markdown('### Knowledge Graph')
    st.markdown(
        '<div style="font-size:0.75rem;color:#64748b;margin-bottom:1rem">'
        'Papers, authors, and concepts linked by their relationships.'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.store or not st.session_state.store.papers:
        st.info('Load papers to see the knowledge graph.')
    else:
        graph = st.session_state.store.graph
        G     = graph.G

        # ── 3D Knowledge Graph ─────────────────────────────────────────────
        import networkx as nx

        degree_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)
        top_nodes = set([n for n, _ in degree_sorted[:100]])
        subG = G.subgraph(top_nodes)

        # 3D spring layout
        pos3d = nx.spring_layout(subG, dim=3, k=1.2, iterations=50, seed=42)

        # Color palette per node type
        node_colors  = {
            'paper':   {'color': '#818cf8', 'size': 14, 'symbol': 'circle'},
            'author':  {'color': '#34d399', 'size': 9,  'symbol': 'diamond'},
            'concept': {'color': '#fb923c', 'size': 7,  'symbol': 'square'},
        }

        fig_g = go.Figure()

        # Draw edges first
        edge_x, edge_y, edge_z = [], [], []
        for u, v in subG.edges():
            if u in pos3d and v in pos3d:
                x0,y0,z0 = pos3d[u]
                x1,y1,z1 = pos3d[v]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]
                edge_z += [z0, z1, None]

        fig_g.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(color='rgba(99,102,241,0.15)', width=1),
            hoverinfo='none',
            showlegend=False
        ))

        # Draw nodes by type
        for ntype, style in node_colors.items():
            nodes_t = [n for n in subG.nodes()
                       if subG.nodes[n].get('node_type') == ntype and n in pos3d]
            if not nodes_t:
                continue

            xs = [pos3d[n][0] for n in nodes_t]
            ys = [pos3d[n][1] for n in nodes_t]
            zs = [pos3d[n][2] for n in nodes_t]

            labels, hovers = [], []
            for n in nodes_t:
                d = subG.nodes[n]
                if ntype == 'paper':
                    lbl = d.get('title', n)[:35] + '...'
                    deg = subG.degree(n)
                    hovers.append(f"{d.get('title',n)[:60]}<br>Connections: {deg}<br>{d.get('published','')}")
                elif ntype == 'author':
                    lbl = d.get('name', n)
                    hovers.append(f"Author: {d.get('name',n)}<br>Connections: {subG.degree(n)}")
                else:
                    lbl = d.get('name', n)
                    hovers.append(f"Concept: {d.get('name',n)}<br>Papers: {subG.degree(n)}")
                labels.append(lbl)

            # Size by degree centrality
            degrees = [subG.degree(n) for n in nodes_t]
            max_deg = max(degrees) if degrees else 1
            sizes = [style['size'] + (d / max_deg) * 12 for d in degrees]

            fig_g.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode='markers+text',
                marker=dict(
                    size=sizes,
                    color=style['color'],
                    symbol=style['symbol'],
                    opacity=0.85,
                    line=dict(width=0.5, color='rgba(0,0,0,0.3)'),
                ),
                text=labels,
                textfont=dict(size=8, color='rgba(255,255,255,0.6)'),
                textposition='top center',
                hovertext=hovers,
                hovertemplate='%{hovertext}<extra>' + ntype + '</extra>',
                name=f'{ntype.capitalize()}s ({len(nodes_t)})'
            ))

        fig_g.update_layout(
            template='plotly_dark',
            paper_bgcolor='#050510',
            scene=dict(
                bgcolor='#050510',
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                           showspikes=False, visible=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                           showspikes=False, visible=False),
                zaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                           showspikes=False, visible=False),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
            ),
            font=dict(family='Space Mono', color='#e2e8f0'),
            height=600,
            showlegend=True,
            legend=dict(
                bgcolor='rgba(5,5,16,0.8)',
                bordercolor='#1a1a3a',
                borderwidth=1,
                font=dict(size=10)
            ),
            margin=dict(l=0, r=0, t=10, b=0),
        )

        st.markdown(
            '<div style="font-size:0.7rem;color:#64748b;margin-bottom:0.5rem">'
            '🟣 Papers &nbsp;&nbsp; 🟢 Authors &nbsp;&nbsp; 🟠 Concepts &nbsp;&nbsp; '
            '<em>Drag to rotate · Scroll to zoom · Hover for details</em>'
            '</div>',
            unsafe_allow_html=True
        )
        st.plotly_chart(fig_g, use_container_width=True)

        # Concept explorer
        st.markdown('**Explore a concept**')
        concepts = [
            G.nodes[n].get('name', n)
            for n in G.nodes()
            if G.nodes[n].get('node_type') == 'concept'
        ]
        concepts.sort()
        if concepts:
            selected_concept = st.selectbox('Select concept', concepts[:50])
            if selected_concept:
                result = graph.get_concept_cluster(selected_concept)
                if result['papers']:
                    st.markdown(f'**Papers discussing "{selected_concept}":**')
                    for p in result['papers'][:6]:
                        st.markdown(
                            f'<div class="paper-card">'
                            f'<div class="paper-title">{p["title"]}</div>'
                            f'<div class="paper-meta">{p["id"]} · {p["date"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )


# ━━━ TAB 3: Papers ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.markdown('### Loaded Papers')

    if not st.session_state.store or not st.session_state.store.papers:
        st.info('Load papers from the sidebar.')
    else:
        papers = st.session_state.store.papers

        # Search filter
        search = st.text_input('Filter papers', placeholder='Search title or abstract...')

        filtered = papers
        if search:
            filtered = [p for p in papers
                        if search.lower() in p['title'].lower()
                        or search.lower() in p['abstract'].lower()]

        st.markdown(f'Showing {len(filtered)} of {len(papers)} papers')

        for p in filtered[:30]:
            authors_str = ', '.join(p['authors'][:3])
            if len(p['authors']) > 3:
                authors_str += f' +{len(p["authors"])-3}'
            cats = ' · '.join(p['categories'][:3])
            abstract_preview = p['abstract'][:250] + '...' if len(p['abstract']) > 250 else p['abstract']

            st.markdown(
                f'<div class="paper-card">'
                f'<div class="paper-title"><a href="{p["url"]}" target="_blank" style="color:#e2e8f0;text-decoration:none">{p["title"]}</a></div>'
                f'<div class="paper-meta">{p["arxiv_id"]} · {p["published"]} · {authors_str} · {cats}</div>'
                f'<div class="paper-abstract">{abstract_preview}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        # Timeline
        if len(papers) > 3:
            st.markdown('**Publication Timeline**')
            df_papers = pd.DataFrame(papers)
            df_papers['published'] = pd.to_datetime(df_papers['published'])
            df_papers['year_month'] = df_papers['published'].dt.to_period('M').astype(str)
            timeline = df_papers.groupby('year_month').size().reset_index(name='count')

            fig_t = go.Figure()
            fig_t.add_trace(go.Bar(
                x=timeline['year_month'],
                y=timeline['count'],
                marker_color='#6366f1',
                marker_line_width=0
            ))
            fig_t.update_layout(
                template='plotly_dark',
                paper_bgcolor='#050510', plot_bgcolor='#080818',
                font=dict(family='Space Mono', color='#e2e8f0', size=10),
                height=200, showlegend=False,
                margin=dict(l=0, r=0, t=10, b=0)
            )
            st.plotly_chart(fig_t, use_container_width=True)


# ━━━ TAB 4: Compare ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.markdown('### Compare Papers')
    st.markdown(
        '<div style="font-size:0.75rem;color:#64748b;margin-bottom:1rem">'
        'Select papers to compare their methodologies, results, or contributions.'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.store or not st.session_state.store.papers:
        st.info('Load papers first.')
    else:
        papers = st.session_state.store.papers
        paper_options = {f'{p["title"][:60]}... [{p["arxiv_id"]}]': p['arxiv_id']
                         for p in papers}

        selected_papers = st.multiselect(
            'Select papers to compare (2-4)',
            options=list(paper_options.keys()),
            max_selections=4
        )

        aspect = st.selectbox('Compare on',
                               ['methodology', 'results', 'contributions',
                                'limitations', 'datasets used', 'evaluation metrics'])

        if st.button('COMPARE', key='compare_btn'):
            if len(selected_papers) < 2:
                st.warning('Select at least 2 papers.')
            elif not st.session_state.llm:
                st.error('API key required.')
            else:
                paper_ids = [paper_options[p] for p in selected_papers]
                with st.spinner('Comparing papers...'):
                    result = st.session_state.agent.run(
                        f'Compare these papers on their {aspect}: {", ".join(paper_ids)}'
                    )
                st.markdown(
                    f'<div class="answer-box">{result["answer"]}</div>',
                    unsafe_allow_html=True
                )


# ━━━ TAB 5: History ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    st.markdown('### Query History')
    if not st.session_state.history:
        st.info('No queries yet.')
    else:
        for item in reversed(st.session_state.history):
            with st.expander(f'[{item["time"]}] {item["question"][:65]}...'):
                st.markdown(f'*{item["steps"]} agent steps*')
                st.markdown(
                    f'<div class="answer-box">{item["answer"]}</div>',
                    unsafe_allow_html=True
                )
