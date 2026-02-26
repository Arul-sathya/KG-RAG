"""
ArXivMind — Core Engine
Multi-modal RAG + Knowledge Graph + LangChain over arXiv papers
"""

import os, re, time, json, warnings
import urllib.parse
import urllib.request
import requests
import numpy as np
import networkx as nx
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
warnings.filterwarnings('ignore')

# ── Constants ──────────────────────────────────────────────────────────────────
EMBED_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL        = 'llama-3.1-8b-instant'
ARXIV_API        = 'http://export.arxiv.org/api/query'

ARXIV_CATEGORIES = {
    'Machine Learning':        'cs.LG',
    'AI':                      'cs.AI',
    'Computation & Language':  'cs.CL',
    'Computer Vision':         'cs.CV',
    'Neural Networks':         'cs.NE',
    'Information Retrieval':   'cs.IR',
}

# ── LLM Client ─────────────────────────────────────────────────────────────────
class LLMClient:
    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key)

    def call(self, system: str, user: str,
             temperature: float = 0.1, max_tokens: int = 800) -> str:
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {'role': 'system', 'content': system},
                        {'role': 'user',   'content': user}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return resp.choices[0].message.content
            except Exception as e:
                err = str(e)
                if '429' in err:
                    time.sleep(25 * (attempt + 1))
                elif '401' in err:
                    raise Exception('Invalid Groq API key.')
                else:
                    raise
        raise Exception('Rate limit persists.')


# ── arXiv Fetcher ──────────────────────────────────────────────────────────────
def fetch_arxiv_papers(query: str, max_results: int = 20,
                        category: str = None) -> List[Dict]:
    """Fetch papers from arXiv API."""
    search_query = query
    if category:
        search_query = f'cat:{category} AND {query}'

    params = {
        'search_query': f'all:{search_query}',
        'start':        0,
        'max_results':  max_results,
        'sortBy':       'relevance',
        'sortOrder':    'descending'
    }

    try:
        param_str = '&'.join([f'{k}={urllib.parse.quote(str(v))}' for k, v in params.items()])
        url = f'{ARXIV_API}?{param_str}'
        resp = requests.get(url, timeout=20)
        root = ET.fromstring(resp.content)
    except Exception as e:
        print(f'arXiv fetch error: {e}')
        return []

    ns = {'atom': 'http://www.w3.org/2005/Atom',
          'arxiv': 'http://arxiv.org/schemas/atom'}

    papers = []
    for entry in root.findall('atom:entry', ns):
        try:
            arxiv_id = entry.find('atom:id', ns).text.split('/abs/')[-1]
            title    = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
            abstract = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
            published = entry.find('atom:published', ns).text[:10]

            authors = [
                a.find('atom:name', ns).text
                for a in entry.findall('atom:author', ns)
            ]

            categories = [
                c.get('term', '')
                for c in entry.findall('atom:category', ns)
            ]

            # Get PDF link
            pdf_url = None
            for link in entry.findall('atom:link', ns):
                if link.get('type') == 'application/pdf':
                    pdf_url = link.get('href')
                    break
            if not pdf_url:
                pdf_url = f'https://arxiv.org/pdf/{arxiv_id}'

            papers.append({
                'arxiv_id':   arxiv_id,
                'title':      title,
                'abstract':   abstract,
                'authors':    authors,
                'categories': categories,
                'published':  published,
                'pdf_url':    pdf_url,
                'url':        f'https://arxiv.org/abs/{arxiv_id}',
            })
        except Exception:
            continue

    return papers


def extract_keywords(text: str, llm: LLMClient) -> List[str]:
    """Extract key technical concepts from abstract."""
    raw = llm.call(
        'Extract technical keywords. Return ONLY a JSON array of strings, no markdown.',
        f'Extract 5-8 key technical concepts from this abstract:\n{text[:600]}',
        temperature=0.0, max_tokens=150
    )
    try:
        clean = re.sub(r'```(?:json)?|```', '', raw).strip()
        m = re.search(r'\[.+\]', clean, re.DOTALL)
        return json.loads(m.group() if m else clean)
    except:
        # Fallback: simple keyword extraction
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        return list(set(words))[:8]


# ── Knowledge Graph ────────────────────────────────────────────────────────────
class KnowledgeGraph:
    """
    Nodes: papers, authors, concepts
    Edges: cites, authored_by, discusses, related_to
    """
    def __init__(self):
        self.G = nx.DiGraph()
        self.concept_index: Dict[str, List[str]] = {}  # concept -> [paper_ids]

    def add_paper(self, paper: Dict, keywords: List[str]):
        pid = paper['arxiv_id']

        # Paper node
        self.G.add_node(pid, node_type='paper',
                         title=paper['title'],
                         abstract=paper['abstract'][:300],
                         published=paper['published'],
                         url=paper['url'],
                         categories=paper['categories'])

        # Author nodes + edges
        for author in paper['authors'][:5]:  # top 5 authors
            aid = f'author:{author}'
            if not self.G.has_node(aid):
                self.G.add_node(aid, node_type='author', name=author)
            self.G.add_edge(pid, aid, edge_type='authored_by')

        # Concept nodes + edges
        for kw in keywords:
            cid = f'concept:{kw.lower()}'
            if not self.G.has_node(cid):
                self.G.add_node(cid, node_type='concept', name=kw)
            self.G.add_edge(pid, cid, edge_type='discusses')
            # Update concept index
            self.concept_index.setdefault(kw.lower(), [])
            if pid not in self.concept_index[kw.lower()]:
                self.concept_index[kw.lower()].append(pid)

    def add_citation_edge(self, from_id: str, to_id: str):
        """Add a citation relationship between two papers."""
        if self.G.has_node(from_id) and self.G.has_node(to_id):
            self.G.add_edge(from_id, to_id, edge_type='cites')

    def infer_citation_links(self):
        """
        Infer likely citation links between loaded papers based on
        shared concepts and temporal order (older cited by newer).
        """
        paper_nodes = [n for n, d in self.G.nodes(data=True)
                       if d.get('node_type') == 'paper']

        for p1 in paper_nodes:
            for p2 in paper_nodes:
                if p1 == p2:
                    continue
                # Get concepts for each
                c1 = set(v for u, v, d in self.G.out_edges(p1, data=True)
                         if d.get('edge_type') == 'discusses')
                c2 = set(v for u, v, d in self.G.out_edges(p2, data=True)
                         if d.get('edge_type') == 'discusses')
                overlap = len(c1 & c2)
                if overlap >= 2:
                    d1 = self.G.nodes[p1].get('published', '2000-01-01')
                    d2 = self.G.nodes[p2].get('published', '2000-01-01')
                    # Older paper likely cited by newer
                    if d1 < d2:
                        self.G.add_edge(p2, p1, edge_type='likely_cites',
                                         shared_concepts=overlap)

    def get_related_papers(self, paper_id: str, depth: int = 2) -> List[str]:
        """Get papers related via the knowledge graph (multi-hop)."""
        if not self.G.has_node(paper_id):
            return []
        related = set()
        # BFS up to depth
        frontier = {paper_id}
        for _ in range(depth):
            next_frontier = set()
            for node in frontier:
                for neighbor in list(self.G.successors(node)) + list(self.G.predecessors(node)):
                    node_type = self.G.nodes[neighbor].get('node_type', '')
                    if node_type == 'paper' and neighbor != paper_id:
                        related.add(neighbor)
                        next_frontier.add(neighbor)
                    elif node_type == 'concept':
                        # Find other papers discussing same concept
                        for paper in self.concept_index.get(
                            self.G.nodes[neighbor].get('name', '').lower(), []
                        ):
                            if paper != paper_id:
                                related.add(paper)
                                next_frontier.add(paper)
            frontier = next_frontier
        return list(related)

    def get_concept_cluster(self, concept: str) -> Dict:
        """Get all papers and authors around a concept."""
        cid = f'concept:{concept.lower()}'
        if not self.G.has_node(cid):
            # fuzzy match
            for node in self.G.nodes():
                if concept.lower() in node.lower():
                    cid = node
                    break
            else:
                return {'papers': [], 'authors': []}

        papers  = []
        authors = []
        for neighbor in self.G.predecessors(cid):
            ndata = self.G.nodes[neighbor]
            if ndata.get('node_type') == 'paper':
                papers.append({
                    'id':    neighbor,
                    'title': ndata.get('title', ''),
                    'date':  ndata.get('published', '')
                })
            elif ndata.get('node_type') == 'author':
                authors.append(ndata.get('name', ''))

        return {'concept': concept, 'papers': papers, 'authors': authors}

    def get_stats(self) -> Dict:
        paper_nodes   = sum(1 for _, d in self.G.nodes(data=True) if d.get('node_type') == 'paper')
        author_nodes  = sum(1 for _, d in self.G.nodes(data=True) if d.get('node_type') == 'author')
        concept_nodes = sum(1 for _, d in self.G.nodes(data=True) if d.get('node_type') == 'concept')
        return {
            'papers':   paper_nodes,
            'authors':  author_nodes,
            'concepts': concept_nodes,
            'edges':    self.G.number_of_edges(),
        }

    def to_json(self) -> Dict:
        """Export graph for visualization."""
        nodes, edges = [], []
        for node, data in self.G.nodes(data=True):
            nodes.append({'id': node, **data})
        for u, v, data in self.G.edges(data=True):
            edges.append({'source': u, 'target': v, **data})
        return {'nodes': nodes, 'edges': edges}


# ── Vector Store ───────────────────────────────────────────────────────────────
class VectorStore:
    def __init__(self):
        self.embed_model = None
        self.index       = None
        self.chunks: List[Dict] = []

    def _load_model(self):
        if self.embed_model is None:
            self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    def add_papers(self, papers: List[Dict], progress_cb=None):
        self._load_model()
        new_chunks = []
        for paper in papers:
            # Chunk: title + abstract as one unit
            text = f"Title: {paper['title']}\n\nAbstract: {paper['abstract']}"
            new_chunks.append({
                'text':      text,
                'arxiv_id':  paper['arxiv_id'],
                'title':     paper['title'],
                'authors':   paper['authors'],
                'published': paper['published'],
                'url':       paper['url'],
                'chunk_type': 'abstract'
            })

            # Also chunk abstract into smaller pieces for fine retrieval
            words = paper['abstract'].split()
            for i in range(0, len(words), 80):
                chunk_text = ' '.join(words[i:i+80])
                if len(chunk_text) > 100:
                    new_chunks.append({
                        'text':      chunk_text,
                        'arxiv_id':  paper['arxiv_id'],
                        'title':     paper['title'],
                        'authors':   paper['authors'],
                        'published': paper['published'],
                        'url':       paper['url'],
                        'chunk_type': 'abstract_chunk'
                    })

        if not new_chunks:
            return

        if progress_cb:
            progress_cb(f'Embedding {len(new_chunks)} chunks...')

        texts = [c['text'] for c in new_chunks]
        embeds = self.embed_model.encode(
            texts, batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        faiss.normalize_L2(embeds)

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeds.shape[1])

        self.index.add(embeds)
        self.chunks.extend(new_chunks)

    def retrieve(self, query: str, top_k: int = 6,
                 paper_ids: List[str] = None) -> List[Dict]:
        if self.index is None or not self.chunks:
            return []
        self._load_model()
        q = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, min(top_k * 4, len(self.chunks)))
        results = []
        seen_ids = set()
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            chunk = {**self.chunks[idx], 'score': float(score)}
            if paper_ids and chunk['arxiv_id'] not in paper_ids:
                continue
            # Deduplicate by paper for abstract-level chunks
            key = chunk['arxiv_id'] if chunk['chunk_type'] == 'abstract' else f"{chunk['arxiv_id']}_{idx}"
            if key in seen_ids:
                continue
            seen_ids.add(key)
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results

    @property
    def num_papers(self) -> int:
        return len(set(c['arxiv_id'] for c in self.chunks))

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)


# ── LangChain-style Agent ──────────────────────────────────────────────────────
AGENT_TOOLS = [
    {
        'name': 'search_papers',
        'description': 'Search indexed arXiv papers by semantic similarity. Best for general questions about research topics.',
        'params': ['query', 'top_k (int)']
    },
    {
        'name': 'graph_lookup',
        'description': 'Look up papers, authors, or concepts in the knowledge graph. Best for "who works on X" or "what papers discuss Y".',
        'params': ['entity_type (paper|concept|author)', 'query']
    },
    {
        'name': 'multi_hop_reasoning',
        'description': 'Traverse the knowledge graph to find connections between concepts or papers across multiple hops.',
        'params': ['start_concept', 'end_concept']
    },
    {
        'name': 'compare_papers',
        'description': 'Compare methodologies, results, or claims across multiple specific papers.',
        'params': ['paper_ids (list)', 'aspect']
    },
    {
        'name': 'summarize_topic',
        'description': 'Summarize the state of research on a topic using retrieved papers.',
        'params': ['topic', 'focus (methodology|results|trends)']
    },
    {
        'name': 'find_authors',
        'description': 'Find authors who work on a specific topic and their papers.',
        'params': ['topic']
    },
    {
        'name': 'final_answer',
        'description': 'Provide the final comprehensive answer.',
        'params': ['answer']
    }
]

AGENT_SYSTEM = """You are ArXivMind, an expert AI research assistant with access to a knowledge graph and vector database of arXiv papers.

You operate as a LangChain-style agent: reason step by step, choose tools, and synthesize findings.

Available tools:
""" + json.dumps(AGENT_TOOLS, indent=2) + """

For each step respond with EXACTLY this JSON (no markdown):
{"thought": "my reasoning", "tool": "tool_name", "params": {"key": "value"}}

Rules:
- Always start with search_papers to ground your answer
- Use graph_lookup for author/concept questions
- Use multi_hop_reasoning for "connection between X and Y" questions
- Use compare_papers when asked to contrast specific papers
- Cite paper titles and arxiv IDs in your final answer
- Use at most 4 tool calls, then ALWAYS call final_answer
- If you have enough info after 2-3 tools, call final_answer immediately
- NEVER end without calling final_answer
"""


class ArXivMindAgent:
    def __init__(self, llm: LLMClient, store: VectorStore, graph: KnowledgeGraph):
        self.llm   = llm
        self.store = store
        self.graph = graph

    def _parse(self, text: str) -> Dict:
        clean = re.sub(r'```(?:json)?|```', '', text).strip()
        m = re.search(r'\{.+\}', clean, re.DOTALL)
        if m:
            return json.loads(m.group())
        raise ValueError(f'Cannot parse: {text[:150]}')

    def _run_tool(self, tool: str, params: Dict) -> str:

        if tool == 'search_papers':
            query  = params.get('query', '')
            top_k  = int(params.get('top_k', 5))
            chunks = self.store.retrieve(query, top_k=top_k)
            if not chunks:
                return 'No papers found. Load papers first.'
            parts = []
            for c in chunks:
                authors_str = ', '.join(c['authors'][:3])
                parts.append(
                    f'[{c["arxiv_id"]} | {c["published"]} | score={c["score"]:.3f}]\n'
                    f'Title: {c["title"]}\n'
                    f'Authors: {authors_str}\n'
                    f'URL: {c["url"]}\n'
                    f'Text: {c["text"][:400]}'
                )
            return '\n\n---\n\n'.join(parts)

        elif tool == 'graph_lookup':
            entity_type = params.get('entity_type', 'concept')
            query       = params.get('query', '')

            if entity_type == 'concept':
                result = self.graph.get_concept_cluster(query)
                papers_str = '\n'.join([
                    f'  - [{p["id"]}] {p["title"]} ({p["date"]})'
                    for p in result['papers'][:8]
                ])
                return (f'Concept: {query}\n'
                        f'Papers discussing this: {len(result["papers"])}\n'
                        f'{papers_str}')

            elif entity_type == 'author':
                matches = []
                for node, data in self.graph.G.nodes(data=True):
                    if data.get('node_type') == 'author' and \
                       query.lower() in data.get('name', '').lower():
                        # Find their papers
                        papers = [
                            p for p in self.graph.G.predecessors(node)
                            if self.graph.G.nodes[p].get('node_type') == 'paper'
                        ]
                        matches.append(f'{data["name"]}: {len(papers)} papers')
                return '\n'.join(matches) if matches else f'No author matching "{query}" found.'

            elif entity_type == 'paper':
                chunks = self.store.retrieve(query, top_k=3)
                if chunks:
                    c = chunks[0]
                    related = self.graph.get_related_papers(c['arxiv_id'], depth=1)
                    related_titles = []
                    for rid in related[:5]:
                        if self.graph.G.has_node(rid):
                            related_titles.append(self.graph.G.nodes[rid].get('title', rid))
                    return (f'Best match: {c["title"]} ({c["arxiv_id"]})\n'
                            f'Related papers: {", ".join(related_titles)}')
                return 'Paper not found.'

        elif tool == 'multi_hop_reasoning':
            start = params.get('start_concept', '')
            end   = params.get('end_concept', '')

            # Find papers for each concept
            start_papers = self.graph.concept_index.get(start.lower(), [])
            end_papers   = self.graph.concept_index.get(end.lower(), [])

            if not start_papers or not end_papers:
                # Fuzzy match
                all_concepts = list(self.graph.concept_index.keys())
                start_matches = [c for c in all_concepts if start.lower() in c]
                end_matches   = [c for c in all_concepts if end.lower() in c]
                if start_matches:
                    start_papers = self.graph.concept_index[start_matches[0]]
                if end_matches:
                    end_papers = self.graph.concept_index[end_matches[0]]

            # Find papers that bridge both concepts
            bridge_papers = set(start_papers) & set(end_papers)

            if bridge_papers:
                bridge_info = []
                for pid in list(bridge_papers)[:3]:
                    if self.graph.G.has_node(pid):
                        bridge_info.append(
                            f'  [{pid}] {self.graph.G.nodes[pid].get("title","")}'
                        )
                return (f'Papers connecting "{start}" and "{end}":\n' +
                        '\n'.join(bridge_info))
            else:
                return (f'No direct bridge found between "{start}" and "{end}". '
                        f'Start concept has {len(start_papers)} papers, '
                        f'end concept has {len(end_papers)} papers.')

        elif tool == 'compare_papers':
            paper_ids = params.get('paper_ids', [])
            aspect    = params.get('aspect', 'methodology')

            if not paper_ids:
                return 'No paper IDs provided.'

            parts = []
            for pid in paper_ids[:4]:
                chunks = self.store.retrieve(
                    aspect, top_k=2, paper_ids=[pid]
                )
                if chunks:
                    parts.append(
                        f'=== {chunks[0]["title"]} [{pid}] ===\n{chunks[0]["text"][:500]}'
                    )

            if not parts:
                return 'Papers not found in index.'

            ctx = '\n\n'.join(parts)
            return self.llm.call(
                f'You are a research analyst. Compare these papers on: {aspect}',
                f'Compare the following papers:\n\n{ctx}',
                max_tokens=600
            )

        elif tool == 'summarize_topic':
            topic  = params.get('topic', '')
            focus  = params.get('focus', 'methodology')
            chunks = self.store.retrieve(topic, top_k=6)
            if not chunks:
                return 'No relevant papers found.'
            ctx = '\n\n'.join([
                f'[{c["arxiv_id"]}] {c["title"]} ({c["published"]}):\n{c["text"][:400]}'
                for c in chunks
            ])
            return self.llm.call(
                f'Summarize the state of research on this topic, focusing on {focus}. Cite paper IDs.',
                f'Topic: {topic}\n\nPapers:\n{ctx}',
                max_tokens=700
            )

        elif tool == 'find_authors':
            topic  = params.get('topic', '')
            chunks = self.store.retrieve(topic, top_k=8)
            author_counts: Dict[str, int] = {}
            author_papers: Dict[str, List] = {}
            for c in chunks:
                for author in c['authors'][:3]:
                    author_counts[author] = author_counts.get(author, 0) + 1
                    author_papers.setdefault(author, [])
                    if c['title'] not in author_papers[author]:
                        author_papers[author].append(c['title'])
            if not author_counts:
                return 'No authors found.'
            sorted_authors = sorted(author_counts.items(),
                                     key=lambda x: x[1], reverse=True)
            lines = []
            for author, count in sorted_authors[:8]:
                papers = author_papers[author][:2]
                lines.append(f'{author} ({count} relevant papers): {"; ".join(papers)}')
            return '\n'.join(lines)

        elif tool == 'final_answer':
            return params.get('answer', '')

        return f'Unknown tool: {tool}'

    def run(self, question: str, progress_cb=None) -> Dict:
        conversation = [
            {'role': 'user',
             'content': (f'Question: {question}\n\n'
                         f'Papers loaded: {self.store.num_papers}\n'
                         f'Graph nodes: {self.graph.get_stats()}\n'
                         f'Begin your analysis.')}
        ]

        steps    = []
        max_iter = 7

        for _ in range(max_iter):
            messages = [{'role': 'system', 'content': AGENT_SYSTEM}] + conversation

            resp_text = ''
            for attempt in range(3):
                try:
                    resp = self.llm.client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=messages,
                        temperature=0.1,
                        max_tokens=700
                    )
                    resp_text = resp.choices[0].message.content
                    break
                except Exception as e:
                    if '429' in str(e):
                        time.sleep(25)
                    else:
                        raise

            try:
                action = self._parse(resp_text)
            except Exception as e:
                break

            tool    = action.get('tool', '')
            params  = action.get('params', {})
            thought = action.get('thought', '')

            if tool == 'final_answer':
                answer = params.get('answer', '')
                step   = {'thought': thought, 'tool': tool,
                          'params': params, 'result': answer}
                steps.append(step)
                if progress_cb:
                    progress_cb(step)
                return {'answer': answer, 'steps': steps}

            result = self._run_tool(tool, params)
            step   = {'thought': thought, 'tool': tool,
                      'params': params, 'result': result}
            steps.append(step)
            if progress_cb:
                progress_cb(step)

            conversation.append({'role': 'assistant', 'content': resp_text})
            conversation.append({'role': 'user',
                                  'content': f'Tool result:\n{result[:1500]}\n\nContinue.'})
            time.sleep(2)

        # Force a final answer by summarizing what was found in the steps
        gathered = []
        for s in steps:
            if s.get('result') and s['tool'] != 'final_answer':
                gathered.append(f"[{s['tool']}]: {str(s['result'])[:400]}")

        if gathered:
            summary_ctx = '\n\n'.join(gathered[:4])
            try:
                forced_answer = self.llm.call(
                    'You are a research analyst. Synthesize these tool results into a clear, comprehensive answer. Cite paper titles and IDs.',
                    f'Question: {conversation[0]["content"].split("Question:")[-1].split("\n")[0].strip()}\n\nResearch findings:\n{summary_ctx}',
                    max_tokens=700
                )
            except:
                forced_answer = '\n\n'.join([s['result'][:300] for s in steps if s.get('result')])
        else:
            forced_answer = 'No results found. Try loading more papers or rephrasing your question.'

        return {
            'answer': forced_answer,
            'steps':  steps
        }


# ── Main Store (holds everything) ─────────────────────────────────────────────
class ArXivMindStore:
    def __init__(self):
        self.vector_store = VectorStore()
        self.graph        = KnowledgeGraph()
        self.papers: List[Dict] = []
        self.loaded_topics: List[str] = []

    def ingest(self, query: str, max_results: int = 15,
               category: str = None, llm: LLMClient = None,
               progress_cb=None):
        """Fetch papers, embed them, and build knowledge graph."""

        if progress_cb:
            progress_cb(f'Searching arXiv for: "{query}"...')

        papers = fetch_arxiv_papers(query, max_results=max_results,
                                     category=category)
        if not papers:
            raise ValueError(f'No papers found for query: {query}')

        if progress_cb:
            progress_cb(f'Found {len(papers)} papers. Building index...')

        # Add to vector store
        self.vector_store.add_papers(papers, progress_cb=progress_cb)

        # Build knowledge graph
        if progress_cb:
            progress_cb('Building knowledge graph...')

        for i, paper in enumerate(papers):
            if progress_cb and i % 5 == 0:
                progress_cb(f'  Graph: processing paper {i+1}/{len(papers)}...')

            if llm:
                try:
                    keywords = extract_keywords(paper['abstract'], llm)
                    time.sleep(1)
                except:
                    keywords = paper['categories']
            else:
                keywords = paper['categories']

            self.graph.add_paper(paper, keywords)

        # Infer citation links
        self.graph.infer_citation_links()

        # Store papers
        existing_ids = {p['arxiv_id'] for p in self.papers}
        new_papers   = [p for p in papers if p['arxiv_id'] not in existing_ids]
        self.papers.extend(new_papers)
        self.loaded_topics.append(query)

        if progress_cb:
            stats = self.graph.get_stats()
            progress_cb(
                f'✓ Ingested {len(new_papers)} papers | '
                f'{stats["concepts"]} concepts | '
                f'{stats["edges"]} graph edges'
            )

        return len(new_papers)

    @property
    def stats(self) -> Dict:
        g = self.graph.get_stats()
        return {
            'papers':      len(self.papers),
            'chunks':      self.vector_store.num_chunks,
            'concepts':    g['concepts'],
            'authors':     g['authors'],
            'graph_edges': g['edges'],
            'topics':      self.loaded_topics,
        }
