import os
import json
import uuid
import requests
import anthropic
import traceback
from datetime import datetime
from dotenv import load_dotenv
from tavily import TavilyClient
from typing import Optional, TypedDict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

# ── Environment variables ──────────────────────────────────────────────────
# Keys are loaded from .env file — never hardcode keys in source code
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TMDB_API_KEY      = os.getenv("TMDB_API_KEY")
TAVILY_API_KEY    = os.getenv("TAVILY_API_KEY")

# ── API clients ────────────────────────────────────────────────────────────
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
tavily = TavilyClient(api_key=TAVILY_API_KEY)

# ── FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI(title="CineBot API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ──────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    chat_history: list = []

class QueryResponse(BaseModel):
    answer:      str
    intent:      str
    source:      str
    cache_hit:   bool
    tokens_used: int
    reasoning:   str
    timestamp:   str

# ── TMDB client ────────────────────────────────────────────────────────────
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG  = "https://image.tmdb.org/t/p/w500"

GENRE_MAP = {
    "action": 28, "adventure": 12, "animation": 16, "comedy": 35,
    "crime": 80, "documentary": 99, "drama": 18, "family": 10751,
    "fantasy": 14, "history": 36, "horror": 27, "music": 10402,
    "mystery": 9648, "romance": 10749, "sci-fi": 878, "science fiction": 878,
    "thriller": 53, "war": 10752, "western": 37
}

def tmdb_get(endpoint, params=None):
    # NOTE: params=None avoids mutable default argument bug (params={} reuses
    # the same dict across calls, causing api_key to bleed between requests)
    if params is None:
        params = {}
    params["api_key"]  = TMDB_API_KEY
    params["language"] = "en-US"
    r = requests.get(f"{TMDB_BASE}{endpoint}", params=params)
    r.raise_for_status()
    return r.json()

def format_movie(m, media_type="movie"):
    title   = m.get("title") or m.get("name", "Unknown")
    release = m.get("release_date") or m.get("first_air_date", "")
    return {
        "id":           m.get("id"),
        "title":        title,
        "media_type":   media_type,
        "release_year": release[:4] if release else "N/A",
        "rating":       round(m.get("vote_average", 0), 1),
        "vote_count":   m.get("vote_count", 0),
        "overview":     m.get("overview", ""),
        "popularity":   m.get("popularity", 0),
        "poster_url":   f"{TMDB_IMG}{m['poster_path']}" if m.get("poster_path") else None,
    }

def get_movies_by_genre(genre, min_votes=500):
    genre_id = GENRE_MAP.get(genre.lower())
    if not genre_id:
        return []
    data = tmdb_get("/discover/movie", {
        "with_genres":    genre_id,
        "sort_by":        "vote_average.desc",
        "vote_count.gte": min_votes
    })
    return [format_movie(m) for m in data["results"]]

def search_movie(query):
    data = tmdb_get("/search/multi", {"query": query})
    return [
        format_movie(item, item.get("media_type", "movie"))
        for item in data["results"]
        if item.get("media_type") in ("movie", "tv")
    ][:5]

def get_trending_raw():
    data = tmdb_get("/trending/all/week")
    return [format_movie(m, m.get("media_type", "movie")) for m in data["results"][:10]]

def build_tmdb_context(query, genre=None):
    q = query.lower()
    if "trending" in q or "this week" in q:
        movies = get_trending_raw()
        source = "TMDB Trending"
    elif genre and genre in GENRE_MAP:
        movies = get_movies_by_genre(genre)[:10]
        source = f"TMDB ({genre.title()} genre)"
    else:
        words  = [w for w in query.split() if len(w) > 3]
        movies = search_movie(" ".join(words[:4])) if words else get_trending_raw()
        source = "TMDB Search"
    lines = [f"Data from {source}:"]
    for i, m in enumerate(movies[:10], 1):
        lines.append(f"{i}. {m['title']} ({m['release_year']}) - {m['rating']}/10")
        lines.append(f"   {m['overview'][:150]}")
    return "\n".join(lines), source

# ── Tavily web search ──────────────────────────────────────────────────────
def web_search(query, max_results=5):
    response = tavily.search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
        include_answer=True
    )
    results = [{
        "title":   r.get("title", ""),
        "url":     r.get("url", ""),
        "content": r.get("content", "")[:800],
        "score":   round(r.get("score", 0), 3)
    } for r in response.get("results", [])]
    return results, response.get("answer", "")

def format_web_context(results, tavily_answer=""):
    parts = []
    if tavily_answer:
        parts.append(f"[Web Summary]\n{tavily_answer}")
    for i, r in enumerate(results, 1):
        parts.append(f"[Source {i}: {r['title']}]\nURL: {r['url']}\n{r['content']}")
    return "\n\n".join(parts)

# ── In-memory cache ────────────────────────────────────────────────────────
# NOTE: Originally implemented with ChromaDB (semantic similarity cache) but
# replaced with a plain dict during local development because ChromaDB's ONNX
# embedding model (~79MB) blocked uvicorn startup on slow connections.
# ChromaDB semantic cache can be restored once the model is fully downloaded.
query_cache = {}

def cache_lookup(query):
    return query_cache.get(query.strip().lower())

def cache_store(query, answer, source):
    query_cache[query.strip().lower()] = answer

# ── LangGraph state ────────────────────────────────────────────────────────
class CineBotState(TypedDict):
    query:        str
    chat_history: list
    intent:       str
    genre:        Optional[str]
    reasoning:    str
    context:      str
    source:       str
    cache_hit:    bool
    answer:       str
    tokens_used:  int
    timestamp:    str

# ── Prompts ────────────────────────────────────────────────────────────────
CLASSIFIER_PROMPT = (
    "You are a query classifier for CineBot, an AI movie assistant.\n"
    "Classify into one of these intents:\n"
    "- tmdb: user wants a ranked list, genre recommendations, or trending "
    "(e.g. top thrillers, best comedies, trending this week)\n"
    "- tmdb_search: user asks about a SPECIFIC movie or TV series by name "
    "(e.g. tell me about Inception, what is The Office, is Breaking Bad good)\n"
    "- web_search: user wants reviews, opinions, comparisons, or recent releases\n"
    "Also extract genre if present or null.\n"
    'Respond ONLY with valid JSON: {"intent": "...", "genre": "...", "reasoning": "..."}'
)

SYSTEM_PROMPT = (
    "You are CineBot, an expert AI assistant for movies and TV series.\n"
    "Always ground your answer in the retrieved context. Mention the data source.\n"
    "Format lists with title, year, and rating. Keep answers under 300 words.\n"
    "Be conversational and enthusiastic."
)

# ── LangGraph nodes ────────────────────────────────────────────────────────
def classify_node(state):
    cached = cache_lookup(state["query"])
    if cached:
        return {**state, "intent": "cache", "genre": None,
                "reasoning": "Served from cache", "context": cached,
                "source": "In-memory cache", "cache_hit": True, "answer": cached}
    response = claude.messages.create(
        model="claude-sonnet-4-6", max_tokens=150,
        system=CLASSIFIER_PROMPT,
        messages=[{"role": "user", "content": state["query"]}]
    )
    try:
        parsed    = json.loads(response.content[0].text.strip())
        intent    = parsed.get("intent", "web_search")
        genre     = parsed.get("genre")
        reasoning = parsed.get("reasoning", "")
    except Exception:
        intent, genre, reasoning = "web_search", None, "JSON parse error — defaulted to web_search"
    return {**state, "intent": intent, "genre": genre, "reasoning": reasoning, "cache_hit": False}


def retrieve_tmdb_node(state):
    context, source = build_tmdb_context(state["query"], genre=state.get("genre"))
    return {**state, "context": context, "source": source}


def retrieve_tmdb_search_node(state):
    # Strip filler phrases before passing to TMDB search API.
    # Passing full sentences like "tell me about Inception" returns no results —
    # TMDB search needs clean title text only.
    query = state["query"]
    for phrase in [
        "tell me about", "what is", "what are", "about the",
        "i want to know about", "can you tell me about",
        "tell me more about", "details about", "info on"
    ]:
        query = query.lower().replace(phrase, "").strip()

    results = search_movie(query)
    if not results:
        return {**state, "context": f"No results for: {state['query']}", "source": "TMDB Search"}
    lines = [f"TMDB results for '{state['query']}':"]
    for i, m in enumerate(results, 1):
        lines.append(f"{i}. {m['title']} ({m['release_year']}) [{m['media_type']}] - {m['rating']}/10")
        lines.append(f"   {m['overview'][:200]}")
    return {**state, "context": "\n".join(lines), "source": "TMDB Search"}


def retrieve_web_node(state):
    results, answer = web_search(state["query"])
    context = format_web_context(results, answer)
    urls    = " | ".join(r["url"] for r in results[:3])
    return {**state, "context": context, "source": f"Tavily ({urls})"}


def cache_passthrough_node(state):
    return state


def generate_node(state):
    if state.get("cache_hit"):
        return {**state, "tokens_used": 0, "timestamp": datetime.now().isoformat()}
    messages = list(state.get("chat_history", []))
    messages.append({
        "role": "user",
        "content": (
            f"Question: {state['query']}\n\n"
            f"Context:\n{state['context']}\n\n"
            f"Source: {state['source']}"
        )
    })
    response = claude.messages.create(
        model="claude-sonnet-4-6", max_tokens=1024,
        system=SYSTEM_PROMPT, messages=messages
    )
    answer = response.content[0].text
    cache_store(state["query"], answer, state["source"])
    return {
        **state,
        "answer":      answer,
        "tokens_used": response.usage.input_tokens + response.usage.output_tokens,
        "timestamp":   datetime.now().isoformat()
    }


def route_after_classify(state):
    return {
        "tmdb":        "retrieve_tmdb",
        "tmdb_search": "retrieve_tmdb_search",
        "web_search":  "retrieve_web",
        "cache":       "cache_passthrough",
    }.get(state["intent"], "retrieve_web")


# ── Build LangGraph ────────────────────────────────────────────────────────
graph_builder = StateGraph(CineBotState)
graph_builder.add_node("classify",            classify_node)
graph_builder.add_node("retrieve_tmdb",        retrieve_tmdb_node)
graph_builder.add_node("retrieve_tmdb_search", retrieve_tmdb_search_node)
graph_builder.add_node("retrieve_web",         retrieve_web_node)
graph_builder.add_node("cache_passthrough",    cache_passthrough_node)
graph_builder.add_node("generate",             generate_node)
graph_builder.set_entry_point("classify")
graph_builder.add_conditional_edges("classify", route_after_classify, {
    "retrieve_tmdb":        "retrieve_tmdb",
    "retrieve_tmdb_search": "retrieve_tmdb_search",
    "retrieve_web":         "retrieve_web",
    "cache_passthrough":    "cache_passthrough",
})
graph_builder.add_edge("retrieve_tmdb",        "generate")
graph_builder.add_edge("retrieve_tmdb_search", "generate")
graph_builder.add_edge("retrieve_web",         "generate")
graph_builder.add_edge("cache_passthrough",    END)
graph_builder.add_edge("generate",             END)
cinebot_graph = graph_builder.compile()

# ── API Endpoints ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0", "timestamp": datetime.now().isoformat()}


@app.get("/debug")
def debug():
    # Kept intentionally — used during development to diagnose missing API keys
    # and verify .env loading. Useful reference for troubleshooting deployments.
    return {
        "tmdb_key_set":      bool(TMDB_API_KEY),
        "tavily_key_set":    bool(TAVILY_API_KEY),
        "anthropic_key_set": bool(ANTHROPIC_API_KEY),
        "tmdb_key_preview":  TMDB_API_KEY[:6] if TMDB_API_KEY else "MISSING",
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        state = cinebot_graph.invoke({
            "query": req.query, "chat_history": req.chat_history,
            "intent": "", "genre": None, "reasoning": "",
            "context": "", "source": "", "cache_hit": False,
            "answer": "", "tokens_used": 0, "timestamp": ""
        })
        return QueryResponse(
            answer=state["answer"],       intent=state["intent"],
            source=state["source"],       cache_hit=state["cache_hit"],
            tokens_used=state["tokens_used"], reasoning=state["reasoning"],
            timestamp=state["timestamp"]
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/trending")
def trending():
    try:
        return {"results": get_trending_raw(), "timestamp": datetime.now().isoformat()}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
def metrics():
    for fname in ["ragas_scores_v2.json", "ragas_baseline.json"]:
        if os.path.exists(fname):
            with open(fname) as f:
                return json.load(f)
    return {"error": "No RAGAS scores found — run the evaluation notebook first"}
