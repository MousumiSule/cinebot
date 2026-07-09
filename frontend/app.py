import streamlit as st
import httpx

API_URL = 'http://localhost:8000'

st.set_page_config(page_title='CineBot', page_icon='🎬', layout='wide')

# Session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'total_tokens' not in st.session_state:
    st.session_state.total_tokens = 0

# ── API helpers ───────────────────────────────────────────────────────
def call_api(query):
    try:
        r = httpx.post(
            f'{API_URL}/query',
            json={'query': query, 'chat_history': st.session_state.chat_history},
            timeout=60.0
        )
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        return {'error': 'Cannot connect to backend. Is uvicorn running on port 8000?'}
    except Exception as e:
        return {'error': str(e)}

def get_trending():
    try:
        r = httpx.get(f'{API_URL}/trending', timeout=15.0)
        return r.json().get('results', [])[:5]
    except Exception:
        return []

def get_metrics():
    try:
        r = httpx.get(f'{API_URL}/metrics', timeout=10.0)
        return r.json()
    except Exception:
        return {}

def check_health():
    try:
        r = httpx.get(f'{API_URL}/health', timeout=5.0)
        return r.status_code == 200
    except Exception:
        return False

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.title('🎬 CineBot')
    st.caption('AI Movie & Series Assistant')

    if check_health():
        st.success('Backend connected', icon='✅')
    else:
        st.error('Backend offline — start uvicorn first', icon='❌')

    st.divider()
    st.subheader('Session Stats')
    col1, col2 = st.columns(2)
    col1.metric('Messages', len(st.session_state.messages))
    col2.metric('Tokens', st.session_state.total_tokens)

    st.divider()
    st.subheader('Trending This Week')
    for m in get_trending():
        st.markdown(f"**{m['title']}** ({m['release_year']}) {m['rating']}★")

    st.divider()
    st.subheader('Pipeline Quality')
    metrics = get_metrics()
    if metrics and 'faithfulness' in metrics:
        st.metric('Faithfulness',     f"{metrics['faithfulness']:.2f}")
        st.metric('Answer Relevancy', f"{metrics['answer_relevancy']:.2f}")
        st.metric('Context Recall',   f"{metrics.get('context_recall', 'N/A')}")
    else:
        st.caption('Run RAGAS notebook to see scores')

    st.divider()
    if st.button('Clear Chat', use_container_width=True):
        st.session_state.messages     = []
        st.session_state.chat_history = []
        st.session_state.total_tokens = 0
        st.rerun()

# ── Main area ─────────────────────────────────────────────────────────
st.title('🎬 CineBot — AI Movie & Series Assistant')
st.caption('Ask me about movies, series, recommendations, reviews, and more.')

st.markdown('**Try asking:**')
examples = ['Top 10 thriller movies', 'Is Squid Game S2 worth watching?',
            'Tell me about Inception', 'Best sci-fi series on Netflix']
cols = st.columns(4)
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        st.session_state['prefill'] = ex

st.divider()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        if msg['role'] == 'assistant' and 'meta' in msg:
            meta = msg['meta']
            c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
            c1.caption(f"Source: {meta.get('source','')[:55]}")
            c2.caption(f"Route: {meta.get('intent','')}")
            c3.caption('Cache' if meta.get('cache_hit') else 'Live')
            c4.caption(f"{meta.get('tokens_used',0)} tokens")

# Chat input
prefill    = st.session_state.pop('prefill', '')
user_input = st.chat_input('Ask about any movie or series...')
query      = user_input or prefill

if query:
    st.session_state.messages.append({'role': 'user', 'content': query})
    with st.chat_message('user'):
        st.markdown(query)

    with st.chat_message('assistant'):
        with st.spinner('Thinking...'):
            result = call_api(query)

        if 'error' in result:
            st.error(result['error'])
            answer, meta = result['error'], {}
        else:
            answer = result['answer']
            meta   = {
                'intent':      result.get('intent', ''),
                'source':      result.get('source', ''),
                'cache_hit':   result.get('cache_hit', False),
                'tokens_used': result.get('tokens_used', 0),
            }
            st.session_state.total_tokens += meta['tokens_used']
            st.markdown(answer)
            c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
            c1.caption(f"Source: {meta['source'][:55]}")
            c2.caption(f"Route: {meta['intent']}")
            c3.caption('Cache' if meta['cache_hit'] else 'Live')
            c4.caption(f"{meta['tokens_used']} tokens")

        st.session_state.messages.append({'role': 'assistant', 'content': answer, 'meta': meta})
        st.session_state.chat_history.append({'role': 'user',      'content': query})
        st.session_state.chat_history.append({'role': 'assistant', 'content': answer})
        if len(st.session_state.chat_history) > 20:
            st.session_state.chat_history = st.session_state.chat_history[-20:]