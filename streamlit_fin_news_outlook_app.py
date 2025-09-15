"""
Streamlit app: Sector Outlook from Business Standard headlines using FinBERT
  
"""

import streamlit as st
import feedparser
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time
from sklearn.preprocessing import MinMaxScaler

# ----------------------
# Config
# ----------------------
SECTOR_RSS = {
    "Banking & Finance": "https://www.business-standard.com/rss-feeds/finance/rss.xml",
    "IT": "https://www.business-standard.com/rss-feeds/it/rss.xml",
    "Energy": "https://www.business-standard.com/rss-feeds/energy/rss.xml",
    "Industries": "https://www.business-standard.com/rss-feeds/industry.xml",
    "Auto": "https://www.business-standard.com/rss-feeds/auto/rss.xml",
}

MODEL_NAME = "ProsusAI/finbert"  # HuggingFace
MAX_HEADLINES = 200  # how many headlines to fetch/show
ROLLING_WINDOW_DAYS = 30
TAU_HOURS = 48  # recency decay

# ----------------------
# Utilities & Caching
# ----------------------
@st.cache_data(ttl=3600)
def fetch_rss(url, max_items=200):
    """Fetch RSS and return DataFrame of headlines."""
    feed = feedparser.parse(url)
    items = []
    for e in feed.entries[:max_items]:
        published = None
        if hasattr(e, 'published'):
            try:
                published = pd.to_datetime(e.published)
            except Exception:
                published = None
        items.append({
            'title': e.get('title', ''),
            'summary': e.get('summary', ''),
            'link': e.get('link', ''),
            'published': published,
            'fetched_at': datetime.now(timezone.utc)
        })
    return pd.DataFrame(items)

@st.cache_resource(hash_funcs={AutoTokenizer: id, AutoModelForSequenceClassification: id})
def load_model(model_name=MODEL_NAME):
    """Load tokenizer + model into memory (cached)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def score_texts(tokenizer, model, texts, batch_size=16, device=None):
    """Return continuous sentiment score (pos - neg) and max confidence for each text."""
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors='pt')
            if device != -1:
                encoded = {k:v.to('cuda') for k,v in encoded.items()}
                model.to('cuda')
            out = model(**encoded)
            logits = out.logits.cpu()
            probs = torch.nn.functional.softmax(logits, dim=-1).numpy()
            # Assumes labels [negative, neutral, positive]
            neg = probs[:, 0]
            neu = probs[:, 1]
            pos = probs[:, 2]
            cont = pos - neg
            conf = probs.max(axis=1)
            for c, cf in zip(cont, conf):
                scores.append((float(c), float(cf)))
    return scores

# ----------------------
# Metrics
# ----------------------

def recency_weight(published, now=None, tau_hours=TAU_HOURS):
    if published is None:
        return 0.1
    if now is None:
        now = datetime.now(timezone.utc)
    delta = now - published.to_pydatetime().replace(tzinfo=timezone.utc)
    hours = delta.total_seconds() / 3600.0
    return np.exp(-hours / tau_hours)


def compute_daily_metrics(df):
    """Given a DataFrame of headlines (must have sentiment, confidence, published), compute metrics."""
    now = datetime.now(timezone.utc)
    df = df.copy()
    df['published'] = pd.to_datetime(df['published'], errors='coerce')
    df['recency_w'] = df['published'].apply(lambda x: recency_weight(x, now))
    df['sw'] = df['sentiment'] * df['recency_w']

    # basic metrics
    S_mean = np.average(df['sentiment'], weights=df['recency_w']) if len(df) else 0.0
    S_std = np.sqrt(np.cov(df['sentiment'], aweights=df['recency_w'])) if len(df) > 1 else 0.0
    V = len(df)
    SWV = df['sw'].sum()
    conf_mean = df['confidence'].mean() if 'confidence' in df else 0.0

    # Surprise/Breakout: compare today's volume vs median of last 14 days
    # Placeholder if historical not present
    breakout = (V / max(1, df['recency_w'].rolling(window=14, min_periods=1).median().iloc[-1])) if 'recency_w' in df else V

    metrics = {
        'S_mean': float(S_mean),
        'S_std': float(S_std),
        'V': int(V),
        'SWV': float(SWV),
        'conf_mean': float(conf_mean),
        'breakout': float(breakout if np.isfinite(breakout) else V)
    }
    return metrics


def normalize_metrics(metrics, history_stats=None):
    """Normalize metrics 0-1 using history_stats dict with min/max for each metric. If not provided, use simple scaling."""
    # Simple ad-hoc normalization for demo. For production, compute rolling min/max from history data.
    out = {}
    out['S_mean_n'] = (metrics['S_mean'] + 1) / 2  # [-1,1] -> [0,1]
    out['S_std_n'] = np.tanh(metrics['S_std'])  # rough
    out['V_n'] = np.tanh(metrics['V'] / 20.0)
    out['SWV_n'] = np.tanh(metrics['SWV'])
    out['breakout_n'] = np.tanh(metrics['breakout'] / 5.0)
    out['conf_n'] = metrics['conf_mean']
    return out


def compute_outlook_score(norm):
    """Combine normalized metrics into a single 0-100 score. Weights are tunable."""
    # weights (tweak after backtest)
    w = {
        'S_mean': 0.45,
        'S_momentum': 0.15,  # placeholder (we use breakout for momentum proxy)
        'SWV': 0.15,
        'V': 0.05,
        'S_std': -0.10,
        'breakout': 0.10,
        'conf': 0.20
    }
    # Simple composition
    base = 0.5
    score = base
    score += w['S_mean'] * norm['S_mean_n']
    score += w['SWV'] * norm['SWV_n']
    score += w['V'] * norm['V_n']
    score += w['S_std'] * norm['S_std_n']
    score += w['breakout'] * norm['breakout_n']
    score += w['conf'] * norm['conf_n']
    # map to 0-100
    score = np.clip(score, 0.0, 1.0)
    return int(score * 100)

# ----------------------
# Streamlit UI
# ----------------------

def main():
    st.set_page_config(page_title='Sector Outlook (Business Standard + FinBERT)', layout='wide')
    st.title('Sector Outlook — Business Standard headlines + FinBERT')
    st.caption('Quick prototype: headlines → FinBERT → Outlook meter. Use responsibly. Replace RSS if needed.')

    # Sidebar: sector selection & controls
    st.sidebar.header('Settings')
    sector = st.sidebar.selectbox('Choose sector', list(SECTOR_RSS.keys()))
    num_headlines = st.sidebar.slider('Max headlines', 10, MAX_HEADLINES, 100)
    run_scoring = st.sidebar.button('Fetch & Score Now')

    # Load model lazily
    with st.spinner('Loading model...'):
        tokenizer, model = load_model()

    # Fetch headlines
    rss_url = SECTOR_RSS[sector]
    with st.spinner('Fetching headlines...'):
        df = fetch_rss(rss_url, max_items=num_headlines)

    if df.empty:
        st.warning('No headlines found for this RSS feed. Try another sector or check the feed URL.')
        return

    # Prepare texts
    df['text'] = (df['title'].fillna('') + '. ' + df['summary'].fillna('')).str.strip()
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)
    df = df.head(num_headlines)

    # Score if user pressed button (or auto-run)
    if run_scoring or st.sidebar.checkbox('Auto run scoring on load', value=True):
        with st.spinner('Scoring headlines with FinBERT (this may take a moment)...'):
            texts = df['text'].tolist()
            results = score_texts(tokenizer, model, texts)
            df['sentiment'] = [r[0] for r in results]
            df['confidence'] = [r[1] for r in results]
            df['published'] = pd.to_datetime(df['published'], errors='coerce')

    else:
        # placeholder neutral scores
        df['sentiment'] = 0.0
        df['confidence'] = 0.0
        df['published'] = pd.to_datetime(df['published'], errors='coerce')

    # Metrics & Outlook
    metrics = compute_daily_metrics(df)
    norm = normalize_metrics(metrics)
    outlook = compute_outlook_score(norm)

    # Layout: left meter, middle headlines, right charts
    left, mid, right = st.columns([1, 2, 2])

    with left:
        st.metric('Sector', sector)
        st.progress(outlook / 100.0)
        st.markdown(f"**Outlook score:** {outlook} / 100")
        label = 'Neutral'
        if outlook <= 25:
            label = 'Very Bearish'
        elif outlook <= 40:
            label = 'Bearish'
        elif outlook <= 60:
            label = 'Neutral / Watch'
        elif outlook <= 80:
            label = 'Bullish'
        else:
            label = 'Very Bullish'
        st.markdown(f"**Label:** {label}")

        st.write('**Top contributing metrics**')
        st.write(pd.DataFrame({
            'metric': ['S_mean','S_std','V','SWV','conf_mean','breakout'],
            'value': [metrics['S_mean'], metrics['S_std'], metrics['V'], metrics['SWV'], metrics['conf_mean'], metrics['breakout']]
        }).set_index('metric'))

    with mid:
        st.subheader('Recent Headlines')
        show_df = df[['published', 'title', 'link', 'sentiment', 'confidence']].copy()
        show_df['published'] = show_df['published'].dt.tz_localize(None)
        st.dataframe(show_df.sort_values('published', ascending=False).reset_index(drop=True))

        # show top positive & negative
        st.write('Top positive headlines')
        st.write(df.sort_values('sentiment', ascending=False).head(5)[['published','title','sentiment']])
        st.write('Top negative headlines')
        st.write(df.sort_values('sentiment', ascending=True).head(5)[['published','title','sentiment']])

    with right:
        st.subheader('Charts')
        # Sentiment distribution
        try:
            import altair as alt
            chart_df = df[['sentiment','confidence']].copy()
            chart_df['idx'] = range(len(chart_df))
            c = alt.Chart(chart_df).mark_circle(size=60).encode(
                x='idx:Q', y='sentiment:Q', color='confidence:Q', tooltip=['sentiment','confidence']
            ).properties(height=300)
            st.altair_chart(c, use_container_width=True)
        except Exception:
            st.write('Install altair for interactive charts (optional).')

        st.write('Rolling snapshot (placeholder)')
        st.line_chart(pd.DataFrame({
            'S_mean': [metrics['S_mean']],
            'V': [metrics['V']]
        }))

    # Footer: quick download
    st.sidebar.markdown('---')
    if st.sidebar.button('Download CSV'):
        csv = df.to_csv(index=False)
        st.sidebar.download_button('Download headlines CSV', data=csv, file_name=f'{sector}_headlines.csv')

    st.sidebar.markdown('Tips:')
    st.sidebar.write('- For better topic grouping: add BERTopic or sentence-transformers to cluster headlines.')
    st.sidebar.write('- Store history (SQLite/Postgres) and compute rolling stats for better normalization.')


if __name__ == '__main__':
    main()
