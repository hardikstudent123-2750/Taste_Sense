import nltk
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import re
import nltk
import plotly.express as px
import plotly.graph_objects as go
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk


@st.cache_resource
def download_nltk_data():
    packages = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "wordnet",
        "omw-1.4",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng"
    ]
    for pkg in packages:
        nltk.download(pkg, quiet=True)

download_nltk_data()
@st.cache_resource  # Remove this decorator if using Gradio
def download_nltk_data():
    for pkg in ["stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, quiet=True)

download_nltk_data()

# Page Configuration
st.set_page_config(
    page_title="Culinary Sentiment & Menu Analytics",
    page_icon="🍳",
    layout="wide"
)

# 1. Custom Visual Enhancements (CSS Injection)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,400;0,9..144,600;0,9..144,700;1,9..144,400&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

    /* Type scale and family declarations */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 15px;
        line-height: 1.65;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Fraunces', serif;
        font-weight: 600;
        letter-spacing: -0.01em;
        margin-bottom: 0.75rem;
    }

    .sub-font {
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px !important;
    }

    /* UI Cards container */
    .metric-card-container {
        background-color: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        transition: border 0.3s ease;
    }

    .metric-card-container:hover {
        border: 1px solid rgba(128, 128, 128, 0.4);
    }

    /* Badge pills */
    .food-pill {
        display: inline-block;
        padding: 4px 12px;
        margin: 4px 6px 4px 0;
        background-color: rgba(217, 93, 57, 0.12);
        color: #D95D39;
        border: 1px solid rgba(217, 93, 57, 0.25);
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
    }

    .verdict-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 8px;
        font-weight: 700;
        font-family: 'Fraunces', serif;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 14px;
        margin-bottom: 10px;
    }

    .negation-highlight {
        background-color: rgba(185, 28, 28, 0.15);
        color: #EF4444;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
    }

    /* Inline feedback box */
    .feedback-box {
        background-color: rgba(128, 128, 128, 0.05);
        border-left: 4px solid #D95D39;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        font-style: italic;
        line-height: 1.7;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load NLP artifacts bundle
@st.cache_resource
def load_bundle():
    return joblib.load('restaurant_analytics_bundle.joblib')

try:
    bundle = load_bundle()
    model = bundle['model']
    tfidf = bundle['tfidf']
    selector = bundle['selector']
    food_analytics = bundle['food_analytics']
    culinary_lexicon = bundle['culinary_lexicon']
except Exception as e:
    st.error(f"Error loading models or files: {e}")
    st.stop()

# Ensure nltk datasets
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('stopwords', quiet=True)
lemmatizer = WordNetLemmatizer()
NEGATION_WORDS = {
    'not', 'no', 'nor', 'never', 'neither', 'hardly', 'barely',
    "don't", "didn't", "wasn't", "weren't", "isn't", "aren't",
    "couldn't", "wouldn't", "shouldn't"
}
standard_stopwords = set(stopwords.words('english'))
custom_stopwords = standard_stopwords - NEGATION_WORDS

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text_cleaned = re.sub('[^a-zA-Z]', ' ', text)
    words = text_cleaned.lower().split()
    processed_words = [lemmatizer.lemmatize(word) for word in words if word not in custom_stopwords]
    return " ".join(processed_words)

def extract_food_entities(text):
    if not isinstance(text, str) or text.strip() == "":
         return []
    tokens = word_tokenize(text.lower())
    tagged = nltk.pos_tag(tokens)
    extracted = []
    for i in range(len(tagged)):
        word, tag = tagged[i]
        if word in culinary_lexicon:
            extracted.append(word)
            continue
        if tag in ('NN', 'NNS') and word in culinary_lexicon:
            extracted.append(word)
        elif i > 0 and tagged[i-1][1] == 'JJ' and tag in ('NN', 'NNS'):
            if word in culinary_lexicon:
                extracted.append(word)
    return list(set(extracted))

def predict_sentiment(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    sel = selector.transform(vec)
    pred_class = model.predict(sel)[0]
    try:
        probs = model.predict_proba(sel)[0]
    except Exception:
        try:
            dec = model.decision_function(sel)[0]
            exp_dec = np.exp(dec - np.max(dec))
            probs = exp_dec / np.sum(exp_dec)
        except Exception:
            probs = np.array([0.0, 0.0, 0.0])
            probs[pred_class] = 1.0
    return pred_class, probs

# Title and Header Panel
st.markdown("""
<div style="margin-top: -3rem; padding-bottom: 2rem;">
    <h1 style="font-size: 2.8rem; margin-bottom: 0.2rem;">🍳 Culinary Sentiment & Menu Analytics</h1>
    <p style="font-size: 1.15rem; opacity: 0.8; font-family: 'Plus Jakarta Sans'; font-weight: 300;">
        Unlock customer dining feelings and menu operational intelligence in real time.
    </p>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🎯 Single Review Analyzer", "📈 Food & Menu Analytics", "📂 Batch CSV Review Analyzer"])

# --- TAB 1: SINGLE REVIEW SENTIMENT & NLP X-RAY ---
with tabs[0]:
    st.markdown("### Analyze Sentiment & Extract Menu Items")
    st.markdown("<div style='margin-bottom: 1.2rem;'>Enter a review or select a preset to parse culinary satisfaction scores instantly:</div>", unsafe_allow_html=True)

    # Presets Row
    cols_presets = st.columns(4)
    p_options = [
        ("🍕 Positive Dish", "I absolutely loved the pizza and the service was spectacular!"),
        ("🥩 Negative Service", "The burger was dry, tasteless, and the service was extremely slow."),
        ("⚠️ Negation Trap", "The food was not bad at all, actually had a wonderful evening."),
        ("🔄 Mixed Review", "Service was wonderful, but the pasta was rather bland and plain.")
    ]

    selected_text = ""
    for idx, (label, value) in enumerate(p_options):
        if cols_presets[idx].button(label, use_container_width=True):
            selected_text = value

    user_input = st.text_area("Review Feedback Text:", value=selected_text if selected_text else "", height=110, placeholder="Paste dynamic feedback or thoughts...")

    if st.button("Run Analysis", type="primary") or (selected_text != ""):
        if user_input.strip() != "":
            pred_class, probs = predict_sentiment(user_input)
            foods = extract_food_entities(user_input)

            st.markdown("--- ")
            out_col1, out_col2 = st.columns([5, 4])

            with out_col1:
                st.markdown("#### Sentiment Verdict Banner")
                labels = {0: "Negative Review", 1: "Neutral Feedback", 2: "Positive Experience"}
                colors = {0: "background-color: rgba(185, 28, 28, 0.12); color: #EF4444; border: 1px solid rgba(185, 28, 28, 0.3);",
                          1: "background-color: rgba(202, 138, 4, 0.12); color: #FACC15; border: 1px solid rgba(202, 138, 4, 0.3);",
                          2: "background-color: rgba(45, 106, 79, 0.12); color: #4ADE80; border: 1px solid rgba(45, 106, 79, 0.3);"}

                st.markdown(f"""
                <div class="verdict-badge" style="{colors[pred_class]}">
                    {labels[pred_class]}
                </div>
                """, unsafe_allow_html=True)

                # Custom CSS Proportional Bar Chart
                neg_pct = round(probs[0] * 100, 1)
                neu_pct = round(probs[1] * 100, 1)
                pos_pct = round(probs[2] * 100, 1)

                st.markdown(f"""
                <div style="margin-top: 1rem;">
                    <span style="font-weight: 500; font-size: 14px;">Sentiment Confidence Spectrum:</span>
                    <div style="display: flex; height: 18px; width: 100%; border-radius: 9px; overflow: hidden; margin-top: 6px; margin-bottom: 8px; border: 1px solid rgba(128,128,128,0.2);">
                        <div style="width: {neg_pct}%; background-color: #B91C1C; transition: width 0.4s;" title="Negative {neg_pct}%"></div>
                        <div style="width: {neu_pct}%; background-color: #CA8A04; transition: width 0.4s;" title="Neutral {neu_pct}%"></div>
                        <div style="width: {pos_pct}%; background-color: #2D6A4F; transition: width 0.4s;" title="Positive {pos_pct}%"></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 12px; font-family: 'JetBrains Mono', monospace;">
                        <span style="color: #EF4444;">● Negative: {neg_pct}%</span>
                        <span style="color: #FACC15;">● Neutral: {neu_pct}%</span>
                        <span style="color: #4ADE80;">● Positive: {pos_pct}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Inline Highlighted Container
                highlighted_text = user_input
                for food in foods:
                    highlighted_text = re.sub(
                        rf"\b({food})\b",
                        r"<span style='border-bottom: 2px dashed #D95D39; color: #D95D39; font-weight: 600;'>\1</span>",
                        highlighted_text,
                        flags=re.IGNORECASE
                    )
                for neg_word in NEGATION_WORDS:
                    highlighted_text = re.sub(
                        rf"\b({neg_word})\b",
                        r"<span class='negation-highlight'>\1</span>",
                        highlighted_text,
                        flags=re.IGNORECASE
                    )

                st.markdown(f"""
                <div class="feedback-box">
                    "{highlighted_text}"
                </div>
                """, unsafe_allow_html=True)

            with out_col2:
                st.markdown("#### Extracted Culinary Entities")
                if foods:
                    st.markdown("<div style='margin-bottom: 12px;'>Recognized menu items associated with this review:</div>", unsafe_allow_html=True)
                    pills_html = "".join([f"<span class='food-pill'>{f.title()}</span>" for f in foods])
                    st.markdown(f"<div>{pills_html}</div>", unsafe_allow_html=True)
                else:
                    st.info("No known culinary items recognized in the input text.")

                # Collapsible NLP Under the Hood
                st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
                with st.expander("🕵️ Under the Hood: Cleaned Tokens & Features"):
                    cleaned_t = clean_text(user_input)
                    st.markdown("**Cleaned & Lemmatized Tokens:**")
                    st.code(cleaned_t, language="text")

                    # Display matching n-grams if available
                    matched_ngrams = []
                    words = cleaned_t.split()
                    vocab = tfidf.vocabulary_
                    # 1-grams
                    for w in words:
                        if w in vocab: matched_ngrams.append(w)
                    # 2-grams
                    for i in range(len(words)-1):
                        bi = f"{words[i]} {words[i+1]}"
                        if bi in vocab: matched_ngrams.append(bi)

                    st.markdown("**Matched TF-IDF Features:**")
                    if matched_ngrams:
                        st.markdown(", ".join([f"`{ng}`" for ng in set(matched_ngrams)]))
                    else:
                        st.write("No high-importance vocabulary n-grams matched.")

# --- TAB 2: MENU & DISH ANALYTICS DASHBOARD ---
with tabs[1]:
    st.subheader("Restaurant Menu Performance Analytics")

    if not food_analytics.empty:
        # Ensure we have required columns
        req_cols = ['Food / Dish', 'Total Mentions', 'Positive %', 'Neutral %', 'Negative %', 'Net Approval Score']
        for col in req_cols:
            if col not in food_analytics.columns:
                food_analytics[col] = 0.0

        # KPIs calculations
        total_mentions = int(food_analytics['Total Mentions'].sum())
        most_loved = food_analytics.sort_values(by='Net Approval Score', ascending=False).iloc[0]['Food / Dish']
        most_loved_val = food_analytics.sort_values(by='Net Approval Score', ascending=False).iloc[0]['Net Approval Score']
        most_criticized = food_analytics.sort_values(by='Net Approval Score', ascending=True).iloc[0]['Food / Dish']
        most_criticized_val = food_analytics.sort_values(by='Net Approval Score', ascending=True).iloc[0]['Net Approval Score']

        kpi1, kpi2, kpi3 = st.columns(3)
        with kpi1:
            st.markdown(f"""
            <div class="metric-card-container">
                <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Total Interactions</span>
                <h2 style="font-size: 2.2rem; margin: 0.2rem 0; font-family: 'JetBrains Mono';">{total_mentions}</h2>
                <span style="font-size: 12px; opacity: 0.8;">Culinary item mentions analyzed</span>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""
            <div class="metric-card-container">
                <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Top Rated Dish</span>
                <h2 style="font-size: 2.2rem; margin: 0.2rem 0; color: #4ADE80;">{most_loved.title()}</h2>
                <span style="font-size: 12px; opacity: 0.8;">Approval Score: <b>+{most_loved_val:.1f}</b></span>
            </div>
            """, unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"""
            <div class="metric-card-container">
                <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Requires Improvement</span>
                <h2 style="font-size: 2.2rem; margin: 0.2rem 0; color: #EF4444;">{most_criticized.title()}</h2>
                <span style="font-size: 12px; opacity: 0.8;">Approval Score: <b>{most_criticized_val:.1f}</b></span>
            </div>
            """, unsafe_allow_html=True)

        # Filtering Matrix Controls
        st.markdown("#### Interactive Analytics Filters")
        filt_col1, filt_col2, filt_col3 = st.columns([2, 2, 1])

        with filt_col1:
            search_query = st.text_input("🔍 Find Dish Name:", "").strip().lower()
        with filt_col2:
            segment = st.selectbox(
                "📁 Category Segment:",
                ["All Dishes", "Loved (Net Approval >= 25%)", "Underperforming (Net Approval < 0%)"]
            )
        with filt_col3:
            sort_by = st.selectbox(
                "↕️ Sort Metric:",
                ["Total Mentions", "Net Approval Score", "Positive %", "Negative %"]
            )

        # Filter & Sort Data
        display_df = food_analytics.copy()
        if search_query:
            display_df = display_df[display_df['Food / Dish'].str.contains(search_query)]

        if segment == "Loved (Net Approval >= 25%)":
            display_df = display_df[display_df['Net Approval Score'] >= 25.0]
        elif segment == "Underperforming (Net Approval < 0%)":
            display_df = display_df[display_df['Net Approval Score'] < 0.0]

        ascending_val = False if sort_by != "Negative %" else True
        display_df = display_df.sort_values(by=sort_by, ascending=ascending_val)

        st.markdown("--- ")

        # Dual Interactive Plotly Visuals
        viz_c1, viz_c2 = st.columns(2)

        with viz_c1:
            st.markdown("##### 📊 Sentiment Breakdown Chart")
            top_viz_df = display_df.head(10)

            if not top_viz_df.empty:
                fig_stacked = go.Figure()
                fig_stacked.add_trace(go.Bar(
                    y=top_viz_df['Food / Dish'],
                    x=top_viz_df['Positive %'],
                    name='Positive',
                    orientation='h',
                    marker=dict(color='#2D6A4F')
                ))
                fig_stacked.add_trace(go.Bar(
                    y=top_viz_df['Food / Dish'],
                    x=top_viz_df['Neutral %'],
                    name='Neutral',
                    orientation='h',
                    marker=dict(color='#CA8A04')
                ))
                fig_stacked.add_trace(go.Bar(
                    y=top_viz_df['Food / Dish'],
                    x=top_viz_df['Negative %'],
                    name='Negative',
                    orientation='h',
                    marker=dict(color='#B91C1C')
                ))

                fig_stacked.update_layout(
                    barmode='stack',
                    height=350,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#888888', family='Plus Jakarta Sans'),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                fig_stacked.update_yaxes(categoryorder='total ascending')
                st.plotly_chart(fig_stacked, use_container_width=True)
            else:
                st.warning("No visual data matches current query limits.")

        with viz_c2:
            st.markdown("##### 📍 Menu Engineering Grid")
            if not display_df.empty:
                fig_scat = px.scatter(
                    display_df,
                    x='Total Mentions',
                    y='Net Approval Score',
                    text='Food / Dish',
                    hover_name='Food / Dish',
                    color='Net Approval Score',
                    color_continuous_scale='RdYlGn'
                )
                fig_scat.update_traces(textposition='top center', marker=dict(size=12, line=dict(width=1, color='DarkSlateGrey')))
                fig_scat.update_layout(
                    height=350,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#888888', family='Plus Jakarta Sans')
                )
                st.plotly_chart(fig_scat, use_container_width=True)
            else:
                st.warning("No scatter plot records matched selected criteria.")

        # Rich Formatted Table
        st.markdown("##### Formatted Dish Leaderboard")
        st.dataframe(
            display_df,
            column_config={
                "Food / Dish": st.column_config.TextColumn("Dish Name", width="medium"),
                "Total Mentions": st.column_config.NumberColumn("Mentions", format="%d"),
                "Positive %": st.column_config.NumberColumn("Positive %", format="%.1f%%"),
                "Neutral %": st.column_config.NumberColumn("Neutral %", format="%.1f%%"),
                "Negative %": st.column_config.NumberColumn("Negative %", format="%.1f%%"),
                "Net Approval Score": st.column_config.ProgressColumn("Net Approval Score", min_value=-100.0, max_value=100.0, format="%.1f")
            },
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Food analytics file is empty. Make sure you execute the preceding cells in your notebook to aggregate food items.")

# --- TAB 3: BATCH CSV TRIAGE ---
with tabs[2]:
    st.subheader("Batch Reviews Pipeline & Processing")
    st.write("Drag-and-drop or select sample lists to instantly batch classify and mine metrics:")

    # Generate quick mockup template
    demo_reviews_list = [
        "The pasta was absolutely delectable, will come back again!",
        "Extremely unhappy with the dry burger, very cold too!",
        "Service was slow but pizza was acceptable.",
        "Beer was great but the steak was extremely raw.",
        "Not a good place to buy paneer or drink wine."
    ]
    mockup_df = pd.DataFrame({'review_text': demo_reviews_list})

    uploaded_file = st.file_uploader("📁 Select CSV File:", type=['csv'])

    # Demo testing block
    use_demo = st.button("🧪 Load Demo Sample Batch")

    if (uploaded_file is not None) or use_demo:
        df_uploaded = pd.read_csv(uploaded_file) if uploaded_file is not None else mockup_df.copy()

        # Dynamically auto-resolve text column name
        text_col = st.selectbox(
            "Choose review text column:",
            df_uploaded.columns,
            index=0 if 'review_text' in df_uploaded.columns else 0
        )

        if st.button("Run Batch Parser Process", type="primary"):
            with st.spinner("Classifying and parsing database rows..."):
                sentiments = []
                conf_scores = []
                extracted_dishes = []

                for idx, row in df_uploaded.iterrows():
                    txt = str(row[text_col])
                    cl, pr = predict_sentiment(txt)
                    dishes = extract_food_entities(txt)

                    sentiment_label = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}[cl]
                    sentiments.append(sentiment_label)
                    conf_scores.append(round(pr[cl]*100, 1))
                    extracted_dishes.append(", ".join(dishes) if dishes else "None")

                df_uploaded['Predicted Sentiment'] = sentiments
                df_uploaded['Confidence %'] = conf_scores
                df_uploaded['Extracted Dishes'] = extracted_dishes

                # Batch Stats Cards Row
                total_rows = len(df_uploaded)
                pos_pct = (df_uploaded['Predicted Sentiment'] == 'Positive').sum() / total_rows * 100
                neg_pct = (df_uploaded['Predicted Sentiment'] == 'Negative').sum() / total_rows * 100

                stat_col1, stat_col2, stat_col3 = st.columns(3)
                with stat_col1:
                    st.markdown(f"""
                    <div class="metric-card-container">
                        <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Total Analyzed</span>
                        <h2 style="font-size: 2.2rem; margin: 0.2rem 0;">{total_rows} Rows</h2>
                    </div>
                    """, unsafe_allow_html=True)
                with stat_col2:
                    st.markdown(f"""
                    <div class="metric-card-container">
                        <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Positive Experience Rate</span>
                        <h2 style="font-size: 2.2rem; margin: 0.2rem 0; color: #4ADE80;">{pos_pct:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                with stat_col3:
                    st.markdown(f"""
                    <div class="metric-card-container">
                        <span style="font-size: 13px; text-transform: uppercase; font-weight:600; opacity: 0.7;">Negative Complaint Rate</span>
                        <h2 style="font-size: 2.2rem; margin: 0.2rem 0; color: #EF4444;">{neg_pct:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)

                # Display parsed report
                st.markdown("##### Parsed Report Result Overview")
                st.dataframe(df_uploaded, use_container_width=True)

                # Download Report
                csv_data = df_uploaded.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Full Analysis Report",
                    data=csv_data,
                    file_name="classified_restaurant_reviews.csv",
                    mime="text/csv",
                    use_container_width=True
                )
