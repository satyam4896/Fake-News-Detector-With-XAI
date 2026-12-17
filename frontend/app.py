import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# =============================================================
# CONFIG
# =============================================================
API_URL = os.getenv("API_URL", "http://localhost:8000/api/analyze")

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================
# SIDEBAR
# =============================================================
with st.sidebar:
    st.title("⚙️ Settings")
    use_bert = st.toggle("Use RoBERTa model", value=True)
    st.caption("RoBERTa = more accurate. Baseline = faster.")

    st.markdown("---")
    st.markdown("### 📋 Examples")

    examples = {
        "🔴 Clickbait fake": "SHOCKING: Scientists REFUSE to tell you this secret cure Big Pharma is hiding from the public!!!",
        "🔴 Conspiracy":     "EXCLUSIVE: Anonymous insiders confirm government is using 5G to control population. Share before deleted!",
        "🟢 Real report":    "The Federal Reserve raised interest rates by 0.25% on Wednesday, citing persistent inflation. The decision was unanimous.",
        "🟢 Science news":   "Researchers at Stanford published findings in Nature showing immunotherapy reduced tumor size in 60% of trial participants over 18 months."
    }

    for label, text in examples.items():
        if st.button(label, use_container_width=True):
            st.session_state["input_text"] = text

    st.markdown("---")
    st.markdown("### 🧠 Model Info")
    st.info("**RoBERTa** fine-tuned on LIAR dataset with metadata enrichment (speaker, party, subject, context)")

    # Health check
    try:
        health = requests.get("http://localhost:8000/api/health", timeout=2).json()
        st.success(f"API: {health['status']} | RoBERTa: {health['roberta']}")
    except:
        st.warning("API not reachable")

# =============================================================
# MAIN
# =============================================================
st.title("🔍 Fake News Detector")
st.caption("Powered by RoBERTa + Attention Visualization + Gradient XAI + LIME")
st.warning("Research prototype: estimates textual patterns, not verified facts. Missing speaker/context metadata is marked unknown.")

# Input
text = st.text_area(
    "Paste your news article or headline:",
    value=st.session_state.get("input_text", ""),
    height=160,
    max_chars=5000,
    placeholder="Paste any news headline or article here..."
)

col_count, col_btn1, col_btn2 = st.columns([3, 1, 1])
with col_count:
    st.caption(f"{len(text)} / 5000 characters")
with col_btn1:
    analyze_btn = st.button("🔎 Analyze", type="primary", use_container_width=True)
with col_btn2:
    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state["input_text"] = ""
        st.rerun()

# =============================================================
# ANALYSIS
# =============================================================
if analyze_btn:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing with RoBERTa..."):
            try:
                res = requests.post(
                    API_URL,
                    json={"text": text, "use_bert": use_bert},
                    timeout=120
                )
                res.raise_for_status()
                data = res.json()
            except requests.exceptions.Timeout:
                st.error("Request timed out. Model may still be loading — try again in 10 seconds.")
                st.stop()
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        # -------------------------------------------------------
        # VERDICT BANNER
        # -------------------------------------------------------
        verdict    = data.get("verdict", "UNKNOWN")
        label      = data.get("label", "UNKNOWN")
        fake_prob  = data.get("fake_prob", 0)
        real_prob  = data.get("real_prob", 0)
        confidence = data.get("confidence", 0)
        model_used = data.get("model_used", "Unknown")

        verdict_config = {
            "LIKELY FAKE":          ("🚨", "#ff4b4b", "#2d0000"),
            "POSSIBLY MISLEADING":  ("⚠️", "#ffa500", "#2d1a00"),
            "LIKELY REAL":          ("✅", "#00c853", "#002d0e"),
        }
        icon, color, bg = verdict_config.get(verdict, ("❓", "#888", "#111"))

        st.markdown(f"""
        <div style="
            background: {bg};
            border: 2px solid {color};
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            margin: 1rem 0;
            display: flex;
            align-items: center;
            gap: 1rem;
        ">
            <span style="font-size: 2.5rem;">{icon}</span>
            <div>
                <div style="color: {color}; font-size: 1.6rem; font-weight: 700;">{verdict}</div>
                <div style="color: #aaa; font-size: 0.85rem; margin-top: 4px;">
                    Fake: {fake_prob}% | Real: {real_prob}% | Confidence: {confidence}% | Model: {model_used}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # -------------------------------------------------------
        # CONFIDENCE BARS
        # -------------------------------------------------------
        st.subheader("📊 Confidence Breakdown")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Fake Probability", f"{fake_prob}%")
            st.progress(int(fake_prob) / 100)

        with col2:
            st.metric("Real Probability", f"{real_prob}%")
            st.progress(int(real_prob) / 100)

        with col3:
            st.metric("Model Confidence", f"{confidence}%")
            st.progress(int(confidence) / 100)

        st.markdown("---")

        # -------------------------------------------------------
        # ATTENTION HEATMAP
        # -------------------------------------------------------
        tokens = data.get("tokens", [])
        if tokens:
            st.subheader("🎨 Attention Heatmap (RoBERTa)")
            st.caption("Color intensity = how much RoBERTa attended to each word when making its decision.")

            words  = [t["token"] for t in tokens]
            scores = [t["normalized_score"] for t in tokens]

            fig, ax = plt.subplots(figsize=(max(12, len(words) * 0.5), 2.5))
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#0e1117")

            cmap = plt.cm.YlOrRd
            x    = 0.0

            for word, score in zip(words, scores):
                color     = cmap(score)
                txt_color = "black" if score < 0.7 else "white"
                ax.text(
                    x, 0.5, word,
                    ha="left", va="center",
                    fontsize=10,
                    color=txt_color,
                    bbox=dict(
                        boxstyle="round,pad=0.35",
                        facecolor=color,
                        alpha=0.9,
                        edgecolor="none"
                    )
                )
                x += len(word) * 0.13 + 0.3

            ax.set_xlim(0, x)
            ax.set_ylim(0, 1)
            ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            low_p  = mpatches.Patch(color=cmap(0.1), label="Low attention")
            med_p  = mpatches.Patch(color=cmap(0.5), label="Medium attention")
            high_p = mpatches.Patch(color=cmap(0.9), label="High attention")
            st.caption("🟡 Low attention &nbsp;&nbsp; 🟠 Medium &nbsp;&nbsp; 🔴 High attention", unsafe_allow_html=True)

        st.markdown("---")

        # -------------------------------------------------------
        # TWO COLUMN — Gradient XAI + LIME
        # -------------------------------------------------------
        col_left, col_right = st.columns(2)

        # Gradient word importance
        with col_left:
            gradient_words = data.get("gradient_words", [])
            if gradient_words:
                st.subheader("🧠 Gradient Word Importance (RoBERTa)")
                st.caption("Which words pushed RoBERTa toward FAKE vs REAL.")

                gdf    = pd.DataFrame(gradient_words).sort_values("impact", ascending=True)
                colors = ["#ff4b4b" if v > 0 else "#00c853" for v in gdf["impact"]]

                fig2, ax2 = plt.subplots(figsize=(6, max(4, len(gdf) * 0.45)))
                fig2.patch.set_facecolor("#0e1117")
                ax2.set_facecolor("#0e1117")
                ax2.tick_params(colors="white")
                ax2.xaxis.label.set_color("white")
                ax2.title.set_color("white")

                ax2.barh(gdf["word"], gdf["impact"], color=colors)
                ax2.axvline(0, color="#555", linewidth=0.8, linestyle="--")
                ax2.set_xlabel("Impact score", color="white")
                ax2.set_title("← Real  |  Fake →", color="white")
                for spine in ax2.spines.values():
                    spine.set_edgecolor("#333")

                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()
            else:
                st.info("Gradient explanation not available.")

        # LIME
        with col_right:
            lime_words = data.get("lime", [])
            if lime_words:
                st.subheader("🔬 LIME Explanation (TF-IDF baseline)")
                st.caption("Local explanation — word importance for this specific prediction.")

                ldf    = pd.DataFrame(lime_words).sort_values("impact", ascending=True)
                colors = ["#ff4b4b" if v > 0 else "#00c853" for v in ldf["impact"]]

                fig3, ax3 = plt.subplots(figsize=(6, max(4, len(ldf) * 0.45)))
                fig3.patch.set_facecolor("#0e1117")
                ax3.set_facecolor("#0e1117")
                ax3.tick_params(colors="white")
                ax3.xaxis.label.set_color("white")
                ax3.title.set_color("white")

                ax3.barh(ldf["word"], ldf["impact"], color=colors)
                ax3.axvline(0, color="#555", linewidth=0.8, linestyle="--")
                ax3.set_xlabel("LIME weight", color="white")
                ax3.set_title("← Real  |  Fake →", color="white")
                for spine in ax3.spines.values():
                    spine.set_edgecolor("#333")

                plt.tight_layout()
                st.pyplot(fig3)
                plt.close()
            else:
                st.info("LIME explanation not available.")

        st.markdown("---")

        # -------------------------------------------------------
        # KEYWORD ANALYSIS
        # -------------------------------------------------------
        keywords = data.get("keywords", {})
        suspicious = keywords.get("suspicious", [])
        credible   = keywords.get("credible", [])

        st.subheader("🏷️ Keyword Analysis")
        k_col1, k_col2 = st.columns(2)

        with k_col1:
            st.markdown("**🔴 Suspicious keywords found:**")
            if suspicious:
                st.markdown(" ".join([
                    f'<span style="background:#2d0000;color:#ff4b4b;padding:3px 10px;border-radius:20px;margin:3px;display:inline-block;font-size:0.85rem;">{w}</span>'
                    for w in suspicious
                ]), unsafe_allow_html=True)
            else:
                st.success("No suspicious keywords detected")

        with k_col2:
            st.markdown("**🟢 Credibility signals found:**")
            if credible:
                st.markdown(" ".join([
                    f'<span style="background:#002d0e;color:#00c853;padding:3px 10px;border-radius:20px;margin:3px;display:inline-block;font-size:0.85rem;">{w}</span>'
                    for w in credible
                ]), unsafe_allow_html=True)
            else:
                st.info("No credibility signals detected")

        st.markdown("---")
        st.success(f"✓ Analysis complete using {model_used}")