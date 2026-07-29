import streamlit as st
import pandas as pd
import plotly.express as px
from utils.sentiment import analyze

st.set_page_config(page_title="Sentiment Analyzer Pro",page_icon="🤖",layout="wide")

st.markdown("""
<style>
.main{padding-top:1rem}
.block-container{max-width:1000px}
</style>
""",unsafe_allow_html=True)

st.title("🤖 Sentiment Analyzer Pro")
tab1,tab2=st.tabs(["Single Text","CSV Analysis"])

with tab1:
    txt=st.text_area("Enter text")
    if st.button("Analyze"):
        if txt.strip():
            r=analyze(txt)
            st.success(f"{r['emoji']} {r['label']}")
            st.metric("Confidence",f"{r['score']*100:.2f}%")
            st.progress(r["score"])
            fig=px.bar(x=["Confidence"],y=[r["score"]*100],text=[f"{r['score']*100:.1f}%"])
            st.plotly_chart(fig,use_container_width=True)

with tab2:
    up=st.file_uploader("Upload CSV with a column named text",type="csv")
    if up:
        df=pd.read_csv(up)
        if "text" not in df.columns:
            st.error("CSV must contain a 'text' column.")
        else:
            labels=[];scores=[]
            for t in df["text"].astype(str):
                r=analyze(t)
                labels.append(r["label"]);scores.append(round(r["score"],4))
            df["Sentiment"]=labels
            df["Confidence"]=scores
            st.dataframe(df,use_container_width=True)
            st.plotly_chart(px.pie(df,names="Sentiment",title="Sentiment Distribution"),use_container_width=True)
            st.download_button("Download Results",df.to_csv(index=False),"results.csv","text/csv")
