import streamlit as st
import requests

st.set_page_config(page_title="CardioAI", page_icon="🫀")
st.title("CardioAI")
st.caption("Assistant cardiovasculaire académique — information médicale sourcée et classification expérimentale")
st.warning("Prototype pédagogique : aucun diagnostic, aucune donnée personnelle de santé.")
st.header("1. Assistant documentaire (RAG)")
question = st.text_input("Votre question générale sur les maladies cardiovasculaires")
if st.button("Poser la question"):
    if question.strip():
        try:
            response = requests.post("http://127.0.0.1:8000/chat/ask", json={"question": question}, timeout=10)
            if response.status_code == 501:
                st.info("Module RAG en cours de développement.")
            else:
                st.json(response.json())
        except requests.RequestException:
            st.error("Démarrez d'abord l'API FastAPI.")
st.header("2. Analyse ML (extension)")
st.info("À réaliser après préparation des données et validation pédagogique.")
