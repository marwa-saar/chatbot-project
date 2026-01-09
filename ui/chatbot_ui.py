import streamlit as st
import pickle
import faiss
import numpy as np
import ollama
from io import BytesIO
from fpdf import FPDF
from gtts import gTTS
import tempfile

# ----------------------------
# إعدادات المشروع
# ----------------------------
EMBEDDINGS_FILE = "../backend/embeddings.pkl"
FAISS_INDEX_FILE = "../backend/faiss_index.bin"
EMBED_MODEL = "nomic-embed-text"
TOP_K = 3
SUMMARY_ENABLED = True

# ----------------------------
# تحميل FAISS و embeddings
# ----------------------------
with open(EMBEDDINGS_FILE, "rb") as f:
    embeddings_data = pickle.load(f)

faiss_index = faiss.read_index(FAISS_INDEX_FILE)

# ----------------------------
# دوال البحث والتلخيص
# ----------------------------
def search(query):
    resp = ollama.embed(model=EMBED_MODEL, input=query)
    query_vector = np.array(resp["embeddings"][0], dtype=np.float32).reshape(1, -1)
    distances, indices = faiss_index.search(query_vector, TOP_K)
    results = []
    for i in indices[0]:
        chunk = embeddings_data[i]
        results.append(chunk)
    return results

def summarize_text(text):
    if SUMMARY_ENABLED:
        try:
            response = ollama.chat(model="llama3", messages=[{"role": "user", "content": f"Write a 2-3 sentence summary for this text:\n{text}"}])
            return response.get("content","")
        except:
            return ""
    return ""

# ----------------------------
# تحويل النتائج إلى PDF
# ----------------------------
def generate_pdf(results, query):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.multi_cell(0, 10, f"English Chatbot – Grade 12\nQuestion: {query}\n\n", align="C")
    pdf.set_font("Arial", "", 12)
    for idx, r in enumerate(results, 1):
        pdf.multi_cell(0, 8, f"❖ Text {idx} | Source: {r['file']} | chunk {r['chunk_id']}\n{r['text']}\n\n")
    buffer = BytesIO()
    pdf.output(buffer)
    buffer.seek(0)
    return buffer

# ----------------------------
# تحويل النص إلى صوت باستخدام gTTS
# ----------------------------
def text_to_speech(text):
    tts = gTTS(text=text, lang='en')
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        tts.save(f.name)
        return f.name

# ----------------------------
# واجهة Streamlit – نسخة تطبيق تعليمي متكاملة
# ----------------------------
st.set_page_config(page_title="English Chatbot – Grade 12", layout="wide", page_icon="📚")
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>📚 English Chatbot – Grade 12</h1>", unsafe_allow_html=True)
st.info("Note: Answers are limited to textbook content only. Do not rely on this chatbot outside the syllabus.")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    grade = st.selectbox("📖 Choose Grade:", ["Grade 12"])
    term = st.selectbox("📚 Choose Term:", ["Second Term"])
    section = st.radio("Choose Section:", [
        "📘 General Questions",
        "📗 Textbook Activities",
        "📝 Exams / Practice Tests",
        "🔤 Vocabulary & Phrases",
        "✍️ Writing Samples",
        "💡 Tips & Tricks"
    ])

# الأسئلة المقترحة لكل قسم
section_examples = {
    "📘 General Questions": [
        "How do you write a formal letter to a friend about a recent trip?",
        "What is the difference between “will” and “going to” for future plans?",
        "Explain the difference between “affect” and “effect” with examples."
    ],
    "📗 Textbook Activities": [
        "What is the answer to Activity 1 on page 6 in the Workbook?",
        "Summarize the story on page 14 of the Coursebook in 3 sentences.",
        "Complete the exercises on page 22 about reported speech."
    ],
    "📝 Exams / Practice Tests": [
        "Write a formal email to your school principal requesting permission to organize an English Language Club.",
        "Write a short paragraph describing your favorite sport, including reasons why you like it."
    ],
    "🔤 Vocabulary & Phrases": [
        "List 10 new vocabulary words from Unit 3 with their meanings.",
        "Use the following phrases in sentences: 'in spite of', 'as far as I know', 'take part in'."
    ],
    "✍️ Writing Samples": [
        "Write a short descriptive paragraph about your favorite hobby.",
        "Write a diary entry about your last weekend."
    ],
    "💡 Tips & Tricks": [
        "Give tips to answer reading comprehension questions.",
        "How to identify the main idea in a passage."
    ]
}

# عرض الاقتراحات تلقائيًا
st.markdown("### 💡 Suggested Questions for this Section:")
for q in section_examples.get(section, []):
    st.markdown(f"- {q}")

# إدخال السؤال
query = st.text_input(f"✏️ Type your question for {section}:")

if st.button(f"🔍 Search Answer in {section}") and query.strip():
    with st.spinner("Searching for the best results..."):
        top_chunks = search(query)
    if top_chunks:
        st.success(f"Found {len(top_chunks)} results")
        card_colors = ["#e6f2ff", "#e6ffe6", "#fff0e6"]  # alternating colors
        icons = ["📘", "📗", "📙"]
        for i, chunk in enumerate(top_chunks):
            color = card_colors[i % len(card_colors)]
            summary_text = summarize_text(chunk["text"])
            st.markdown(f"""
                <div style='background-color:{color};padding:15px;border-radius:10px;margin-bottom:10px;box-shadow: 2px 2px 5px grey;'>
                <h4>{icons[i]} Text #{i+1} | Source: {chunk['file']} | chunk {chunk['chunk_id']}</h4>
                <p>{chunk['text']}</p>
                <p><b>Quick Summary:</b> {summary_text}</p>
                </div>
            """, unsafe_allow_html=True)

            # تشغيل الصوت مباشرة أسفل كل نص
            audio_file = text_to_speech(chunk["text"])
            audio_bytes = open(audio_file, "rb").read()
            st.audio(audio_bytes, format="audio/mp3")

        # زر تحميل PDF
        pdf_buffer = generate_pdf(top_chunks, query)
        st.download_button(
            label="⬇️ Download PDF",
            data=pdf_buffer,
            file_name="chatbot_answer.pdf",
            mime="application/pdf"
        )
    else:
        st.warning("❌ No suitable texts found for your query.")
