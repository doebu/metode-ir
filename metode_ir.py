import os
import re
import math
import numpy as np
import pandas as pd
import nltk
import streamlit as st
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text: str) -> list:
    start = text.find("*** START")
    end = text.find("*** END")
    if start != -1 and end != -1:
        text = text[start:end]
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words]
    return tokens

def ambil_angka(nama_file):
    angka = re.search(r'\d+', nama_file)
    return int(angka.group()) if angka else 0


@st.cache_data(show_spinner="Membaca dokumen...")
def load_documents(folder: str) -> dict:
    docs = {}
    if not os.path.isdir(folder):
        return docs
    for fname in sorted(os.listdir(folder), key=ambil_angka):
        if fname.endswith(".txt"):
            path = os.path.join(folder, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs[fname] = preprocess_text(f.read())
    return docs


def preprocess_query(query: str) -> list:
    query = query.lower()
    query = re.sub(r'[^a-z\s]', '', query)
    tokens = query.split()
    seen = set()
    result = []
    for token in tokens:
        if token in stop_words:
            continue
        stemmed = stemmer.stem(token)
        if stemmed not in seen:
            seen.add(stemmed)
            result.append(stemmed)
    return result


def build_tf_raw(documents: dict) -> pd.DataFrame:
    all_terms = sorted(set().union(*documents.values()))
    doc_names = list(documents.keys())

    rows = {}
    for term in all_terms:
        row = {}
        for doc in doc_names:
            tokens = documents[doc]
            total = len(tokens)
            count = tokens.count(term)
            row[doc] = round(count / total, 6) if total > 0 else 0
        rows[term] = row
    return pd.DataFrame(rows).T

def build_idf_raw(documents: dict) -> dict:
    all_terms = sorted(set().union(*documents.values()))
    N = len(documents)

    idf = {}
    for term in all_terms:
        df_val = sum(1 for tokens in documents.values() if term in tokens)
        idf[term] = round(math.log10(N / df_val), 6) if df_val > 0 else 0
    return idf


@st.cache_data(show_spinner="Menghitung Fuzzy Set...")
def build_fuzzy_membership(documents: dict) -> pd.DataFrame:
    tf_df = build_tf_raw(documents)
    idf = build_idf_raw(documents)
 
    tfidf_matrix = tf_df.copy()
    for term in tfidf_matrix.index:
        tfidf_matrix.loc[term] = tfidf_matrix.loc[term] * idf.get(term, 0)
 
    fuzzy_df = tfidf_matrix.copy()
    for col in fuzzy_df.columns:
        max_val = fuzzy_df[col].max()
        if max_val > 0:
            fuzzy_df[col] = (fuzzy_df[col] / max_val).round(4)
 
    return fuzzy_df

def fuzzy_query(query_terms: list, documents: dict, fuzzy_df: pd.DataFrame):
    idf = build_idf_raw(documents)
    tf_df = build_tf_raw(documents)
    N = len(documents)
 
    step_rows = []
    for term in query_terms:
        row = {"Term": term}
        if term in fuzzy_df.index:
            for doc in fuzzy_df.columns:
                row[doc] = fuzzy_df.loc[term, doc]
        else:
            for doc in fuzzy_df.columns:
                row[doc] = 0.0
        step_rows.append(row)
 
    membership_q = pd.DataFrame(step_rows).set_index("Term")

    union_scores = membership_q.max(axis=0)
 
    return membership_q, union_scores


@st.cache_data(show_spinner="Menghitung Generalized Vector Space Model...")
def build_gvsm_matrix(documents: dict):
    tf_df = build_tf_raw(documents)
    idf = build_idf_raw(documents)
    all_terms = list(tf_df.index)
    N = len(documents)
 
    tfidf_matrix = tf_df.copy()
    for term in tfidf_matrix.index:
        tfidf_matrix.loc[term] = tfidf_matrix.loc[term] * idf.get(term, 0)
 
    n_terms = len(all_terms)
    corr_matrix = np.zeros((n_terms, n_terms))
    doc_names = list(documents.keys())
 
    for i, ti in enumerate(all_terms):
        for j, tj in enumerate(all_terms):
            if i == j:
                corr_matrix[i][j] = 1.0
            else:
                co_occur = sum(
                    1 for doc in doc_names
                    if ti in documents[doc] and tj in documents[doc]
                )
                df_i = sum(1 for doc in doc_names if ti in documents[doc])
                df_j = sum(1 for doc in doc_names if tj in documents[doc])
                denom = math.sqrt(df_i * df_j) if df_i * df_j > 0 else 0
                corr_matrix[i][j] = round(co_occur / denom, 4) if denom > 0 else 0
 
    corr_df = pd.DataFrame(corr_matrix, index=all_terms, columns=all_terms)
    return tfidf_matrix, corr_df, idf

def gvsm_query(query_terms: list, documents: dict, tfidf_matrix: pd.DataFrame, corr_df: pd.DataFrame, idf: dict):
    all_terms = list(tfidf_matrix.index)
    doc_names = list(tfidf_matrix.columns)
 
    q_vec = np.array([
        idf.get(t, 0) if t in query_terms else 0.0
        for t in all_terms
    ])
 
    query_corr_rows = {}
    for term in query_terms:
        if term in corr_df.index:
            query_corr_rows[term] = corr_df.loc[term]
        else:
            query_corr_rows[term] = pd.Series(0, index=all_terms)
 
    scores = {}
    for doc in doc_names:
        d_vec = tfidf_matrix[doc].values
        # GVSM: q^T * C * d
        Cd = corr_df.values @ d_vec
        num = np.dot(q_vec, Cd)
        denom = (np.linalg.norm(q_vec) * np.linalg.norm(d_vec))
        scores[doc] = round(num / denom, 4) if denom > 0 else 0.0
 
    tf_q_rows = {}
    for term in query_terms:
        if term in tfidf_matrix.index:
            tf_q_rows[term] = tfidf_matrix.loc[term]
        else:
            tf_q_rows[term] = pd.Series(0.0, index=doc_names)
    tfidf_q = pd.DataFrame(tf_q_rows).T
 
    query_corr_df = pd.DataFrame(query_corr_rows).T.reindex(columns=all_terms).fillna(0)
 
    return tfidf_q, query_corr_df, pd.Series(scores).sort_values(ascending=False)


@st.cache_data(show_spinner="Menghitung LSI / SVD...")
def build_lsi(documents: dict, k: int = None):
    tf_df = build_tf_raw(documents)
    idf = build_idf_raw(documents)
 
    tfidf_matrix = tf_df.copy()
    for term in tfidf_matrix.index:
        tfidf_matrix.loc[term] = tfidf_matrix.loc[term] * idf.get(term, 0)

    A = tfidf_matrix.values
    n_docs = A.shape[1]
 
    if k is None:
        k = max(1, min(n_docs - 1, 3))
    k = min(k, min(A.shape) - 1)
    k = max(k, 1)
 
    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)

    U_k = U[:, :k]
    sigma_k = sigma[:k]
    Vt_k = Vt[:k, :]
    Sigma_k = np.diag(sigma_k)
 
    all_terms = list(tfidf_matrix.index)
    doc_names = list(tfidf_matrix.columns)
 
    U_df = pd.DataFrame(U_k, index=all_terms, columns=[f"Konsep-{i+1}" for i in range(k)])
    sigma_df = pd.DataFrame(
        Sigma_k,
        index=[f"Konsep-{i+1}" for i in range(k)],
        columns=[f"Konsep-{i+1}" for i in range(k)]
    )
    Vt_df = pd.DataFrame(Vt_k, index=[f"Konsep-{i+1}" for i in range(k)], columns=doc_names)
 
    return tfidf_matrix, U_df, sigma_df, Vt_df, sigma_k, k, idf

def lsi_query(query_terms: list, U_df: pd.DataFrame, sigma_k: np.ndarray, Vt_df: pd.DataFrame, idf: dict, tfidf_matrix: pd.DataFrame):
    all_terms = list(tfidf_matrix.index)
    doc_names = list(tfidf_matrix.columns)
    k = len(sigma_k)

    q_vec = np.array([idf.get(t, 0) if t in query_terms else 0.0 for t in all_terms])

    sigma_inv = np.diag(1.0 / sigma_k)
    q_k = q_vec @ U_df.values @ sigma_inv

    scores = {}
    doc_vecs = Vt_df.values.T

    for i, doc in enumerate(doc_names):
        d_k = doc_vecs[i]
        num = np.dot(q_k, d_k)
        denom = np.linalg.norm(q_k) * np.linalg.norm(d_k)
        scores[doc] = round(num / denom, 4) if denom > 0 else 0.0
 
    query_latent_df = pd.DataFrame(
        q_k.reshape(1, -1),
        index=["Query"],
        columns=[f"Konsep-{i+1}" for i in range(k)]
    ).round(4)
 
    return query_latent_df, pd.Series(scores).sort_values(ascending=False)


st.set_page_config(
    page_title="IR Lanjutan – Fuzzy | GVSM | LSI",
    page_icon="🔬",
    layout="wide"
)
 
st.title("🔬 Advanced Information Retrieval System")
st.caption("Fuzzy Set Retrieval · Generalized Vector Space Model · Latent Semantic Indexing")
 
with st.sidebar:
    st.header("⚙️ Pengaturan")
    folder_path = st.text_input("Folder dokumen", value="documents")
    st.markdown("---")
    st.markdown(
        "**Cara penggunaan:**\n"
        "- Masukkan query di kolom yang tersedia\n"
        "- Pilih metode yang ingin digunakan\n"
        "- Klik **Jalankan Query**\n\n"
        "**Metode tersedia:**\n"
        "- 🌀 **Fuzzy** – Membership function berbasis TF-IDF ternormalisasi\n"
        "- 🔷 **GVSM** – Term correlation + cosine similarity\n"
        "- 🧬 **LSI** – SVD / reduksi dimensi ke latent space\n\n"
        "**Catatan:**\n"
        "- Stopword otomatis dibuang\n"
        "- Setiap kata di-stem (Porter Stemmer)"
    )

documents = load_documents(folder_path)
 
if not documents:
    st.warning(f"Folder '{folder_path}' tidak ditemukan atau tidak berisi file .txt.")
    st.stop()
 
st.success(f"✅ {len(documents)} dokumen berhasil dimuat.")

fuzzy_df = build_fuzzy_membership(documents)
tfidf_matrix_gvsm, corr_df, idf_gvsm = build_gvsm_matrix(documents)

n_docs = len(documents)
max_k = max(1, min(n_docs - 1, 10))
k_val = st.sidebar.slider(
    "Jumlah Konsep Laten (k) untuk LSI",
    min_value=1, max_value=max_k, value=min(3, max_k),
    help="Semakin kecil k, semakin besar reduksi dimensi. Biasanya k=2~5."
)
tfidf_matrix_lsi, U_df, sigma_df, Vt_df, sigma_k, k_used, idf_lsi = build_lsi(documents, k=k_val)

st.subheader("🔎 Masukkan Query")
col1, col2 = st.columns([3, 1])
with col1:
    query_input = st.text_input(
        "Contoh: 'love war music life'",
        label_visibility="collapsed",
        placeholder="Ketik query di sini... (pisahkan kata dengan spasi)"
    )
with col2:
    method = st.selectbox(
        "Pilih Metode",
        options=["🌀 Fuzzy", "🔷 GVSM", "🧬 LSI"],
        label_visibility="collapsed"
    )
 
run_btn = st.button("▶ Jalankan Query", type="primary", use_container_width=False)

if run_btn and query_input:
    query_terms = preprocess_query(query_input)
 
    if not query_terms:
        st.warning("Semua kata dalam query adalah stopword atau kosong. Coba dengan kata lain.")
    else:
        st.info(
            f"**Term setelah preprocessing** (lowercase → hapus stopword → stem):\n\n"
            f"`{'`, `'.join(query_terms)}`"
        )

        if method == "🌀 Fuzzy":
            st.markdown("## 🌀 Fuzzy Set Retrieval")
 
            membership_q, union_scores = fuzzy_query(query_terms, documents, fuzzy_df)
 
            with st.expander("📐 Perhitungan Step-by-Step Fuzzy"):
                st.subheader("Konsep Dasar Fuzzy Set Retrieval")
                st.markdown("""
Dalam model **Fuzzy Set Retrieval**, setiap term memiliki *derajat keanggotaan* (membership degree)
terhadap setiap dokumen. Nilai ini berada di rentang **[0, 1]**, di mana:
- **1** = term sangat relevan / representatif untuk dokumen tersebut
- **0** = term tidak muncul atau tidak relevan
 
**Pipeline:**
1. Hitung TF-IDF untuk setiap (term, dokumen)
2. Normalisasi TF-IDF ke [0,1] per dokumen → **Fuzzy Membership μ(t,d)**
3. Untuk query, ambil nilai μ setiap term query di setiap dokumen
4. Hitung **Fuzzy Union** (nilai max) antar term query per dokumen → skor relevansi
""")
                st.latex(r"\mu(t, d) = \frac{TF\text{-}IDF(t,d)}{\max_{t'} TF\text{-}IDF(t',d)}")
                st.latex(r"\text{Score}(q, d) = \max_{t \in q}\; \mu(t, d)")
 
                st.markdown("---")
                st.subheader("📌 Step 1 – Fuzzy Membership μ(t,d) untuk Term Query")
                st.caption("Nilai membership tiap term query di setiap dokumen (dari tabel Fuzzy global).")
                st.dataframe(membership_q.round(4), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 2 – Fuzzy Union (max per dokumen)")
                st.caption("Skor relevansi = nilai μ tertinggi dari semua term query untuk setiap dokumen.")
                union_df = pd.DataFrame(union_scores, columns=["Skor Fuzzy Union"]).rename_axis("Dokumen")
                st.dataframe(union_df.round(4), use_container_width=True)
 
            st.subheader("🏆 Ranking Dokumen (Fuzzy)")
            ranking = union_scores.sort_values(ascending=False).reset_index()
            ranking.columns = ["Dokumen", "Skor Fuzzy"]
            ranking.index += 1
            ranking.index.name = "Rank"
            st.dataframe(ranking.round(4), use_container_width=True)
            top = union_scores.idxmax()
            if union_scores[top] > 0:
                st.success(f"🥇 Dokumen paling relevan: **{top}** (skor: {round(union_scores[top], 4)})")
            else:
                st.info("Tidak ada dokumen yang mengandung term-term query ini.")


        elif method == "🔷 GVSM":
            st.markdown("## 🔷 Generalized Vector Space Model")
 
            tfidf_q, query_corr, scores_gvsm = gvsm_query(
                query_terms, documents, tfidf_matrix_gvsm, corr_df, idf_gvsm
            )
 
            with st.expander("📐 Perhitungan Step-by-Step GVSM"):
                st.subheader("Konsep Dasar GVSM")
                st.markdown("""
**GVSM** memperluas Vector Space Model klasik dengan mempertimbangkan **korelasi antar term**,
bukan hanya kemunculan term secara independen.
 
**Pipeline:**
1. Bangun matriks korelasi antar term **C[i,j]** = co-occurrence ternormalisasi
2. Representasikan dokumen dan query sebagai vektor TF-IDF
3. Hitung similarity dengan formula GVSM (mempertimbangkan matrix C)
""")
                st.latex(r"C[i,j] = \frac{\text{co-occur}(t_i, t_j)}{\sqrt{DF(t_i) \times DF(t_j)}}")
                st.latex(r"\text{Sim}(q, d) = \frac{\vec{q}^{\,T} \cdot C \cdot \vec{d}}{\|\vec{q}_C\| \cdot \|\vec{d}\|}")
 
                st.markdown("---")
                st.subheader("📌 Step 1 – TF-IDF Term Query di Setiap Dokumen")
                st.caption("Bobot TF-IDF setiap term query terhadap seluruh dokumen corpus.")
                st.dataframe(tfidf_q.round(4), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 2 – Korelasi Term Query dengan Semua Term (Baris C)")
                st.caption(
                    "Nilai baris matriks korelasi C untuk term-term query. "
                    "Nilai mendekati 1 = kedua term sering muncul bersama."
                )
                display_corr = query_corr[query_terms] if all(t in query_corr.columns for t in query_terms) else query_corr
                st.dataframe(display_corr.round(4), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 3 – Skor GVSM per Dokumen")
                st.caption("Cosine similarity menggunakan matriks korelasi C.")
                scores_df = pd.DataFrame(scores_gvsm, columns=["Skor GVSM"]).rename_axis("Dokumen")
                st.dataframe(scores_df.round(4), use_container_width=True)
 
            st.subheader("🏆 Ranking Dokumen (GVSM)")
            ranking = scores_gvsm.reset_index()
            ranking.columns = ["Dokumen", "Skor GVSM"]
            ranking.index += 1
            ranking.index.name = "Rank"
            st.dataframe(ranking.round(4), use_container_width=True)
            top = scores_gvsm.idxmax()
            if scores_gvsm[top] > 0:
                st.success(f"🥇 Dokumen paling relevan: **{top}** (skor: {round(scores_gvsm[top], 4)})")
            else:
                st.info("Tidak ada dokumen yang cukup relevan dengan query ini.")

        
        elif method == "🧬 LSI":
            st.markdown(f"## 🧬 Latent Semantic Indexing (k = {k_used})")
 
            query_latent_df, scores_lsi = lsi_query(
                query_terms, U_df, sigma_k, Vt_df, idf_lsi, tfidf_matrix_lsi
            )
 
            with st.expander("📐 Perhitungan Step-by-Step LSI"):
                st.subheader("Konsep Dasar LSI")
                st.markdown(f"""
**LSI** (Latent Semantic Indexing) menggunakan **Singular Value Decomposition (SVD)**
untuk menemukan struktur semantik tersembunyi (*latent*) di dalam corpus.
 
**Pipeline:**
1. Bangun matriks TF-IDF A (terms × docs)
2. Dekomposisi: **A = U · Σ · Vᵀ**
3. Reduksi dimensi ke rank **k = {k_used}** → A_k ≈ U_k · Σ_k · Vᵀ_k
4. Proyeksikan query ke latent space: **q_k = q · U_k · Σ_k⁻¹**
5. Cosine similarity antara **q_k** dan setiap **d_k** (kolom Vᵀ_k)
""")
                st.latex(r"A \approx U_k \cdot \Sigma_k \cdot V_k^T")
                st.latex(r"\vec{q}_k = \vec{q}^{\,T} \cdot U_k \cdot \Sigma_k^{-1}")
                st.latex(r"\text{Sim}(q,d) = \cos(\vec{q}_k,\, \vec{d}_k) = \frac{\vec{q}_k \cdot \vec{d}_k}{\|\vec{q}_k\| \cdot \|\vec{d}_k\|}")
 
                st.markdown("---")
                st.subheader("📌 Step 1 – Singular Values (Σ)")
                st.caption(f"Nilai singular dari SVD, menggambarkan 'kekuatan' tiap konsep laten (k={k_used}).")
                sigma_series = pd.Series(
                    sigma_k,
                    index=[f"Konsep-{i+1}" for i in range(k_used)],
                    name="Nilai Singular"
                ).round(4)
                st.dataframe(sigma_series.to_frame(), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 2 – Matriks U_k (Term × Konsep Laten)")
                st.caption("Representasi setiap term dalam ruang konsep laten. Hanya term yang ada di query ditampilkan.")
                query_U = U_df.loc[[t for t in query_terms if t in U_df.index]]
                if query_U.empty:
                    st.warning("Term query tidak ditemukan di corpus.")
                else:
                    st.dataframe(query_U.round(4), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 3 – Matriks Vᵀ_k (Konsep Laten × Dokumen)")
                st.caption("Representasi setiap dokumen dalam ruang konsep laten.")
                st.dataframe(Vt_df.round(4), use_container_width=True)
 
                st.markdown("---")
                st.subheader("📌 Step 4 – Proyeksi Query ke Latent Space")
                st.caption("Vektor query dalam ruang konsep laten setelah transformasi q_k = q · U_k · Σ_k⁻¹")
                st.dataframe(query_latent_df, use_container_width=True)
 
            st.subheader("🏆 Ranking Dokumen (LSI)")
            ranking = scores_lsi.reset_index()
            ranking.columns = ["Dokumen", "Cosine Similarity (LSI)"]
            ranking.index += 1
            ranking.index.name = "Rank"
            st.dataframe(ranking.round(4), use_container_width=True)
            top = scores_lsi.idxmax()
            if scores_lsi[top] > 0:
                st.success(f"🥇 Dokumen paling relevan: **{top}** (skor: {round(scores_lsi[top], 4)})")
            else:
                st.info("Tidak ada dokumen yang cukup relevan dengan query ini.")
 
elif run_btn and not query_input:
    st.warning("Masukkan query terlebih dahulu.")


st.divider()
 
tab1, tab2, tab3 = st.tabs([
    "🌀 Tabel Fuzzy Membership (Seluruh Term)",
    "🔷 Tabel GVSM – Term Correlation Matrix",
    "🧬 Tabel LSI – U_k & Vᵀ_k"
])
 
with tab1:
    st.subheader("Fuzzy Membership μ(t,d) – Seluruh Term")
    st.latex(r"\mu(t, d) = \frac{TF\text{-}IDF(t,d)}{\max_{t'} TF\text{-}IDF(t',d)} \in [0, 1]")
    st.caption(
        f"Menampilkan semua {len(fuzzy_df)} term dari {len(documents)} dokumen. "
        "Nilai 1 = term paling representatif untuk dokumen itu. Nilai 0 = term tidak muncul."
    )
    filter_fuzzy = st.text_input("🔍 Filter term:", key="filter_fuzzy")
    if filter_fuzzy:
        filtered = fuzzy_df[fuzzy_df.index.str.contains(filter_fuzzy.lower(), na=False)]
        st.caption(f"{len(filtered)} term cocok dengan '{filter_fuzzy}'.")
        st.dataframe(filtered.round(4), use_container_width=True, height=500)
    else:
        st.dataframe(fuzzy_df.round(4), use_container_width=True, height=500)
 
with tab2:
    st.subheader("GVSM – Term-Term Correlation Matrix C")
    st.latex(r"C[i,j] = \frac{\text{co-occur}(t_i, t_j)}{\sqrt{DF(t_i) \cdot DF(t_j)}}")
    st.caption(
        f"Matriks korelasi antar term ({len(corr_df)} × {len(corr_df)}). "
        "Diagonal = 1.0 (korelasi term dengan dirinya sendiri). "
        "⚠️ Tabel ini bisa besar jika jumlah term banyak."
    )
    filter_gvsm = st.text_input("🔍 Filter term (baris & kolom):", key="filter_gvsm")
    if filter_gvsm:
        mask = corr_df.index.str.contains(filter_gvsm.lower(), na=False)
        filtered = corr_df.loc[mask, mask]
        st.caption(f"{len(filtered)} term cocok.")
        st.dataframe(filtered.round(4), use_container_width=True, height=500)
    else:
        st.info("💡 Gunakan filter term di atas untuk melihat subset matriks korelasi, karena tabel bisa sangat besar.")
        if len(corr_df) <= 50:
            st.dataframe(corr_df.round(4), use_container_width=True, height=500)
        else:
            st.warning(
                f"Matriks terlalu besar untuk ditampilkan penuh ({len(corr_df)}×{len(corr_df)}). "
                "Gunakan filter di atas untuk melihat term tertentu."
            )
 
with tab3:
    st.subheader(f"LSI – Matriks U_k (Term × Konsep Laten, k={k_used})")
    st.latex(r"A \approx U_k \cdot \Sigma_k \cdot V_k^T")
    st.caption(
        f"U_k: representasi {len(U_df)} term dalam {k_used} konsep laten. "
        "Nilai absolut besar = kontribusi term terhadap konsep tersebut tinggi."
    )
    filter_lsi = st.text_input("🔍 Filter term:", key="filter_lsi")
    if filter_lsi:
        filtered_U = U_df[U_df.index.str.contains(filter_lsi.lower(), na=False)]
        st.caption(f"{len(filtered_U)} term cocok.")
        st.dataframe(filtered_U.round(4), use_container_width=True, height=400)
    else:
        st.dataframe(U_df.round(4), use_container_width=True, height=400)
 
    st.markdown("---")
    st.subheader(f"LSI – Matriks Vᵀ_k (Konsep Laten × Dokumen, k={k_used})")
    st.caption("Representasi setiap dokumen dalam ruang konsep laten.")
    st.dataframe(Vt_df.round(4), use_container_width=True)