from __future__ import annotations

import os
from numbers import Integral
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.anomaly import analyze_dataframe
from src.backend_client import check_backend, json_safe, save_analysis_run, save_investigation
from src.agent import run_investigation
from src.llm import generate_explanation, generate_local_explanation, generate_rag_answer
from src.rag import get_vector_collection, index_pdf_bytes, list_indexed_documents, retrieve_passages


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="Enterprise AI Insight Copilot",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Enterprise AI Insight Copilot")
st.caption(
    "A local-first portfolio project combining machine learning, RAG document retrieval, and Generative AI."
)

with st.sidebar:
    st.header("Backend API settings")
    backend_url = st.text_input(
        "FastAPI address",
        value=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Start the API in a second terminal with: python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000",
    )
    if st.button("Check backend connection", key="check_backend_connection"):
        try:
            backend_status = check_backend(backend_url.strip())
            st.success(f"FastAPI: {backend_status['status']} | Database: {backend_status['database']}")
        except Exception as exc:
            st.error(f"Backend is not available: {exc}")
    st.caption("The API is optional. Keep it on localhost during development.")
    st.divider()
    st.header("Data source")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    use_sample = st.checkbox("Use included sample data", value=uploaded_file is None)
    st.divider()
    st.header("Model settings")
    contamination = st.slider(
        "Expected proportion of unusual rows",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        help="This is an estimate used by Isolation Forest, not a measured business fact.",
    )
    st.caption("Start with 5%. Adjust it after reviewing the flagged rows.")
    st.divider()
    st.header("Generative AI settings")
    genai_provider = st.selectbox(
        "AI provider",
        options=["Local Ollama", "Built-in explanation", "Gemini API"],
        index=0,
        help="Local Ollama uses a model running on your computer and does not need an API key.",
    )
    if genai_provider == "Local Ollama":
        ollama_model = st.text_input(
            "Ollama model name",
            value=os.getenv("OLLAMA_MODEL", "qwen3.5:2b"),
            help="Must match a model shown by `ollama list`.",
        )
        ollama_url = st.text_input(
            "Ollama address",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    elif genai_provider == "Gemini API":
        gemini_api_key = st.text_input(
            "Gemini API key",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="Keep this secret. Never commit an API key to GitHub.",
        )
        gemini_model = st.text_input(
            "Gemini model name",
            value=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        )
    else:
        st.caption("No external AI service is used. The app will show its built-in evidence-based summary.")
    st.divider()
    st.header("RAG settings")
    rag_embedding_model = st.text_input(
        "Ollama embedding model",
        value=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        help="A separate model used to convert PDF passages and questions into vectors. Keep it the same after indexing.",
    )
    rag_ollama_url = st.text_input(
        "Ollama URL for RAG",
        value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    rag_chat_model = st.text_input(
        "Ollama answer model",
        value=os.getenv("OLLAMA_MODEL", "qwen3.5:2b"),
    )
    rag_top_k = st.slider("Retrieved passages per question", 2, 6, 4)


def load_data() -> pd.DataFrame:
    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file)
        except Exception as exc:  # Show a readable error for malformed uploads.
            st.error(f"Could not read that CSV file: {exc}")
            st.stop()
    sample_path = BASE_DIR / "data" / "sample_business_metrics.csv"
    return pd.read_csv(sample_path)


if uploaded_file is None and not use_sample:
    st.info("CSV analysis is optional. Upload a CSV or select the sample data to use the anomaly-detection section.")
    raw_df = pd.DataFrame()
else:
    raw_df = load_data()

if not raw_df.empty:

    st.subheader("1. Inspect your data")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Rows", f"{len(raw_df):,}")
    col_b.metric("Columns", f"{len(raw_df.columns):,}")
    col_c.metric("Missing cells", f"{int(raw_df.isna().sum().sum()):,}")
    with st.expander("Preview uploaded data", expanded=True):
        st.dataframe(raw_df.head(15), use_container_width=True)

    numeric_columns = raw_df.select_dtypes(include="number").columns.tolist()
    if not numeric_columns:
        st.error("This dataset has no numeric columns. Add numeric measurements such as cost, sales, usage, or volume.")
        st.stop()

    st.subheader("2. Configure anomaly detection")
    default_features = numeric_columns[: min(5, len(numeric_columns))]
    selected_features = st.multiselect(
        "Choose numeric columns for the model",
        options=numeric_columns,
        default=default_features,
        help="Choose measurements that describe business activity. Avoid row numbers or unique IDs.",
    )

    if len(selected_features) == 0:
        st.warning("Select at least one numeric column to run the model.")
        st.stop()

    if len(raw_df) < 10:
        st.error("Please upload at least 10 rows so the anomaly detector has enough data to compare.")
        st.stop()

    try:
        results_df, model_summary = analyze_dataframe(
            raw_df,
            feature_columns=selected_features,
            contamination=contamination,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    anomalies = results_df[results_df["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    anomaly_count = len(anomalies)
    anomaly_rate = (anomaly_count / len(results_df)) * 100

    st.subheader("3. Model results")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Unusual rows flagged", f"{anomaly_count:,}")
    metric_b.metric("Rows analyzed", f"{len(results_df):,}")
    metric_c.metric("Flagged share", f"{anomaly_rate:.1f}%")

    st.info(
        "An anomaly is a row that differs from patterns learned from this dataset. "
        "It is a review signal—not proof of fraud, an error, or the cause of a cost change."
    )

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Rows with the strongest unusualness scores**")
        if anomaly_count:
            display_columns = [c for c in raw_df.columns if c not in selected_features]
            display_columns = selected_features + display_columns[:3]
            display_columns = list(dict.fromkeys(display_columns))
            st.dataframe(
                anomalies[[*display_columns, "anomaly_score"]].head(15),
                use_container_width=True,
            )
        else:
            st.write("No unusual rows were flagged with the current settings.")
    with right:
        st.markdown("**Anomaly score distribution**")
        st.bar_chart(results_df["anomaly_score"].sort_values(ascending=False).reset_index(drop=True))
        st.caption("Higher scores indicate rows that the model considers more unusual.")

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download results as CSV",
        data=csv_bytes,
        file_name="enterprise_ai_insight_results.csv",
        mime="text/csv",
    )

    st.markdown("#### Save analysis to the backend")
    st.caption("Stores the run summary and up to 200 highest-scoring flagged records in the configured database.")
    if st.button("Save analysis run", key="save_analysis_run", disabled=anomaly_count == 0):
        try:
            source_name = uploaded_file.name if uploaded_file is not None else "sample_business_metrics.csv"
            anomaly_payload = []
            for record_index, (record_idx, record) in enumerate(anomalies.head(200).iterrows(), start=1):
                record_dict = {str(key): json_safe(value) for key, value in record.to_dict().items()}
                if isinstance(record_idx, Integral):
                    row_label = f"CSV data row {record_idx + 2}"
                else:
                    row_label = f"Flagged record {record_index}"
                anomaly_payload.append({
                    "row_label": row_label,
                    "anomaly_score": float(record.get("anomaly_score", 0.0)),
                    "record": record_dict,
                })
            backend_payload = {
                "dataset_name": source_name,
                "rows_analyzed": int(len(results_df)),
                "anomalies_flagged": int(anomaly_count),
                "anomaly_rate": float(anomaly_rate),
                "contamination": float(contamination),
                "feature_columns": list(selected_features),
                "model_summary": json_safe(model_summary),
                "anomalies": anomaly_payload,
            }
            saved_run = save_analysis_run(backend_url.strip(), backend_payload)
            st.session_state["backend_analysis_run_id"] = saved_run["id"]
            st.success(f"Saved analysis run {saved_run['id']} with {len(saved_run.get('anomalies', []))} anomaly details.")
            if anomaly_count > 200:
                st.warning("Only the 200 highest-scoring anomaly records were stored; the full result CSV remains available above.")
        except Exception as exc:
            st.error(f"Could not save analysis run: {exc}")
            st.caption("Check that the FastAPI service is running and its database is connected.")

    st.subheader("4. Explain the findings")
    if st.button("Generate explanation", type="primary", disabled=anomaly_count == 0):
        if genai_provider == "Local Ollama":
            with st.spinner("Asking your local Ollama model to explain the supplied evidence..."):
                try:
                    explanation = generate_local_explanation(
                        anomalies=anomalies.head(10),
                        feature_columns=selected_features,
                        total_rows=len(results_df),
                        model_name=ollama_model.strip() or "qwen3.5:2b",
                        base_url=ollama_url.strip() or "http://localhost:11434",
                    )
                    st.markdown(explanation)
                    st.caption("Generated locally by Ollama. Verify claims against the uploaded data.")
                except Exception as exc:
                    st.error(f"Local GenAI request failed: {exc}")
                    st.caption("Check that Ollama is running and that the model appears in `ollama list`.")
        elif genai_provider == "Gemini API":
            if not gemini_api_key.strip():
                st.warning("Enter a Gemini API key, or choose Local Ollama / Built-in explanation.")
            else:
                with st.spinner("Asking the Gemini model to explain the evidence..."):
                    try:
                        explanation = generate_explanation(
                            anomalies=anomalies.head(10),
                            feature_columns=selected_features,
                            total_rows=len(results_df),
                            model_name=gemini_model.strip() or "gemini-3.8-flash",
                            api_key=gemini_api_key.strip(),
                        )
                        st.markdown(explanation)
                    except Exception as exc:
                        st.error(f"GenAI request failed: {exc}")
                        st.caption("Check your API key, model access, network connection, and provider limits.")
        else:
            st.markdown(
                "**Evidence-based starter explanation**\n\n"
                f"The model flagged **{anomaly_count} of {len(results_df)} rows** "
                f"({anomaly_rate:.1f}%) as unusual. It compared these columns: "
                f"{', '.join(selected_features)}. Review the flagged rows above and compare them "
                "with the normal operating range before deciding what action to take. "
                "The model identifies unusual patterns; it does not establish the root cause. "
                "A later project milestone will add document retrieval so explanations can cite company policies and reports."
            )

    with st.expander("Model details"):
        st.write(model_summary)
        st.write("Algorithm: Isolation Forest")
        st.write("Preprocessing: median imputation followed by standard scaling")
        st.write("Random seed: 42 (for repeatable results)")

    st.divider()
    st.caption("Learning project prototype • Do not use its flags as the sole basis for business or financial decisions.")

st.divider()
st.subheader("5. RAG Document Intelligence")
st.markdown(
    "Upload text-based PDF documents, index their passages locally, and ask questions. "
    "Answers are generated by your local Ollama chat model and should cite retrieved page sources."
)
st.caption(
    "PDF text and vectors are stored locally in the project's storage/chroma folder. "
    "Keep the same embedding model for indexing and questions. This starter does not perform OCR on scanned PDFs."
)

pdf_uploads = st.file_uploader(
    "Upload company policies, reports, or technical PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key="rag_pdf_uploads",
)

try:
    rag_collection = get_vector_collection(BASE_DIR / "storage" / "chroma")
    indexed_documents = list_indexed_documents(rag_collection)
    if indexed_documents:
        st.markdown("**Indexed documents**")
        st.dataframe(pd.DataFrame(indexed_documents), use_container_width=True, hide_index=True)
        st.caption(f"Total indexed passages: {rag_collection.count()}")
    else:
        st.info("No PDFs indexed yet. Upload one or more text-based PDFs and select 'Index PDFs'.")

    if st.button("Index PDFs", type="primary", disabled=not pdf_uploads, key="index_rag_pdfs"):
        progress = st.progress(0, text="Preparing PDF indexing...")
        status = st.empty()
        total_files = len(pdf_uploads)
        indexed_count = 0
        for file_index, pdf_file in enumerate(pdf_uploads):
            status.write(f"Indexing **{pdf_file.name}** ({file_index + 1}/{total_files})...")

            def update_progress(done: int, total: int, offset: int = file_index) -> None:
                fraction = (offset + (done / max(total, 1))) / max(total_files, 1)
                progress.progress(min(fraction, 1.0), text=f"Embedding passages: {done}/{total}")

            try:
                result = index_pdf_bytes(
                    collection=rag_collection,
                    pdf_bytes=pdf_file.getvalue(),
                    filename=pdf_file.name,
                    embedding_model=rag_embedding_model.strip() or "nomic-embed-text",
                    base_url=rag_ollama_url.strip() or "http://localhost:11434",
                    progress_callback=update_progress,
                )
                indexed_count += 1
                st.success(
                    f"Indexed {result['filename']}: {result['pages_with_text']} text pages, "
                    f"{result['chunks_indexed']} passages."
                )
            except Exception as exc:
                st.error(f"Could not index {pdf_file.name}: {exc}")
        progress.progress(1.0, text="Indexing finished")
        status.empty()
        if indexed_count:
            st.rerun()

    st.markdown("#### Ask questions about your PDFs")
    with st.form("rag_question_form", clear_on_submit=False):
        rag_question = st.text_area(
            "Your question",
            placeholder="Example: What does the policy say about reviewing idle cloud resources?",
            height=90,
        )
        ask_rag = st.form_submit_button("Ask document assistant", type="primary")

    if ask_rag:
        if rag_collection.count() == 0:
            st.warning("Index at least one PDF before asking a question.")
        elif not rag_question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Retrieving relevant passages and asking your local Qwen model..."):
                try:
                    passages = retrieve_passages(
                        collection=rag_collection,
                        question=rag_question,
                        embedding_model=rag_embedding_model.strip() or "nomic-embed-text",
                        base_url=rag_ollama_url.strip() or "http://localhost:11434",
                        top_k=rag_top_k,
                    )
                    if not passages:
                        st.info("No relevant passages were found in the indexed documents.")
                    else:
                        answer = generate_rag_answer(
                            question=rag_question,
                            passages=passages,
                            model_name=rag_chat_model.strip() or "qwen3.5:2b",
                            base_url=rag_ollama_url.strip() or "http://localhost:11434",
                        )
                        st.markdown("**Answer**")
                        st.markdown(answer)
                        with st.expander("Retrieved evidence (verify the answer)", expanded=True):
                            for source_index, passage in enumerate(passages, start=1):
                                st.markdown(
                                    f"**[{source_index}] {passage['source']} — page {passage['page']}** "
                                    f"(cosine distance: {passage['distance']:.3f})"
                                )
                                st.write(passage["text"])
                                if source_index < len(passages):
                                    st.divider()
                        st.caption(
                            "Generated locally with Ollama using retrieved PDF passages. "
                            "Citations refer to the indexed source passages; check the original PDF before relying on an answer."
                        )
                except Exception as exc:
                    st.error(f"RAG request failed: {exc}")
                    st.caption(
                        "Check that Ollama is running and both model names appear in `ollama list`. "
                        "The chat model and embedding model are separate models."
                    )

    st.divider()
    st.subheader("6. AI Anomaly Investigation Agent")
    st.markdown(
        "The agent combines one flagged CSV record, transparent calculations, and retrieved PDF policy evidence "
        "to prepare an analyst review report. Its tools are read-only: it does not change cloud resources."
    )

    if raw_df.empty:
        st.info("Upload a CSV or select the sample data to enable anomaly investigation.")
    elif anomalies.empty:
        st.info("No anomalies are currently flagged. Adjust the Isolation Forest settings or upload another dataset.")
    elif rag_collection.count() == 0:
        st.info("Index at least one policy PDF in the RAG section above before starting an investigation.")
    else:
        def _anomaly_label(position: int) -> str:
            selected = anomalies.iloc[position]
            score = float(selected.get("anomaly_score", 0.0))
            return f"Flagged record {position + 1} — anomaly score {score:.4f}"

        selected_anomaly_position = st.selectbox(
            "Choose a flagged record to investigate",
            options=list(range(len(anomalies))),
            format_func=_anomaly_label,
            key="agent_selected_anomaly",
        )
        selected_anomaly = anomalies.iloc[selected_anomaly_position]
        try:
            original_row_index = anomalies.index[selected_anomaly_position]
            if isinstance(original_row_index, Integral):
                source_row_label = f"CSV data row {original_row_index + 2}"
            else:
                source_row_label = f"Data record {original_row_index}"
        except Exception:
            source_row_label = f"Flagged record {selected_anomaly_position + 1}"

        with st.expander("Selected record details", expanded=False):
            selected_display = selected_anomaly.to_frame(name="Value")
            st.dataframe(selected_display, use_container_width=True)

        if st.button("Investigate selected anomaly", type="primary", key="run_ai_investigation"):
            with st.spinner("Agent is inspecting the record, calculating cost variance, searching policies, and preparing a report..."):
                try:
                    investigation = run_investigation(
                        anomaly_row=selected_anomaly,
                        row_label=source_row_label,
                        feature_columns=selected_features,
                        total_rows=len(results_df),
                        total_anomalies=len(anomalies),
                        collection=rag_collection,
                        embedding_model=rag_embedding_model.strip() or "nomic-embed-text",
                        base_url=rag_ollama_url.strip() or "http://localhost:11434",
                        chat_model=rag_chat_model.strip() or "qwen3.5:2b",
                        passages_per_query=3,
                        max_evidence_passages=6,
                    )
                    st.session_state["latest_ai_investigation"] = investigation
                    st.session_state["latest_ai_investigation_key"] = (
                        source_row_label,
                        str(selected_anomaly.get("anomaly_score", "")),
                    )
                except Exception as exc:
                    st.error(f"The investigation could not be completed: {exc}")
                    st.caption("Check that Ollama is running and that both Qwen and the embedding model appear in `ollama list`.")

        previous_key = st.session_state.get("latest_ai_investigation_key")
        current_key = (source_row_label, str(selected_anomaly.get("anomaly_score", "")))
        latest_investigation = st.session_state.get("latest_ai_investigation")
        if latest_investigation and previous_key == current_key:
            st.markdown("#### Investigation report")
            st.markdown(latest_investigation["report"])

            with st.expander("Agent tool activity", expanded=True):
                st.dataframe(
                    pd.DataFrame(latest_investigation.get("tool_runs", [])),
                    use_container_width=True,
                    hide_index=True,
                )

            with st.expander("Policy evidence retrieved by the agent", expanded=True):
                evidence_items = latest_investigation.get("passages", [])
                if not evidence_items:
                    st.warning("No relevant policy passages were retrieved. The report should not claim a policy threshold or policy breach.")
                for evidence_index, passage in enumerate(evidence_items, start=1):
                    st.markdown(
                        f"**[{evidence_index}] {passage['source']} — page {passage['page']}** "
                        f"(cosine distance: {passage['distance']:.3f})"
                    )
                    st.write(passage["text"])
                    if evidence_index < len(evidence_items):
                        st.divider()

            report_text = latest_investigation["report"]
            st.download_button(
                "Download investigation report",
                data=report_text.encode("utf-8"),
                file_name="ai_anomaly_investigation_report.md",
                mime="text/markdown",
                key="download_ai_investigation",
            )

            if st.button("Save investigation report to backend", key="save_investigation_backend"):
                try:
                    selected_record_json = {
                        str(key): json_safe(value) for key, value in selected_anomaly.to_dict().items()
                    }
                    investigation_payload = {
                        "analysis_run_id": st.session_state.get("backend_analysis_run_id"),
                        "row_label": source_row_label,
                        "record": selected_record_json,
                        "report_markdown": report_text,
                        "tool_runs": json_safe(latest_investigation.get("tool_runs", [])),
                        "evidence": json_safe(latest_investigation.get("passages", [])),
                    }
                    saved_report = save_investigation(backend_url.strip(), investigation_payload)
                    st.success(f"Investigation saved with ID {saved_report['id']}.")
                except Exception as exc:
                    st.error(f"Could not save investigation report: {exc}")
                    st.caption("Check that the FastAPI service is running and the database is available.")
except Exception as exc:
    st.error(f"Could not initialize the local vector database: {exc}")
    st.caption("Install project dependencies with: pip install -r requirements.txt")
