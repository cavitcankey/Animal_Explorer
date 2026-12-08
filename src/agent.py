import os
from typing import TypedDict
from dotenv import load_dotenv

# LangSmith izlemesinin aktif olması için .env en başta yüklenmeli
load_dotenv()

from langgraph.graph import StateGraph, END
from src.classify import classify_image
from src.retrieve import retrieve_information

class AgentState(TypedDict):
    image_path: str
    collection_name: str
    confidence_threshold: float
    top_k: int
    predicted_class: str
    confidence: float
    is_confident: bool
    retrieved_docs: list[dict]
    has_sufficient_evidence: bool
    report: str
    status: str
    warnings: list[str]

# --- DÜĞÜMLER (NODES) ---

def classify_node(state: AgentState) -> dict:
    pred_class, conf = classify_image(state["image_path"])
    return {
        "predicted_class": pred_class,
        "confidence": conf,
        "warnings": list(state.get("warnings", []))
    }

def check_prediction_node(state: AgentState) -> dict:
    threshold = state.get("confidence_threshold", 0.70)
    warnings = list(state.get("warnings", []))
    if state["confidence"] >= threshold:
        return {"is_confident": True, "warnings": warnings}
    warnings.append(
        f"Low classification confidence ({state['confidence']:.2%} < {threshold:.2%}). "
        "Skipping knowledge retrieval to avoid misleading information."
    )
    return {"is_confident": False, "status": "low_confidence", "warnings": warnings}

def retrieve_node(state: AgentState) -> dict:
    docs = retrieve_information(
        predicted_label=state["predicted_class"],
        top_k=state.get("top_k", 6),
        collection_name=state.get("collection_name", "animal_knowledge")
    )
    return {"retrieved_docs": docs}

def check_evidence_node(state: AgentState) -> dict:
    docs = state.get("retrieved_docs", [])
    warnings = list(state.get("warnings", []))
    # Belge yoksa veya en yakın eşleşmenin mesafesi çok yüksekse kanıt yetersiz sayılır
    if not docs or docs[0]["distance"] > 1.25:
        warnings.append(
            f"No sufficient evidence found in vector database for '{state['predicted_class']}'."
        )
        return {
            "has_sufficient_evidence": False,
            "status": "no_evidence",
            "warnings": warnings
        }
    return {"has_sufficient_evidence": True, "status": "success", "warnings": warnings}

def generate_report_node(state: AgentState) -> dict:
    pred = state["predicted_class"]
    conf = state["confidence"]
    warnings_text = "\n".join(f"- {w}" for w in state.get("warnings", [])) or "None"

    # Yol 1: Düşük güven skoru (Uncertain report)
    if not state.get("is_confident", False):
        report = f"""# Animal Explorer Report

## 1. Animal Identification
- **Predicted Animal:** {pred} (Uncertain)
- **Classification Confidence:** {conf:.2%}

## 2. Retrieved Animal Information
- **Status:** Knowledge retrieval was skipped because the classification confidence fell below the reliability threshold. No unverified facts are presented.

## 3. Evidence
- No knowledge base passages retrieved.

## 4. System Information
- **Classification Status:** Uncertain / Low Confidence
- **Retrieval Status:** Skipped
- **Warnings:**
{warnings_text}
"""
        return {"report": report}

    # Yol 2: Güven yeterli ama veritabanında kanıt yok (No-evidence report)
    if not state.get("has_sufficient_evidence", False):
        report = f"""# Animal Explorer Report

## 1. Animal Identification
- **Predicted Animal:** {pred}
- **Classification Confidence:** {conf:.2%}

## 2. Retrieved Animal Information
- **General Description / Habitat / Diet / Behavior / Interesting Facts:** Insufficient evidence was retrieved from the local knowledge base for **{pred}**.

## 3. Evidence
- No matching records found in collection `{state.get('collection_name', 'animal_knowledge')}`.

## 4. System Information
- **Classification Status:** Confident ({pred})
- **Retrieval Status:** Missing / Insufficient Evidence
- **Warnings:**
{warnings_text}
"""
        return {"report": report}

    # Yol 3: Tam başarılı rapor (Grounded animal report)
    docs = state["retrieved_docs"]
    topic_map = {
        "Identification": "Not retrieved",
        "Habitat": "Not retrieved",
        "Diet": "Not retrieved",
        "Behavior": "Not retrieved",
        "Life cycle": "Not retrieved",
        "Ecological role": "Not retrieved"
    }
    evidence_lines = []

    for d in docs:
        topic = d["metadata"].get("topic", "")
        text = d["text"]
        rec_id = d["record_id"]
        dist = d["distance"]
        sources = d["metadata"].get("sources", "")
        evidence_lines.append(f"- **[{rec_id}]** ({topic} | distance: {dist:.4f}) — Sources: {sources}")

        for key in topic_map:
            if topic.lower().startswith(key.lower()):
                topic_map[key] = text

    report = f"""# Animal Explorer Report

## 1. Animal Identification
- **Predicted Animal:** {pred}
- **Classification Confidence:** {conf:.2%}

## 2. Retrieved Animal Information
- **General Description (Identification):** {topic_map['Identification']}
- **Habitat & Distribution:** {topic_map['Habitat']}
- **Diet & Feeding:** {topic_map['Diet']}
- **Behavior & Adaptations:** {topic_map['Behavior']}
- **Life Cycle:** {topic_map['Life cycle']}
- **Ecological Role & Interesting Facts:** {topic_map['Ecological role']}

## 3. Evidence
{chr(10).join(evidence_lines)}

## 4. System Information
- **Classification Status:** Confident
- **Retrieval Status:** Success ({len(docs)} passages retrieved)
- **Warnings:**
{warnings_text}
"""
    return {"report": report}

def finish_node(state: AgentState) -> dict:
    return state

# --- KOŞULLU YÖNLENDİRMELER (CONDITIONAL EDGES) ---

def route_after_prediction(state: AgentState) -> str:
    return "retrieve" if state["is_confident"] else "uncertain_report"

def route_after_evidence(state: AgentState) -> str:
    return "grounded_report" if state["has_sufficient_evidence"] else "no_evidence_report"

# --- GRAFİK DERLEME ---

def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("classify_image", classify_node)
    graph.add_node("check_prediction", check_prediction_node)
    graph.add_node("retrieve_information", retrieve_node)
    graph.add_node("check_evidence", check_evidence_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("finish", finish_node)

    graph.set_entry_point("classify_image")
    graph.add_edge("classify_image", "check_prediction")

    graph.add_conditional_edges(
        "check_prediction",
        route_after_prediction,
        {
            "retrieve": "retrieve_information",
            "uncertain_report": "generate_report"
        }
    )

    graph.add_edge("retrieve_information", "check_evidence")

    graph.add_conditional_edges(
        "check_evidence",
        route_after_evidence,
        {
            "grounded_report": "generate_report",
            "no_evidence_report": "generate_report"
        }
    )

    graph.add_edge("generate_report", "finish")
    graph.add_edge("finish", END)

    return graph.compile()

app = build_agent()

def export_workflow_diagram():
    os.makedirs("results", exist_ok=True)
    mmd_code = app.get_graph().draw_mermaid()
    with open("results/langgraph_workflow.mmd", "w", encoding="utf-8") as f:
        f.write(mmd_code)
    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        with open("results/langgraph_workflow.png", "wb") as f:
            f.write(png_bytes)
        print("Akış diyagramı results/langgraph_workflow.png olarak kaydedildi.")
    except Exception as e:
        print(f"PNG oluşturulamadı ({e}), ancak Mermaid şeması results/langgraph_workflow.mmd olarak kaydedildi.")

if __name__ == "__main__":
    export_workflow_diagram()