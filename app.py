"""One Streamlit process, direct Python imports. No mock scoring."""
import streamlit as st
from src.inference.evaluator import ROOT,load_evaluator,evaluate,TASKS
st.set_page_config(page_title="TutorLens AI",layout="wide")
if (ROOT/"theme.css").exists():
    st.html("<style>"+(ROOT/"theme.css").read_text()+"</style>")
st.title("TutorLens AI")
st.caption("Evaluate and improve mathematics tutor feedback")
@st.cache_resource
def predictor(run):
    return load_evaluator(run)
@st.cache_resource
def generator():
    from src.generation.generate import Generator
    return Generator()

with st.sidebar:
    run=st.selectbox("Evaluator",["A","C","D","E"],format_func=lambda r: {"A":"A · Classical baseline","C":"C · Multi-task RoBERTa","D":"D · Augmentation","E":"E · Consistency"}[r])
    mode=st.radio("Task",["Evaluate","Compare","Improve"])
    st.caption("Run B uses a separate TensorFlow environment. Confidence is uncalibrated until Member 7 provides calibration.")
history=st.text_area("Dialogue history",height=150)
reply=st.text_area("Tutor reply",height=110)
other=st.text_area("Second tutor reply") if mode=="Compare" else None
def show(result):
    cols=st.columns(4)
    for col,task in zip(cols,TASKS):
        v=result[task]
        col.metric(task.title(),v["label"])
        col.caption(f"Uncalibrated confidence: {v['confidence']:.1%}")
        col.progress(v["confidence"])
if mode=="Improve" and run=="A":
    st.info("Improvement requires a trained Run C/D/E checkpoint, not the fallback baseline.")
if st.button(mode,disabled=(not history.strip() or not reply.strip() or (mode=="Compare" and not other.strip()) or (mode=="Improve" and run=="A"))):
    try:
        pred=predictor(run)
        result=evaluate(pred,[history],[reply])[0]
        st.subheader("Original feedback")
        show(result)
        if mode=="Compare":
            st.subheader("Second feedback")
            show(evaluate(pred,[history],[other])[0])
        elif mode=="Improve":
            from src.generation.rank_candidates import EvaluatorAdapter
            from src.generation.generate import generate_improved_feedback
            with st.spinner("Generating and checking candidates…"):
                output=generate_improved_feedback(history,reply,evaluator=EvaluatorAdapter(pred),generator=generator())
            st.write("Status:",output["verification_status"])
            if output["review_required"]: st.warning("Review required: "+str(output.get("reason")))
            elif output.get("improved"):
                st.write(output["improved"])
                show(evaluate(pred,[history],[output["improved"]])[0])
            st.caption("Automatic checks are not proof of mathematical or pedagogical correctness. Independent human review is still required.")
    except Exception as exc:
        st.error(f"Cannot complete {mode.lower()}: {exc}")
