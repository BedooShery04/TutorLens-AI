from __future__ import annotations

import copy
import time
from typing import Any

import streamlit as st

from src.inference.model_runtime import (
    DEFAULT_CONFIG_PATH,
    DevicePolicy,
    EvaluationGate,
    ROOT,
    get_hardware_info,
    load_config,
    load_models_parallel,
    resolve_api_key,
    run_parallel_turn,
)

st.set_page_config(
    page_title="TutorLens - Tutor Chatbot and RoBERTa Evaluator",
    layout="wide",
)

theme_file = ROOT / "theme.css"
if theme_file.exists():
    st.html("<style>" + theme_file.read_text(encoding="utf-8") + "</style>")

LABEL_COLORS = {
    "No": "#c15351",
    "To some extent": "#ad6c15",
    "Yes": "#087c70",
}


@st.cache_resource(show_spinner="Loading chatbot and RoBERTa evaluator in parallel...")
def get_runtime(
    config_key: str,
    cfg: dict[str, Any],
    policy_dict: dict[str, Any],
    api_key_override: str,
):
    del config_key
    policy = DevicePolicy(**policy_dict)
    return load_models_parallel(cfg, policy, api_key_override=api_key_override)


def render_score_cards(scores: list[dict[str, Any]], heading: str = "RoBERTa Pedagogical Scores") -> None:
    st.markdown(f"#### {heading}")
    for row in scores:
        color = LABEL_COLORS.get(row["label"], "#10334a")
        pct = row["confidence"] * 100.0
        st.html(
            f"""<div class="card">
            <span class="small">{row["task"].title()}</span>
            <b style="color:{color}">{row["label"]}</b>
            <div class="track"><div style="width:{pct:.1f}%;background:{color}"></div></div>
            <span class="small">{pct:.1f}% confidence · E = {row["expected_score"]:.2f} / 2.00</span>
            </div>"""
        )


def render_inline_scores(scores: list[dict[str, Any]]) -> None:
    cols = st.columns(len(scores))
    for col, row in zip(cols, scores):
        color = LABEL_COLORS.get(row["label"], "#10334a")
        col.html(
            f"""<div style="border:1px solid #dce4e9;border-radius:10px;padding:8px 10px;background:#f8fbfc;">
            <div style="font-size:11px;color:#557084;text-transform:uppercase;">{row["task"]}</div>
            <div style="font-weight:700;color:{color};font-size:14px;">{row["label"]}</div>
            <div style="font-size:11px;color:#557084;">{row["confidence"]:.0%} · E={row["expected_score"]:.2f}</div>
            </div>"""
        )


def main() -> None:
    try:
        base_cfg = load_config(DEFAULT_CONFIG_PATH)
    except Exception as exc:
        st.error(f"Failed to load configuration: {exc}")
        st.stop()

    hw = get_hardware_info()
    llm_cfg = base_cfg["llm"]
    openai_cfg = llm_cfg["openai_compatible"]
    hf_cfg = llm_cfg["huggingface"]
    gen_cfg = llm_cfg["generation"]

    with st.sidebar:
        st.html('<div class="brand"><span class="mark">TL</span>TutorLens</div>')
        st.caption("Tutor Chatbot + Parallel RoBERTa Evaluator")

        st.subheader("LLM Provider")
        provider_labels = {
            "openai_compatible": "OpenAI-Compatible API",
            "huggingface": "Local HuggingFace LLM",
        }
        default_provider = str(llm_cfg.get("provider", "openai_compatible")).lower()
        if default_provider not in provider_labels:
            default_provider = "openai_compatible"
        provider = st.selectbox(
            "Backend",
            options=list(provider_labels.keys()),
            index=list(provider_labels.keys()).index(default_provider),
            format_func=lambda p: provider_labels[p],
        )

        api_base_url = str(openai_cfg.get("base_url", ""))
        api_model = str(openai_cfg.get("model", ""))
        api_timeout = float(openai_cfg.get("timeout_seconds", 60))
        api_key_override = ""
        hf_ckpt = str(hf_cfg.get("checkpoint_path", ""))
        hf_tok = str(hf_cfg.get("tokenizer_path", ""))

        if provider == "openai_compatible":
            api_base_url = st.text_input("API Base URL", value=api_base_url)
            api_model = st.text_input("Model Name", value=api_model)
            has_env_key = bool(resolve_api_key(openai_cfg))
            api_key_override = st.text_input(
                "API Key Override",
                value="",
                type="password",
                placeholder="Using .env / environment key" if has_env_key else "Enter API key",
            )
            api_timeout = st.number_input(
                "Request Timeout (s)",
                min_value=5.0,
                max_value=300.0,
                value=api_timeout,
                step=5.0,
            )
        else:
            hf_ckpt = st.text_input(
                "HuggingFace Checkpoint or Model ID",
                value=hf_ckpt,
                placeholder="Required model ID or checkpoint",
            )
            hf_tok = st.text_input(
                "HuggingFace Tokenizer Path (optional)",
                value=hf_tok,
                placeholder="Optional tokenizer path/ID",
            )

        st.divider()
        st.subheader("RoBERTa Evaluator")
        roberta_ckpt = st.text_input(
            "RoBERTa Checkpoint Path",
            value=str(base_cfg["roberta"].get("checkpoint_path", "")),
            placeholder="Required trained checkpoint",
        )
        roberta_tok = st.text_input(
            "RoBERTa Tokenizer Path (optional)",
            value=str(base_cfg["roberta"].get("tokenizer_path", "")),
            placeholder="Optional tokenizer path/ID",
        )

        st.divider()
        st.subheader("Local Device and Offloading")
        mode_labels = {
            "auto": "Auto (GPU with CPU/Disk Offload)",
            "gpu": "GPU Only (CUDA)",
            "cpu": "CPU Only",
        }
        default_mode = base_cfg["device"].get("mode", "auto")
        if default_mode not in mode_labels:
            default_mode = "auto"

        device_mode = st.selectbox(
            "Execution Mode",
            options=list(mode_labels.keys()),
            index=list(mode_labels.keys()).index(default_mode),
            format_func=lambda m: mode_labels[m],
        )
        dtype_options = ["auto", "float32", "float16", "bfloat16"]
        default_dtype = base_cfg["device"].get("dtype", "auto")
        dtype_choice = st.selectbox(
            "Precision (dtype)",
            options=dtype_options,
            index=dtype_options.index(default_dtype) if default_dtype in dtype_options else 0,
        )
        max_gpu_gb = st.number_input(
            "Max GPU Memory (GB, 0 = auto)",
            min_value=0.0,
            max_value=128.0,
            value=float(base_cfg["device"].get("max_gpu_memory_gb", 0.0)),
            step=0.5,
        )
        max_cpu_gb = st.number_input(
            "Max CPU Offload Memory (GB)",
            min_value=1.0,
            max_value=256.0,
            value=float(base_cfg["device"].get("max_cpu_memory_gb", 8.0)),
            step=1.0,
        )
        offload_dir = st.text_input(
            "Offload Folder",
            value=str(base_cfg["device"].get("offload_dir", ".offload_cache")),
        )

        if hw["cuda_available"]:
            st.caption(
                f"CUDA detected: {hw['gpu_name']} "
                f"({hw['free_vram_gb']:.2f} / {hw['total_vram_gb']:.2f} GB free) | "
                f"accelerate: {'installed' if hw['accelerate_available'] else 'not installed'}"
            )
        else:
            st.caption("CUDA not available; local models will run on CPU.")

        st.divider()
        st.subheader("Generation")
        system_prompt = st.text_area(
            "System Prompt",
            value=str(base_cfg["system_prompt"]),
            height=90,
        )
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=16,
            max_value=1024,
            value=int(gen_cfg.get("max_new_tokens", 256)),
            step=16,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(gen_cfg.get("temperature", 0.7)),
            step=0.05,
        )
        top_p = st.slider(
            "Top-p",
            min_value=0.1,
            max_value=1.0,
            value=float(gen_cfg.get("top_p", 0.9)),
            step=0.05,
        )
        do_sample = st.checkbox("Enable Sampling", value=bool(gen_cfg.get("do_sample", True)))

        st.divider()
        st.subheader("Quality Threshold Gate")
        gate_cfg = base_cfg["evaluation_gate"]
        gate_enabled = st.checkbox(
            "Enforce RoBERTa Score Threshold",
            value=bool(gate_cfg.get("enabled", True)),
        )
        min_mean_score = st.slider(
            "Min Mean Expected Score (0-2)",
            min_value=0.0,
            max_value=2.0,
            value=float(gate_cfg.get("min_mean_expected_score", 1.2)),
            step=0.05,
        )
        min_dim_score = st.slider(
            "Min Per-Dimension Score (0-2)",
            min_value=0.0,
            max_value=2.0,
            value=float(gate_cfg.get("min_dimension_expected_score", 0.8)),
            step=0.05,
        )
        max_retries = st.number_input(
            "Max Auto-Retries",
            min_value=0,
            max_value=10,
            value=int(gate_cfg.get("max_retries", 3)),
            step=1,
        )

        col_a, col_b = st.columns(2)
        if col_a.button("Reload Models", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
        if col_b.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["latest_scores"] = None
            st.session_state["blocked_turn"] = None
            st.rerun()

    runtime_cfg = copy.deepcopy(base_cfg)
    runtime_cfg["llm"]["provider"] = provider
    runtime_cfg["llm"]["openai_compatible"]["base_url"] = api_base_url.strip()
    runtime_cfg["llm"]["openai_compatible"]["model"] = api_model.strip()
    runtime_cfg["llm"]["openai_compatible"]["timeout_seconds"] = float(api_timeout)
    runtime_cfg["llm"]["huggingface"]["checkpoint_path"] = hf_ckpt.strip()
    runtime_cfg["llm"]["huggingface"]["tokenizer_path"] = hf_tok.strip()
    runtime_cfg["roberta"]["checkpoint_path"] = roberta_ckpt.strip()
    runtime_cfg["roberta"]["tokenizer_path"] = roberta_tok.strip()

    policy_dict = {
        "mode": device_mode,
        "max_gpu_memory_gb": float(max_gpu_gb),
        "max_cpu_memory_gb": float(max_cpu_gb),
        "offload_dir": offload_dir.strip() or ".offload_cache",
        "dtype": dtype_choice,
    }
    config_key = (
        f"{provider}|{api_base_url.strip()}|{api_model.strip()}|{bool(api_key_override)}|{api_timeout}|"
        f"{device_mode}|{dtype_choice}|{max_gpu_gb}|{max_cpu_gb}|{offload_dir}|"
        f"{hf_ckpt.strip()}|{hf_tok.strip()}|{roberta_ckpt.strip()}|{roberta_tok.strip()}"
    )

    st.html(
        """<div class="hero">
        <div class="eyebrow">TutorLens Live Studio</div>
        <h1>Tutor Chatbot with Parallel RoBERTa Evaluator</h1>
        <p>Chat using either an OpenAI-compatible API or a local HuggingFace LLM while the multi-task RoBERTa evaluator scores every tutor reply across identification, location, guidance, and actionability.</p>
        </div>"""
    )

    try:
        chatbot, roberta = get_runtime(config_key, runtime_cfg, policy_dict, api_key_override)
    except Exception as exc:
        st.error(f"Model initialization failed: {exc}")
        st.stop()

    status_cols = st.columns(2)
    for col, status in zip(status_cols, (chatbot.status, roberta.status)):
        with col.container(border=True):
            st.markdown(f"**{status.name}**")
            param_text = f"{status.param_count:,}" if status.param_count is not None else "remote"
            st.caption(
                f"Source: {status.weight_source} | Tokenizer: {status.tokenizer_source} | "
                f"Params: {param_text} | Dtype: {status.dtype} | Device: {status.device_summary}"
            )

    all_warnings = chatbot.status.warnings + roberta.status.warnings
    if all_warnings:
        st.warning(" ".join(all_warnings))

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "latest_scores" not in st.session_state:
        st.session_state["latest_scores"] = None
    if "blocked_turn" not in st.session_state:
        st.session_state["blocked_turn"] = None

    active_gate = EvaluationGate(
        enabled=gate_enabled,
        min_mean_expected_score=float(min_mean_score),
        min_dimension_expected_score=float(min_dim_score),
        max_retries=int(max_retries),
        retry_prompt_template=str(base_cfg["evaluation_gate"].get("retry_prompt_template", "")),
    )

    def execute_turn() -> None:
        history_for_model = [
            {"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]
        ]
        t0 = time.perf_counter()
        try:
            with st.spinner("Generating tutor reply and checking RoBERTa quality threshold..."):
                outcome = run_parallel_turn(
                    chatbot=chatbot,
                    roberta=roberta,
                    messages=history_for_model,
                    system_prompt=system_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=do_sample,
                    gate=active_gate,
                )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            st.stop()

        elapsed = time.perf_counter() - t0
        st.session_state["latest_scores"] = outcome["reply_scores"]
        if outcome["passed"] and outcome["reply"] is not None:
            st.session_state["blocked_turn"] = None
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": outcome["reply"],
                    "scores": outcome["reply_scores"],
                    "mean_score": outcome["mean_score"],
                    "attempts": len(outcome["attempts"]),
                    "latency_s": elapsed,
                }
            )
        else:
            st.session_state["blocked_turn"] = {
                "mean_score": outcome["mean_score"],
                "weak_dimensions": outcome["weak_dimensions"],
                "attempts": len(outcome["attempts"]),
                "latency_s": elapsed,
            }
        st.rerun()

    chat_col, eval_col = st.columns([1.6, 1.0], gap="large")

    with chat_col:
        st.subheader("Tutor Chat")
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("scores"):
                    render_inline_scores(msg["scores"])
                meta_parts = []
                if msg.get("mean_score") is not None:
                    meta_parts.append(f"Mean E: {msg['mean_score']:.2f}/2.00")
                if msg.get("attempts") and msg["attempts"] > 1:
                    meta_parts.append(f"Passed on attempt {msg['attempts']}")
                if msg.get("latency_s") is not None:
                    meta_parts.append(f"Turn time: {msg['latency_s']:.2f}s")
                if meta_parts:
                    st.caption(" · ".join(meta_parts))

        if st.session_state["blocked_turn"]:
            info = st.session_state["blocked_turn"]
            weak_str = ", ".join(info["weak_dimensions"]) or "mean score"
            st.warning(
                f"Response withheld: all {info['attempts']} attempt(s) scored below the threshold "
                f"(best mean E = {info['mean_score']:.2f}/2.00; required mean >= {min_mean_score:.2f} "
                f"and each dimension >= {min_dim_score:.2f}; weak: {weak_str})."
            )
            if st.button("Generate New Response", type="primary"):
                execute_turn()

        prompt = st.chat_input("Enter a student message or math step...")
        if prompt:
            st.session_state["blocked_turn"] = None
            st.session_state["messages"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            execute_turn()

    with eval_col:
        st.subheader("Live RoBERTa Evaluation")
        if st.session_state["latest_scores"]:
            render_score_cards(st.session_state["latest_scores"], heading="Latest Tutor Reply")
        else:
            st.info("Send a message in the chat to see live RoBERTa scores for the tutor's reply.")

        with st.expander("Evaluate a custom tutor reply"):
            custom_history = st.text_area(
                "Dialogue History",
                value="Tutor: Solve 3(x + 2) = 15.\nStudent: I got 3x + 2 = 15. What next?",
                height=90,
            )
            custom_reply = st.text_area(
                "Tutor Reply",
                value="Check how you distributed the 3 across both terms inside the parentheses.",
                height=80,
            )
            if st.button("Score Custom Reply", use_container_width=True):
                try:
                    scores = roberta.evaluate(custom_history, custom_reply)
                    render_score_cards(scores, heading="Custom Reply Scores")
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")


if __name__ == "__main__":
    main()
