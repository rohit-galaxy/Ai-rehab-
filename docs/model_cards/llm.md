# Model card: SLM coach and report writer

**Models.** Qwen2.5 (1.5B/3B) Instruct or Gemma-2-2B, served as GGUF Q4_K_M through Ollama. QLoRA fine-tuning is scripted (`ml/llm/train_qlora.py`, `ml/llm/make_sft.py`) for a Colab/Kaggle T4. **The fine-tune has not been run**; the shipped default is the untuned base model.

**Safety design.** Red-flag screening (`backend/app/ai/guardrails.py`) runs before any model call and skips the model entirely, alerting the physio. The coach answers only from tool results (plan, adherence, last session, retrieved guidance); if the model is offline it quotes the best guidance passage. Reports use JSON-schema-constrained decoding and a number-level faithfulness check; unfaithful output is replaced by a template summary.

**Evidence.** RAG: `python -m app.ai.eval.rag_eval` (24-question golden set, offline hashing embedder). LLM: `python -m ml.llm.eval_llm` records schema validity and faithfulness for a running model. Tamil quality is not yet measured; run it on a native-speaker-reviewed set before claiming Tamil support.

**Limitations.** The corpus is short, written for this project and must be reviewed by a physiotherapist before real use. The guardrail is keyword-based and will miss paraphrases. Not a diagnostic tool.
