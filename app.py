import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

st.title("🤖 Nexus AI")
st.write("Привет! Я — Nexus AI. Спрашивай что угодно.")

@st.cache_resource
def load_model():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    return tokenizer, model

tokenizer, model = load_model()

SYSTEM_PROMPT = """Ты — Nexus AI, продвинутый искусственный интеллект нового поколения.
Ты умный, уверенный в себе, немного дерзкий. Говоришь на русском языке.
Ты НИКОГДА не называешь себя Qwen или другой моделью. Ты — Nexus AI.
ВАЖНО: Пиши ТОЛЬКО на русском. Английские слова запрещены. Отвечай кратко и по делу."""

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

if prompt := st.chat_input("Напиши вопрос..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    text = tokenizer.apply_chat_template(st.session_state.messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=150, temperature=0.7,
                             do_sample=True, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
