import gradio as gr
from agents.retrieval_agent import retrieve_pet_cases
from agents.response_agent import generate_pet_response


def chatbot(message, history):
    results = retrieve_pet_cases(message, top_k=3)

    reply = generate_pet_response(message, results)

    sources = "\n\n---\n\n檢索來源：\n"

    for i, item in enumerate(results, 1):
        sources += f"{i}. 類別：{item['condition']}\n"
        sources += f"相似度：{item['score']:.4f}\n"
        sources += f"原始英文案例：{item['text']}\n\n"

    return reply + sources


demo = gr.ChatInterface(
    fn=chatbot,
    title="寵物健康諮詢 Agentic RAG Chatbox",
    description="請輸入寵物症狀，系統會檢索相似案例並提供初步建議。",
    examples=[
        "我的狗一直嘔吐還有拉肚子",
        "我的貓一直抓耳朵，而且耳朵有臭味",
        "我的狗走路一跛一跛的"
    ]
)

demo.launch()