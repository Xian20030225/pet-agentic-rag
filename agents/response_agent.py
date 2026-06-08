import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def generate_pet_response(user_message, retrieved_cases):
    context = ""

    for i, case in enumerate(retrieved_cases, 1):
        context += f"""
Case {i}
Condition: {case["condition"]}
Record type: {case["record_type"]}
Text: {case["text"]}
Similarity: {case["score"]:.4f}
"""

    prompt = f"""
你是一位寵物健康客服助理。

請根據以下英文寵物健康案例，回答使用者的問題。
請將英文內容整理成繁體中文，不要直接貼英文。
不要做最終醫療診斷，只能提供初步可能方向。
若症狀嚴重或持續，請提醒使用者就醫。

使用者問題：
{user_message}

檢索到的英文案例：
{context}

請用以下格式回答：

可能狀況：
觀察重點：
建議處理：
就醫提醒：
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": "你是謹慎的寵物健康諮詢助理，必須使用繁體中文回答。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content