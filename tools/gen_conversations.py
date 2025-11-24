import asyncio

from langgraph_sdk import get_client
from langsmith import Client as LangSmithClient
client = get_client(url="http://ai-agent-chat.vcxdemo.app", api_key="456789123789132Chatbot")

# LangSmith Client (Cần set env LANGCHAIN_API_KEY)
ls_client = LangSmithClient()


async def get_system_prompt_from_trace(thread_id):
    # 1. Lấy run mới nhất của thread đó từ LangGraph
    runs = await client.runs.list(thread_id=thread_id, limit=1)
    if not runs:
        print("Không tìm thấy lần chạy nào cho thread này.")
        return None

    latest_run = runs[0]
    run_id = latest_run['run_id']

    # 2. Dùng LangSmith SDK để quét các bước con (child runs) của lần chạy này
    # Chúng ta tìm run có type là 'llm' hoặc 'chat_model' (nơi thực sự gọi OpenAI/Model)
    try:
        # Lấy tất cả các bước con thuộc về run_id này
        child_runs = ls_client.list_runs(
            trace_id=run_id,  # Thông thường trace_id trùng run_id ở root, hoặc nằm trong metadata
            run_type="llm"  # Chỉ tìm các bước gọi LLM
        )

        # Duyệt qua các lần gọi LLM (thường chỉ có 1 hoặc vài lần)
        for child in child_runs:
            # child.inputs chính là thứ thực sự được gửi cho OpenAI
            # Nó chứa full context: System Prompt + Chat History
            inputs = child.inputs

            messages = inputs.get("messages", [])

            # Tìm message có type là system hoặc role là system
            for msg in messages:
                # LangSmith lưu message dưới dạng dict hoặc object
                # Cần handle cả 2 trường hợp
                msg_role = ""
                msg_content = ""

                if isinstance(msg, dict):
                    msg_role = msg.get("id", [])[-1] if "id" in msg else msg.get(
                        "role")  # id: ['langchain', 'schema', 'SystemMessage']
                    msg_type = msg.get("type")
                    msg_content = msg.get("kwargs", {}).get("content") or msg.get("content")

                    # Check kỹ xem có phải system message không
                    if msg_type == "system" or msg_role == "system" or "SystemMessage" in str(msg.get("id", [])):
                        return msg_content

    except Exception as e:
        print(f"Lỗi khi truy xuất LangSmith: {e}")
        # Fallback: Nếu run_id trong LangGraph không phải là trace_id gốc
        # Bạn có thể cần inspect `latest_run` metadata để tìm trace_id thực sự.
        pass

    return None


async def main():
    # Tìm thử 1 thread để test
    threads = await client.threads.search(limit=5)

    for thread in threads:
        t_id = thread['thread_id']
        print(f"--- Đang kiểm tra thread: {t_id} ---")

        sys_prompt = await get_system_prompt_from_trace(t_id)

        if sys_prompt:
            print(f"✅ TÌM THẤY SYSTEM PROMPT:\n{sys_prompt[:200]}...")  # In 200 ký tự đầu
            break  # Tìm thấy rồi thì dừng, vì system prompt thường giống nhau
        else:
            print("❌ Không tìm thấy System Prompt trong trace này (có thể do chưa gọi LLM).")


if __name__ == "__main__":
    asyncio.run(main())