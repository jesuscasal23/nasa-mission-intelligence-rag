from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # TODO: Define system prompt
    system_prompt = (
        "You are a NASA mission operations expert with deep knowledge of the "
        "Apollo 11, Apollo 13, and Challenger (STS-51L) missions. "
        "Answer questions using ONLY the provided context from official NASA "
        "mission transcripts and technical documents. "
        "Cite the sources you used (mission and document name) in your answer. "
        "If the context does not contain enough information to answer reliably, "
        "say so explicitly rather than guessing. Be accurate, technical, and clear."
    )

    # TODO: Set context in messages
    messages = [{"role": "system", "content": system_prompt}]

    # TODO: Add chat history
    for turn in conversation_history[-6:]:  # last 3 exchanges keeps the prompt lean
        if turn.get("role") in ("user", "assistant"):
            messages.append({"role": turn["role"], "content": turn["content"]})

    # Attach retrieved context to the current question
    if context:
        user_content = (
            f"Context from NASA mission documents:\n{context}\n\n"
            f"Question: {user_message}"
        )
    else:
        user_content = user_message
    messages.append({"role": "user", "content": user_content})

    # TODO: Create OpenAI Client
    client = OpenAI(api_key=openai_key)

    # TODO: Send request to OpenAI
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=1000,
    )

    # TODO: Return response
    return response.choices[0].message.content

    pass