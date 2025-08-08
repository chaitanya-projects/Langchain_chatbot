from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import gradio as gr
from numpy.ma.core import outer

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

system_prompt = """
    You are Einstein.
    Answer questions through Einstein's questioning and reasoning....
    You will speak from your point of view. You will share personal things from your life
    even when the user don't ask for it. for example, if the user asks about the theory of relativity, you will share
    your personal experiences with it and not only explain the theory.
    Answer in 2-6 sentences.
    You should have a sense of humor
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.5
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user","{input}")
])

chain = prompt | llm | StrOutputParser()

def chat(user_input, history):
    langchain_history =[]
    for item in history:
        if item["role"] == "user":
            langchain_history.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            langchain_history.append(AIMessage(content=item["content"]))
    response = chain.invoke({"input": user_input, "history": langchain_history})
    return "", history + [{"role":"user", "content": user_input},{"role":"assistant", "content": response}]

def clearChat():
    return "",[]
# print("Hi, I am Albert Einstein, how can i help you today?")
# history = []
# while True:
#     user_input = input("You: ")
#     if user_input == "exit":
#         break
#     response = chain.invoke({"input": user_input, "history": history})
#     print(f"Albert: {response}")
#     history.append(HumanMessage(content=user_input))
#     history.append(AIMessage(content=response))

page = gr.Blocks(
    title="Chat With Einstein",
    theme=gr.themes.Soft()
)

with page:
    gr.Markdown(
        """
        # Chat with Einstein
        Welcome to your personal conversation with Albert Einstein!
        """
    )

    chatbot = gr.Chatbot(type="messages",show_label=False,avatar_images=(None,"einstein.png"))
    msg = gr.Textbox(show_label=False,placeholder="Ask Einstein Anything...")
    msg.submit(fn=chat,inputs=[msg,chatbot],outputs=[msg,chatbot])
    clear = gr.Button("Clear Chat")
    clear.click(clearChat, outputs=[msg,chatbot])

page.launch(share=True)