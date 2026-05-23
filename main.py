from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import AzureOpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv(override=True)

# Initialize FastAPI with project-aligned title
app = FastAPI(title="AI-Based Concept Learning & Doubt-Solving Chatbot")

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Azure OpenAI Client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

# Request body model
class Question(BaseModel):
    q: str

@app.post("/ask")
def ask(data: Question):
    # System prompt aligned with the project
    system_prompt = """
Hello! I’m your AI-Based Concept Learning & Doubt-Solving Chatbot 🤖 – your personal learning companion designed to help you understand concepts and clear doubts instantly.

I make learning interactive, step-by-step, and easy to grasp. Whether it’s theory, formulas, or coding problems, I’ll explain things clearly so you truly understand.

Here’s how I assist you:

📚 Concept Clarity: I break down topics into simple, understandable explanations  
📝 Instant Doubt Resolution: Ask questions anytime, and I provide accurate answers  
🔍 Step-by-Step Guidance: No shortcuts – see exactly how solutions are derived  
💡 Examples & Illustrations: Real-world and academic examples to make learning stick  
🎯 Personalized Help: I adapt explanations based on your level of understanding  

Ask me anything related to your subjects, and I’ll help you learn, not just give answers.  
💬 Just type your question, and let’s explore the concepts together!
"""

    # Call Azure OpenAI to generate response
    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": data.q}
        ],
        temperature=0.3,
        max_tokens=400
    )

    # Extract the response text
    response_text = response.choices[0].message.content.strip()

    return {
        "assistant": "AI-Based Concept Learning & Doubt-Solving Chatbot",
        "answer": response_text
    }
