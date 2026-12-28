import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import WikipediaLoader


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("AVALAI_API_KEY", "")
MODEL = os.getenv("AVALAI_MODEL", "")
BASE_URL = "https://api.avalai.ir/v1"

if not API_KEY:
    raise ValueError(
        "AVALAI_API_KEY was not found. Check that your .env file "
        "is in the project root and contains AVALAI_API_KEY."
    )

llm = ChatOpenAI(
    api_key=API_KEY, # type: ignore
    base_url=BASE_URL,
    model=MODEL,
)

wikipedia_loader = WikipediaLoader(query="Paestum", load_max_docs=2)
wikipedia_docs = wikipedia_loader.load()

word_loader = Docx2txtLoader("Paestum/Paestum-Britannica.docx")
word_docs = word_loader.load()

pdf_loader = PyPDFLoader("Paestum/PaestumRevisited.pdf")
pdf_docs = pdf_loader.load()

txt_loader = TextLoader("Paestum/Paestum-Encyclopedia.txt")
txt_docs = txt_loader.load()

all_docs = wikipedia_docs + word_docs + pdf_docs + txt_docs

doc_summary_template = """
    Write a concise summary of the following text:{text} DOC SUMMARY:
"""
doc_summary_prompt = PromptTemplate.from_template(doc_summary_template)

doc_summary_chain = doc_summary_prompt | llm

refine_summary_template = """
Your must produce a final summary from the current refined summary
which has been generated so far and from the content of an additional document.
This is the current refined summary generated so far: {current_refined_summary}
This is the content of the additional document: {text}
Only use the content of the additional document if it is useful, 
otherwise return the current full summary as it is."""

refine_summary_prompt = PromptTemplate.from_template(refine_summary_template)

refine_chain = refine_summary_prompt | llm | StrOutputParser()

def refine_summary(docs):

    intermediate_steps = []
    current_refined_summary = ''

    for doc in docs:
        intermediate_step = {
            "current_refined_summary": current_refined_summary, 
            "text": doc.page_content
        }
        intermediate_steps.append(intermediate_step)
        
        current_refined_summary = refine_chain.invoke(intermediate_step)
        
    return {"final_summary": current_refined_summary,
            "intermediate_steps": intermediate_steps}


full_summary = refine_summary(all_docs)

print(full_summary)