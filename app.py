import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.tools import DuckDuckGoSearchRun
from langchain.chains.llm import LLMChain

# --- 1. Main App Setup ---
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 RAG Chatbot with Web Search Fallback")
st.write("Ask questions about your document. If I can't find the answer, I'll ask for permission to search the web.")

# --- 2. Initialize Session State ---
# This is crucial for Streamlit to persist objects across user interactions.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "search_tool" not in st.session_state:
    st.session_state.search_tool = DuckDuckGoSearchRun()
if "pending_search_prompt" not in st.session_state:
    st.session_state.pending_search_prompt = None

# --- 3. Function to Initialize RAG Components ---
@st.cache_resource(show_spinner=True)
def initialize_rag_components():
    """
    Initializes and caches the RAG components (LLM, Embeddings, Vector Store, Chains)
    to avoid re-running on each user interaction.
    """
    with st.spinner("Initializing RAG components... This may take a moment."):
        load_dotenv()
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            st.error("GOOGLE_API_KEY not found. Please set it in your .env file.")
            st.stop()

        # --- RAG Configuration ---
        pdf_path = "bank_pdf.pdf"
        persist_directory = "./chroma_db"
        no_match_response_text = "I don't have enough information in my knowledge base to answer that."

        # Check if the PDF file exists
        if not os.path.exists(pdf_path):
            st.error(f"The file '{pdf_path}' was not found. Please make sure it's in the same directory as the script.")
            st.stop()

        # --- Load or Create Vector Store ---
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)

        if not os.path.exists(persist_directory):
            st.write("Creating new vector store from PDF...")
            loader = PyPDFLoader(file_path=pdf_path)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
            chunks = text_splitter.split_documents(documents)
            vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=persist_directory)
            st.success("Vector store created and saved successfully!")
        else:
            st.write("Loading existing vector store...")
            vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
            st.success("Vector store loaded.")

        # --- LLM and Memory ---
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.2, google_api_key=google_api_key)
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")

        # --- RAG Prompt Template ---
        prompt_template = f"""
        You are a detailed and thorough assistant who answers questions based on a provided document.
        Your goal is to provide a comprehensive and easy-to-understand answer.

        Use the following pieces of context to answer the question at the end.
        Your answer must be based *only* on the context provided.

        Structure your answer in the following way:
        1. Start with a direct answer to the question.
        2. Elaborate on the answer with all relevant details, examples, and supporting information found in the context.
        3. Use bullet points or numbered lists if it helps to clarify complex information.

        If you don't know the answer from the context, you MUST respond with the exact phrase: "{no_match_response_text}"

        Chat History:
        {{chat_history}}

        Context:
        {{context}}

        Question: {{question}}

        Answer:
        """
        qa_chain_prompt = PromptTemplate.from_template(prompt_template)

        # --- Conversational Retrieval Chain ---
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            memory=memory,
            combine_docs_chain_kwargs={"prompt": qa_chain_prompt},
            return_source_documents=True
        )
        return qa_chain, no_match_response_text, llm

# --- 4. Initialize Components and Cache ---
# This runs only once at the start or when the cache is cleared.
if st.session_state.qa_chain is None:
    result = initialize_rag_components()
    if result:
        st.session_state.qa_chain, st.session_state.no_match_response, st.session_state.llm = result

# --- 5. Display Chat History ---
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# --- 6. Handle User Input ---
if prompt := st.chat_input("Ask a question about the document..."):
    # Display user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # Process with RAG chain
    try:
        if st.session_state.qa_chain:
            with st.spinner("Searching the document..."):
                rag_result = st.session_state.qa_chain.invoke({"question": prompt})
                rag_answer = rag_result['answer'].strip()

                # --- Fallback Logic ---
                if st.session_state.no_match_response in rag_answer:
                    st.session_state.pending_search_prompt = prompt
                    with st.chat_message("assistant"):
                        st.write("I couldn't find an answer in the document. Would you like me to search the internet for you?")
                        # This message is also added to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": "I couldn't find an answer in the document. Would you like me to search the internet for you?"
                        })
                else:
                    # Found answer in RAG, display it
                    with st.chat_message("assistant"):
                        st.write(rag_answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": rag_answer})

    except Exception as e:
        st.error(f"An error occurred: {e}")

# --- 7. Handle Pending Web Search ---
if st.session_state.pending_search_prompt:
    col1, col2, col3 = st.columns([1, 1, 5])
    with col1:
        if st.button("✅ Yes, search the web", key="yes_search"):
            prompt_to_search = st.session_state.pending_search_prompt
            st.session_state.pending_search_prompt = None # Clear the pending state

            with st.spinner("Searching the web and summarizing..."):
                # 1. Search the web
                raw_search_results = st.session_state.search_tool.run(prompt_to_search)

                # 2. Summarize the results with an LLM
                summarization_prompt_template = """
                You are an expert researcher. A user asked the following question: "{question}"
                The following information was found from a web search:
                ---
                {search_results}
                ---
                Based on the search results, provide a detailed and comprehensive answer to the user's original question.
                Explain the key points clearly and include any relevant supporting details.
                Organize the information logically for easy understanding.
                """
                summarization_prompt = PromptTemplate(
                    template=summarization_prompt_template,
                    input_variables=["question", "search_results"]
                )
                summarization_chain = LLMChain(llm=st.session_state.llm, prompt=summarization_prompt)
                final_answer = summarization_chain.invoke({
                    "question": prompt_to_search,
                    "search_results": raw_search_results
                })['text']

                # 3. Display final answer
                with st.chat_message("assistant"):
                    st.write(final_answer)
                st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
                st.rerun() # Rerun to clear the buttons

    with col2:
        if st.button(" No, thanks", key="no_search"):
            st.session_state.pending_search_prompt = None # Clear the pending state
            with st.chat_message("assistant"):
                st.write("Okay, let me know if you have any other questions!")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": "Okay, let me know if you have any other questions!"
                })
            st.rerun() # Rerun to clear the buttons
