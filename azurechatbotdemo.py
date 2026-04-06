import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential

load_dotenv()

# ==================== CONFIGURATION ====================
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "genai-azurelib2026")

# Azure AI Search Configuration
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX = os.getenv("AZURE_SEARCH_INDEX", "search-index")

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Azure GenAI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== STYLING ====================
st.markdown("""
    <style>
    .chat-container {
        display: flex;
        flex-direction: column;
        height: 100%;
    }
    .user-message {
        background-color: #E3F2FD;
        padding: 10px 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #1976D2;
        color: #1a1a1a;
    }
    .bot-message {
        background-color: #F5F5F5;
        padding: 10px 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
        color: #1a1a1a;
    }
    .info-box {
        background-color: #FFF3E0;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #FF9800;
        margin: 10px 0;
        color: #1a1a1a;
    }
    .search-result {
        background-color: #E8F5E9;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid #388E3C;
        color: #1a1a1a;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE ====================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    st.session_state.chain = None

# ==================== LANGCHAIN COMPONENTS ====================
@st.cache_resource
def get_llm():
    """Initialize Azure OpenAI LLM via LangChain"""
    try:
        return AzureChatOpenAI(
            azure_deployment=DEPLOYMENT_NAME,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_KEY,
            api_version="2024-02-15-preview",
            temperature=0.7,
            max_tokens=1000
        )
    except Exception as e:
        st.error(f"❌ Failed to initialize LLM: {e}")
        return None

@st.cache_resource
def get_search_client():
    """Get Azure Search client"""
    try:
        return SearchClient(
            endpoint=AZURE_SEARCH_ENDPOINT,
            index_name=AZURE_SEARCH_INDEX,
            credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY)
        )
    except Exception as e:
        st.error(f"❌ Failed to connect to Azure AI Search: {e}")
        return None

def search_knowledge_base(query, top_k=3):
    """Search Azure AI Search index for relevant documents"""
    search_client = get_search_client()
    if not search_client:
        return []
    
    try:
        # Hybrid search: kombiniert Keyword + Vector Search
        results = search_client.search(
            search_text=query,
            top=top_k,
            query_type="semantic",
            semantic_configuration_name="default",
            query_language="de"
        )
        
        documents = []
        for result in results:
            # Extract relevant fields from search result
            score = result["@search.score"]
            content = result.get("content", result.get("text", str(result)))
            documents.append({
                "page_content": content,
                "metadata": {"score": score}
            })
        
        return documents
    except Exception as e:
        # Fallback zu einfacher Suche wenn Semantic Search nicht funktioniert
        try:
            results = search_client.search(
                search_text=query,
                top=top_k
            )
            
            documents = []
            for result in results:
                score = result["@search.score"]
                content = result.get("content", result.get("text", str(result)))
                documents.append({
                    "page_content": content,
                    "metadata": {"score": score}
                })
            
            return documents
        except Exception as e2:
            st.warning(f"⚠️ Error searching knowledge base: {e2}")
            return []

@st.cache_resource
def get_rag_chain():
    """Create RAG chain using LangChain"""
    llm = get_llm()
    
    if not llm:
        return None
    
    try:
        # System prompt
        system_prompt = """Du bist ein hilfreicher Azure GenAI Experte.
Du antwortest auf Deutsch in einem freundlichen und professionellen Ton.
Nutze die bereitgestellten Informationen aus der Knowledge Base, wenn relevant.
Falls du die Antwort nicht weißt, sage ehrlich, dass du mehr Informationen brauchst.

Bereitgestellter Kontext:
{context}"""

        # Prompt template mit Chat History
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        # Custom RAG chain
        def rag_chain_func(inputs):
            query = inputs["input"]
            chat_history = inputs.get("chat_history", [])
            
            # Retrieve documents
            docs = search_knowledge_base(query, top_k=3)
            context = "\n\n".join([doc["page_content"] for doc in docs])
            
            # Format prompt
            formatted_prompt = prompt.format_messages(
                input=query,
                chat_history=chat_history,
                context=context
            )
            
            # Get response
            response = llm.invoke(formatted_prompt)
            
            return {
                "input": query,
                "chat_history": chat_history,
                "context": docs,
                "answer": response.content
            }
        
        return rag_chain_func
    except Exception as e:
        st.error(f"❌ Failed to create RAG Chain: {e}")
        return None

def get_ai_response(user_message):
    """Get response from RAG chain"""
    chain = get_rag_chain()
    if not chain:
        return "❌ AI service not available. Please check your Azure credentials."
    
    try:
        # Prepare chat history for LangChain
        chat_history = []
        for msg in st.session_state.messages[-6:]:  # Last 3 exchanges
            if msg["role"] == "user":
                chat_history.append(HumanMessage(content=msg["content"]))
            else:
                chat_history.append(AIMessage(content=msg["content"]))
        
        # Call chain
        response = chain({
            "input": user_message,
            "chat_history": chat_history
        })
        
        return response.get("answer", "❌ No response generated")
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ==================== MAIN UI ====================
st.title("🤖 Azure GenAI Chatbot mit LangChain")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    
    st.markdown("### 🔍 Azure AI Search")
    st.markdown(f"""
    **Index:** `{AZURE_SEARCH_INDEX}`
    **Service:** `myfirstrag2026`
    **Retriever:** Top 3 Results
    """)
    
    st.markdown("### 🧠 LangChain Config")
    st.markdown("""
    **Memory Type:** Conversation Buffer
    **Memory Size:** Last 5 exchanges
    **RAG Type:** Retrieval-Augmented Generation
    """)
    
    st.markdown("### 🤖 LLM Model")
    st.markdown(f"""
    **Deployment:** `{DEPLOYMENT_NAME}`
    **Temperature:** 0.7
    **Max Tokens:** 1000
    """)
    
    # Clear chat
    if st.button("🗑️ Clear Chat & Memory"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
    Diese Chat-Anwendung nutzt:
    - **LangChain** für RAG-Orchestrierung
    - **Azure OpenAI** (genai-azurelib2026)
    - **Azure AI Search** für Knowledge Retrieval
    
    Alle Daten bleiben privat in Azure!
    """)

# Main chat area
st.markdown("### 💬 Chat")

# Display chat history
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="user-message">
            <b>👤 Du:</b> {message['content']}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="bot-message">
            <b>🤖 Assistant:</b> {message['content']}
            </div>
            """, unsafe_allow_html=True)

# Input area
st.markdown("---")
col1, col2 = st.columns([5, 1])

with col1:
    user_input = st.text_input(
        "Deine Nachricht:",
        placeholder="Stelle eine Frage zu Azure GenAI...",
        key="user_input"
    )

with col2:
    send_button = st.button("📤 Senden", use_container_width=True)

# Process message
if send_button and user_input:
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })
    
    # Get AI response with spinner
    with st.spinner("🤔 LangChain verarbeitet deine Frage..."):
        ai_response = get_ai_response(user_input)
    
    # Add assistant message to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_response
    })
    
    st.rerun()

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888; font-size: 12px;">
    Azure GenAI Chat mit LangChain | Powered by Azure OpenAI, AI Search & LangChain
    </div>
    """,
    unsafe_allow_html=True
)
