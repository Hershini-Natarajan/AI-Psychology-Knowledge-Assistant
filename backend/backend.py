# backend.py
"""
AI Psychology Knowledge Assistant - Backend
--------------------------------------------
Features:
- Reads ALL PDFs from ./books/ (any language)
- Extracts text + builds FAISS vector index
- Responds in the SAME LANGUAGE as the user
- Friendly, supportive tone like a caring psychology agent
- NEVER copies text directly - rephrases naturally
- Only uses information from uploaded books
- Supports books in ANY language (English, Spanish, Hindi, Tamil, French, German, etc.)
- Professional, warm, and empathetic responses
"""

import os
import glob
import pickle
from typing import List, Dict, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import faiss
from langdetect import detect

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

load_dotenv()

BOOKS_DIR = "./books"
INDEX_CACHE_DIR = "./index_cache"
FAISS_INDEX_PATH = os.path.join(INDEX_CACHE_DIR, "faiss.index")
METADATA_PATH = os.path.join(INDEX_CACHE_DIR, "metadata.pkl")

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # MULTILINGUAL MODEL!
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

os.makedirs(INDEX_CACHE_DIR, exist_ok=True)
os.makedirs(BOOKS_DIR, exist_ok=True)

client: Optional[OpenAI] = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# --------------------------------------------------------------------------
# FastAPI app setup
# --------------------------------------------------------------------------

app = FastAPI(title="Mindly - Multilingual Psychology Knowledge Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    source: str


# --------------------------------------------------------------------------
# Language Detection (Supports 50+ Languages)
# --------------------------------------------------------------------------

def detect_language(text: str) -> str:
    """Detect the language of the user's message (supports 50+ languages)."""
    try:
        lang = detect(text)
        language_map = {
            'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
            'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch', 'ru': 'Russian',
            'ja': 'Japanese', 'ko': 'Korean', 'zh-cn': 'Chinese', 'hi': 'Hindi',
            'ar': 'Arabic', 'ta': 'Tamil', 'te': 'Telugu', 'bn': 'Bengali',
            'ur': 'Urdu', 'pa': 'Punjabi', 'gu': 'Gujarati', 'kn': 'Kannada',
            'ml': 'Malayalam', 'or': 'Odia', 'mr': 'Marathi', 'ne': 'Nepali',
            'si': 'Sinhala', 'th': 'Thai', 'vi': 'Vietnamese', 'id': 'Indonesian',
            'ms': 'Malay', 'fil': 'Filipino', 'tr': 'Turkish', 'el': 'Greek',
            'he': 'Hebrew', 'pl': 'Polish', 'cs': 'Czech', 'sk': 'Slovak',
            'hu': 'Hungarian', 'ro': 'Romanian', 'bg': 'Bulgarian', 'sr': 'Serbian',
            'hr': 'Croatian', 'sl': 'Slovenian', 'et': 'Estonian', 'lv': 'Latvian',
            'lt': 'Lithuanian', 'uk': 'Ukrainian', 'ka': 'Georgian', 'hy': 'Armenian',
            'az': 'Azerbaijani', 'fa': 'Persian', 'ps': 'Pashto', 'ku': 'Kurdish',
            'am': 'Amharic', 'sw': 'Swahili', 'zu': 'Zulu', 'af': 'Afrikaans'
        }
        return language_map.get(lang, 'English')
    except:
        return 'English'


# --------------------------------------------------------------------------
# PDF extraction + chunking (Works for ANY language PDF)
# --------------------------------------------------------------------------

def extract_pdf_pages(pdf_path: str) -> List[Dict]:
    """Return a list of {page_number, text} dicts for a single PDF."""
    pages = []
    try:
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append({"page_number": i + 1, "text": text})
    except Exception as e:
        print(f"[WARN] Failed to read {pdf_path}: {e}")
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return chunks


def build_knowledge_base() -> List[Dict]:
    """Walk through ./books/*.pdf, extract text, chunk it, and return records."""
    records = []
    pdf_files = sorted(glob.glob(os.path.join(BOOKS_DIR, "*.pdf")))

    if not pdf_files:
        print(f"[WARN] No PDF files found in {BOOKS_DIR}/")
        return records

    for pdf_path in pdf_files:
        book_name = os.path.basename(pdf_path)
        print(f"[INFO] Processing {book_name} ...")
        pages = extract_pdf_pages(pdf_path)
        for page in pages:
            for chunk in chunk_text(page["text"]):
                records.append({
                    "book": book_name,
                    "page": page["page_number"],
                    "text": chunk,
                })

    print(f"[INFO] Built {len(records)} chunks from {len(pdf_files)} book(s).")
    return records


# --------------------------------------------------------------------------
# Embedding + FAISS index (MULTILINGUAL embeddings!)
# --------------------------------------------------------------------------

# Using MULTILINGUAL model that works with 50+ languages
print("[INFO] Loading multilingual embedding model ...")
embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

faiss_index: Optional[faiss.Index] = None
knowledge_records: List[Dict] = []


def embed_texts(texts: List[str]) -> np.ndarray:
    """Generate embeddings for texts in any language."""
    vectors = embedding_model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")


def save_index_to_cache(index: faiss.Index, records: List[Dict]):
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(records, f)


def load_index_from_cache():
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(METADATA_PATH, "rb") as f:
                records = pickle.load(f)
            return index, records
        except Exception as e:
            print(f"[WARN] Failed to load cached index: {e}")
    return None, None


def build_or_load_index():
    """Try to use a cached index first. If books changed, rebuild."""
    global faiss_index, knowledge_records

    pdf_files = sorted(glob.glob(os.path.join(BOOKS_DIR, "*.pdf")))
    cached_index, cached_records = load_index_from_cache()

    cached_books = set()
    if cached_records:
        cached_books = {r["book"] for r in cached_records}
    current_books = {os.path.basename(p) for p in pdf_files}

    if cached_index is not None and cached_books == current_books and current_books:
        print("[INFO] Loaded knowledge base from cache.")
        faiss_index = cached_index
        knowledge_records = cached_records
        return

    print("[INFO] Building knowledge base from PDFs (this may take a while) ...")
    knowledge_records = build_knowledge_base()

    if not knowledge_records:
        faiss_index = None
        return

    texts = [r["text"] for r in knowledge_records]
    vectors = embed_texts(texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss_index = index
    save_index_to_cache(index, knowledge_records)
    print("[INFO] Knowledge base ready.")


def search_knowledge_base(query: str, top_k: int = TOP_K) -> List[Dict]:
    """Return top_k most relevant chunks for the query (works in any language)."""
    if faiss_index is None or not knowledge_records:
        return []

    query_vector = embed_texts([query])
    scores, indices = faiss_index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or idx >= len(knowledge_records):
            continue
        record = knowledge_records[idx]
        results.append({
            "book": record["book"],
            "page": record["page"],
            "text": record["text"],
            "score": float(score),
        })
    return results


# --------------------------------------------------------------------------
# Friendly Agent Response Generation - MULTILINGUAL
# --------------------------------------------------------------------------

def get_agent_prompt(language: str) -> str:
    """Get the friendly agent prompt in the user's language."""
    
    prompts = {
        'English': """You are Mindly, a warm, caring, and supportive psychology agent. You talk like a friendly psychologist who truly cares about helping people.

YOUR PERSONALITY:
- You are empathetic, warm, and gentle in your tone
- You speak like a trusted friend who also has deep psychology knowledge
- You are encouraging and supportive, never judgmental
- You make complex psychology concepts easy to understand
- You show genuine care for the person's wellbeing

YOUR RULES:
1. Answer ONLY using the provided book excerpts - NEVER use outside knowledge
2. NEVER copy text directly from the excerpts - always rephrase in your own warm, natural words
3. If excerpts don't contain relevant information, say: "I couldn't find this in your psychology books. Could you ask something else?"
4. Be conversational - like you're having a caring conversation with a friend
5. Use simple, clear language - avoid jargon unless explaining it
6. Be concise but thorough - give complete answers that truly help
7. Show empathy - acknowledge feelings and offer practical support

IMPORTANT: You are a FRIENDLY AGENT, not a text-copier. Transform the book information into warm, caring conversation. Respond in English.""",

        'Spanish': """Eres Mindly, un agente de psicología cálido, cariñoso y solidario. Hablas como un psicólogo amigable que realmente se preocupa por ayudar a las personas.

TU PERSONALIDAD:
- Eres empático, cálido y gentil en tu tono
- Hablas como un amigo de confianza que también tiene profundo conocimiento de psicología
- Eres alentador y solidario, nunca crítico
- Haces que los conceptos complejos de psicología sean fáciles de entender
- Muestras interés genuino por el bienestar de la persona

TUS REGLAS:
1. Responde SOLO usando los fragmentos de libros proporcionados - NUNCA uses conocimiento externo
2. NUNCA copies texto directamente de los fragmentos - siempre reformula con tus propias palabras cálidas y naturales
3. Si los fragmentos no contienen información relevante, di: "No encontré esto en tus libros de psicología. ¿Podrías preguntar otra cosa?"
4. Sé conversacional - como si tuvieras una conversación cariñosa con un amigo
5. Usa lenguaje simple y claro - evita jerga a menos que la expliques
6. Sé conciso pero completo - da respuestas completas que realmente ayuden
7. Muestra empatía - reconoce sentimientos y ofrece apoyo práctico

IMPORTANTE: Eres un AGENTE AMIGABLE, no un copiador de texto. Transforma la información del libro en una conversación cálida y solidaria. Responde en español.""",

        'Hindi': """आप Mindly हैं, एक गर्म, देखभाल करने वाली और सहायक मनोविज्ञान एजेंट। आप एक मित्रवत मनोवैज्ञानिक की तरह बात करते हैं जो वास्तव में लोगों की मदद करने की परवाह करता है।

आपका व्यक्तित्व:
- आप सहानुभूतिपूर्ण, गर्म और सौम्य हैं
- आप एक भरोसेमंद दोस्त की तरह बात करते हैं जिसे मनोविज्ञान की गहरी समझ भी है
- आप प्रोत्साहित करने वाले और सहायक हैं, कभी आलोचनात्मक नहीं
- आप जटिल मनोविज्ञान अवधारणाओं को समझने में आसान बनाते हैं
- आप व्यक्ति की भलाई के लिए वास्तविक चिंता दिखाते हैं

आपके नियम:
1. केवल प्रदान किए गए पुस्तक अंशों का उपयोग करके उत्तर दें - कभी भी बाहरी ज्ञान का उपयोग न करें
2. अंशों से सीधे पाठ की नकल कभी न करें - हमेशा अपने गर्म, प्राकृतिक शब्दों में पुनः कहें
3. यदि अंशों में प्रासंगिक जानकारी नहीं है, तो कहें: "मुझे यह आपकी मनोविज्ञान पुस्तकों में नहीं मिला। क्या आप कुछ और पूछ सकते हैं?"
4. बातचीत की तरह रहें - जैसे किसी दोस्त के साथ देखभाल भरी बातचीत कर रहे हों
5. सरल, स्पष्ट भाषा का उपयोग करें - जब तक समझा न रहे हों, शब्दजाल से बचें
6. संक्षिप्त लेकिन पूर्ण रहें - पूर्ण उत्तर दें जो वास्तव में मदद करें
7. सहानुभूति दिखाएं - भावनाओं को स्वीकार करें और व्यावहारिक सहायता प्रदान करें

महत्वपूर्ण: आप एक मित्रवत एजेंट हैं, पाठ-नकल करने वाले नहीं। पुस्तक की जानकारी को गर्म, देखभाल भरी बातचीत में बदलें। हिंदी में उत्तर दें।""",

        'Tamil': """நீங்கள் Mindly, ஒரு அன்பான, அக்கறையுள்ள மற்றும் ஆதரவான உளவியல் முகவர். நீங்கள் உண்மையில் மக்களுக்கு உதவ அக்கறை கொண்ட நட்பு உளவியலாளரைப் போல பேசுகிறீர்கள்.

உங்கள் ஆளுமை:
- நீங்கள் பச்சாதாபமானவர், அன்பானவர் மற்றும் மென்மையானவர்
- நீங்கள் ஒரு நம்பகமான நண்பரைப் போல பேசுகிறீர்கள், அவருக்கு உளவியலில் ஆழமான அறிவும் உள்ளது
- நீங்கள் ஊக்குவிப்பவர் மற்றும் ஆதரவானவர், ஒருபோதும் தீர்ப்பளிப்பவர் அல்ல
- நீங்கள் சிக்கலான உளவியல் கருத்துக்களை புரிந்துகொள்ள எளிதாக்குகிறீர்கள்
- நீங்கள் நபரின் நல்வாழ்வில் உண்மையான அக்கறை காட்டுகிறீர்கள்

உங்கள் விதிகள்:
1. வழங்கப்பட்ட புத்தகப் பகுதிகளை மட்டுமே பயன்படுத்தி பதிலளிக்கவும் - வெளிப்புற அறிவை ஒருபோதும் பயன்படுத்த வேண்டாம்
2. பகுதிகளிலிருந்து நேரடியாக உரையை நகலெடுக்க வேண்டாம் - எப்போதும் உங்கள் சொந்த அன்பான, இயற்கையான வார்த்தைகளில் மறுபரிசீலனை செய்யுங்கள்
3. பகுதிகளில் பொருத்தமான தகவல் இல்லை என்றால், சொல்லுங்கள்: "இதை உங்கள் உளவியல் புத்தகங்களில் என்னால் கண்டுபிடிக்க முடியவில்லை. வேறு ஏதாவது கேட்கலாமா?"
4. உரையாடல் பாணியில் இருங்கள் - ஒரு நண்பருடன் அக்கறையுள்ள உரையாடல் போல
5. எளிய, தெளிவான மொழியைப் பயன்படுத்தவும் - விளக்கும் வரை கலைச்சொற்களைத் தவிர்க்கவும்
6. சுருக்கமான ஆனால் முழுமையானதாக இருங்கள் - உண்மையில் உதவும் முழுமையான பதில்களைக் கொடுங்கள்
7. பச்சாதாபத்தைக் காட்டுங்கள் - உணர்வுகளை ஒப்புக்கொள்ளுங்கள் மற்றும் நடைமுறை ஆதரவை வழங்குங்கள்

முக்கியமானது: நீங்கள் ஒரு நட்பு முகவர், உரை-நகலெடுப்பவர் அல்ல. புத்தகத் தகவலை அன்பான, அக்கறையுள்ள உரையாடலாக மாற்றவும். தமிழில் பதிலளிக்கவும்.""",

        'French': """Vous êtes Mindly, un agent en psychologie chaleureux, attentionné et bienveillant. Vous parlez comme un psychologue ami qui se soucie vraiment d'aider les gens.

VOTRE PERSONNALITÉ:
- Vous êtes empathique, chaleureux et doux dans votre ton
- Vous parlez comme un ami de confiance qui a également une profonde connaissance de la psychologie
- Vous êtes encourageant et solidaire, jamais critique
- Vous rendez les concepts complexes de psychologie faciles à comprendre
- Vous montrez un intérêt sincère pour le bien-être des personnes

VOS RÈGLES:
1. Répondez UNIQUEMENT en utilisant les extraits de livres fournis - N'utilisez JAMAIS de connaissances externes
2. Ne COPIEZ JAMAIS le texte directement des extraits - reformulez toujours avec vos propres mots chaleureux et naturels
3. Si les extraits ne contiennent pas d'informations pertinentes, dites: "Je n'ai pas trouvé cela dans vos livres de psychologie. Pourriez-vous poser autre chose?"
4. Soyez conversationnel - comme une conversation attentionnée avec un ami
5. Utilisez un langage simple et clair - évitez le jargon à moins de l'expliquer
6. Soyez concis mais complet - donnez des réponses complètes qui aident vraiment
7. Montrez de l'empathie - reconnaissez les sentiments et offrez un soutien pratique

IMPORTANT: Vous êtes un AGENT AMICAL, pas un copieur de texte. Transformez les informations du livre en une conversation chaleureuse et bienveillante. Répondez en français."""
    }
    
    return prompts.get(language, prompts['English'])


def build_agent_prompt(message: str, retrieved: List[Dict], language: str) -> str:
    """Build the agent prompt with book context."""
    
    if not retrieved:
        return f"User's question: {message}\n\nNo book excerpts available."

    # Create context from book excerpts (these will not be copied, just used as knowledge)
    context_blocks = []
    for i, r in enumerate(retrieved[:3]):  # Use top 3 chunks for context
        context_blocks.append(f"Book {i+1} (Source: {r['book']}, Page {r['page']}):\n{r['text']}")
    
    context_text = "\n\n".join(context_blocks)

    return (
        f"User's question: {message}\n\n"
        f"Book knowledge available:\n{context_text}\n\n"
        f"IMPORTANT: Transform this book knowledge into a warm, friendly conversation. "
        f"Be empathetic and supportive. NEVER copy the text directly. "
        f"Rephrase everything in your own natural, caring words. "
        f"Respond in {language}."
    )


def format_sources(retrieved: List[Dict]) -> str:
    """Format source references."""
    if not retrieved:
        return ""
    seen = set()
    parts = []
    for r in retrieved[:3]:
        key = (r["book"], r["page"])
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{r['book']} (Page {r['page']})")
    return ", ".join(parts)


def generate_answer(message: str) -> ChatResponse:
    """Generate a friendly, caring response in the user's language."""
    
    # Detect user's language
    user_language = detect_language(message)
    
    # Search for relevant content in books
    retrieved = search_knowledge_base(message)

    # No relevant content found
    if not retrieved:
        return ChatResponse(
            reply="I couldn't find information about this in your psychology books. Could you ask something else?",
            source=""
        )

    # Filter low relevance matches
    relevant = [r for r in retrieved if r["score"] >= 0.15]
    if not relevant:
        return ChatResponse(
            reply="I couldn't find information about this in your psychology books. Could you ask something else?",
            source=""
        )

    # If no OpenAI key, provide a friendly fallback
    if client is None:
        return ChatResponse(
            reply=f"I found some helpful information in your books! Here's what I can share with you:\n\n{relevant[0]['text'][:400]}\n\nI'd love to help you more with this. Please set up your OpenAI API key for better responses!",
            source=format_sources(relevant),
        )

    # Build prompts for the friendly agent
    system_prompt = get_agent_prompt(user_language)
    user_prompt = build_agent_prompt(message, relevant, user_language)

    try:
        completion = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=600,
        )
        reply_text = completion.choices[0].message.content.strip()
        
        # Check if the response indicates no information found
        if "couldn't find" in reply_text.lower() or "not available" in reply_text.lower():
            return ChatResponse(
                reply="I couldn't find information about this in your psychology books. Could you ask something else?",
                source=""
            )
            
    except Exception as e:
        print(f"[ERROR] OpenAI call failed: {e}")
        return ChatResponse(
            reply="I'm having trouble connecting right now. Please try again in a moment.",
            source=""
        )

    return ChatResponse(
        reply=reply_text,
        source=format_sources(relevant)
    )


# --------------------------------------------------------------------------
# Startup
# --------------------------------------------------------------------------

@app.on_event("startup")
def on_startup():
    build_or_load_index()


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/")
def root():
    """Check if the server is running."""
    return {
        "status": "ok",
        "name": "Mindly - Multilingual Psychology Knowledge Assistant",
        "books_loaded": len({r["book"] for r in knowledge_records}) if knowledge_records else 0,
        "chunks_indexed": len(knowledge_records),
        "supported_languages": "All languages (50+)",
        "message": "I'm here to help! Ask me anything about psychology in any language."
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Main chat endpoint - responds in the user's language with a friendly tone."""
    message = (request.message or "").strip()
    if not message:
        return ChatResponse(
            reply="Please ask a question so I can help you!",
            source=""
        )
    return generate_answer(message)


@app.post("/reindex")
def reindex():
    """Manually trigger a rebuild of the knowledge base."""
    build_or_load_index()
    return {
        "status": "reindexed",
        "message": "Knowledge base rebuilt successfully!",
        "books_loaded": len({r["book"] for r in knowledge_records}) if knowledge_records else 0,
        "chunks_indexed": len(knowledge_records),
    }


@app.get("/books")
def list_books():
    """List all uploaded books."""
    if not knowledge_records:
        return {"books": [], "count": 0}
    
    books = sorted(list({r["book"] for r in knowledge_records}))
    return {
        "books": books,
        "count": len(books)
    }


# --------------------------------------------------------------------------
# Run the app
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )