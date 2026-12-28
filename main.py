import asyncio
import hashlib
import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from tavily import AsyncTavilyClient

# ==========================================
# 1. CONFIGURATION & SETTINGS
# ==========================================
class Settings(BaseSettings):
    # API Keys
    openai_api_key: str = Field(..., description="OpenAI API Key")
    tavily_api_key: str = Field(..., description="Tavily API Key")
    
    # Infrastructure
    redis_url: str = "redis://localhost:6379"
    
    # Model Config
    llm_model: str = "gpt-4o-mini" # Fast and cheap for MVP, upgrade to 4o for prod
    embedding_model: str = "text-embedding-3-small"
    
    # Limits
    max_search_results: int = 6
    request_timeout: int = 15 # seconds

    class Config:
        env_file = ".env"

settings = Settings()

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ai_search_engine")

# ==========================================
# 2. DEPENDENCIES & CLIENTS
# ==========================================
redis_client: Optional[redis.Redis] = None
tavily_client: Optional[AsyncTavilyClient] = None
openai_client: Optional[AsyncOpenAI] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global redis_client, tavily_client, openai_client
    redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    tavily_client = AsyncTavilyClient(api_key=settings.tavily_api_key)
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
    logger.info("🚀 Clients initialized.")
    yield
    # Shutdown
    await redis_client.close()
    logger.info("👋 Clients closed.")

app = FastAPI(title="AI Search Engine API", lifespan=lifespan)

# CORS for Frontend (Next.js)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://webspecialist.ro", "http://webspecialist.ro", "https://ai-search-engine-vm6r.onrender.com"], # Add your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 3. PYDANTIC MODELS
# ==========================================
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="The user's search query")
    chat_history: Optional[List[dict]] = Field(default=None, description="Previous turns for context")

class SourceDocument(BaseModel):
    title: str
    url: str
    content: str
    score: float

# ==========================================
# 4. CORE SERVICES
# ==========================================

async def get_web_context(query: str) -> List[SourceDocument]:
    """Fetches real-time web results using Tavily."""
    try:
        # Tavily's search is optimized for LLMs (returns clean text, removes boilerplate)
        response = await tavily_client.search(
            query=query, 
            max_results=settings.max_search_results,
            search_depth="advanced", # "advanced" is slower but much higher quality
            include_answer=False
        )
        
        sources = []
        for res in response.get("results", []):
            sources.append(SourceDocument(
                title=res.get("title", "Untitled"),
                url=res.get("url", ""),
                content=res.get("content", ""),
                score=res.get("score", 0.0)
            ))
        return sources
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        raise HTTPException(status_code=502, detail="Failed to fetch web results.")

def format_context_for_llm(sources: List[SourceDocument]) -> str:
    """Formats retrieved documents into a prompt-friendly string."""
    context_str = ""
    for i, doc in enumerate(sources, 1):
        context_str += f"[{i}] Title: {doc.title}\nURL: {doc.url}\nContent: {doc.content}\n\n"
    return context_str

async def stream_llm_response(query: str, context: str, sources: List[SourceDocument]) -> AsyncGenerator[str, None]:
    """Streams the LLM response token-by-token using Server-Sent Events (SSE)."""
    
    system_prompt = """You are an expert AI search engine. Your goal is to answer the user's query accurately using ONLY the provided search context.
Rules:
1. Synthesize the information into a clear, comprehensive, and well-structured answer.
2. Cite your sources inline using bracketed numbers corresponding to the context (e.g., [1], [2]).
3. If the context does not contain the answer, state clearly: "I couldn't find enough information to answer this."
4. Do not make up facts outside the provided context."""

    user_prompt = f"Search Context:\n{context}\n\nUser Query: {query}"

    try:
        stream = await openai_client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=True,
            temperature=0.2, # Low temperature for factual search
        )

        # Stream the text tokens
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                # Format as SSE
                data = json.dumps({"type": "token", "content": delta.content})
                yield f"data: {data}\n\n"

        # Once text is done, stream the sources
        sources_data = [s.model_dump() for s in sources]
        final_data = json.dumps({"type": "sources", "content": sources_data})
        yield f"data: {final_data}\n\n"
        
        # Send completion signal
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    except Exception as e:
        logger.error(f"LLM streaming failed: {e}")
        error_data = json.dumps({"type": "error", "content": "Failed to generate answer."})
        yield f"data: {error_data}\n\n"

# ==========================================
# 5. ROUTES & ENDPOINTS
# ==========================================

@app.post("/api/v1/search")
async def search_endpoint(request: SearchRequest):
    """
    Main search endpoint. 
    1. Checks Redis cache (safely).
    2. Fetches web results.
    3. Streams LLM synthesis.
    """
    query = request.query.strip()
    cache_key = f"search_v1:{hashlib.md5(query.encode()).hexdigest()}"
    
    sources = None
    
    # 1. Safely check cache (won't crash if Redis is disconnected)
    try:
        cached_sources_json = await redis_client.get(f"{cache_key}:sources")
        if cached_sources_json:
            logger.info(f"Cache HIT for sources: {query}")
            sources = [SourceDocument(**s) for s in json.loads(cached_sources_json)]
    except Exception as e:
        logger.warning(f"Redis cache read failed: {e}. Falling back to live search.")

    # 2. Fetch live if cache missed or failed
    if not sources:
        logger.info(f"Cache MISS or Redis failed. Fetching live web for: {query}")
        try:
            sources = await get_web_context(query)
            # Safely try to cache the new results
            try:
                await redis_client.setex(
                    f"{cache_key}:sources", 
                    3600, 
                    json.dumps([s.model_dump() for s in sources])
                )
            except Exception as e:
                logger.warning(f"Redis cache write failed: {e}. Continuing anyway.")
        except HTTPException as e:
            raise e
        except Exception as e:
            logger.error(f"Unexpected search error: {e}")
            raise HTTPException(status_code=500, detail="Failed to process search.")

    if not sources:
        raise HTTPException(status_code=404, detail="No relevant web results found.")

    # 3. Format context and stream response
    context = format_context_for_llm(sources)
    
    return StreamingResponse(
        stream_llm_response(query, context, sources),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
