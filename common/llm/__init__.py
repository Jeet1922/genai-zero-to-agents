"""Provider-neutral LLM interface used by every lesson from Module 04 on.

from common.llm import Message, get_provider

llm = get_provider()                      # Ollama by default; see .env.example
reply = llm.chat([Message.user("Hello")])
print(reply.content)
"""

from common.llm.base import (
    ChatResponse,
    EmbeddingProvider,
    LLMProvider,
    Message,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)
from common.llm.factory import get_embedder, get_provider
from common.llm.fake import FakeEmbedder, FakeLLM
from common.llm.structured import (
    StructuredOutputError,
    agenerate_structured,
    generate_structured,
)

__all__ = [
    "ChatResponse",
    "EmbeddingProvider",
    "FakeEmbedder",
    "FakeLLM",
    "LLMProvider",
    "Message",
    "Role",
    "StructuredOutputError",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "agenerate_structured",
    "generate_structured",
    "get_embedder",
    "get_provider",
]
