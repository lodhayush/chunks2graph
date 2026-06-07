# context_formatter.py

from typing import List, Optional

from chunks2graph.graph.graph_interface import get_kv_pairs, get_node_map

# ─────────────────────────────────────────────
# CORE: build_context()
# ─────────────────────────────────────────────


def build_context(nodes: List[dict], style: str = "kv", max_tokens: int = 512) -> str:
    """
    Converts retrieved graph nodes into an LLM-ready context string.

    Args:
        nodes      : List of node dicts from select_nodes()
        style      : Formatting style —
                       "kv"       → "Key      : Value"  (default)
                       "bullets"  → "• Value"
                       "plain"    → "Value. Value. Value."
        max_tokens : Approximate token budget (truncates if exceeded)

    Returns:
        A formatted string ready to be inserted into an LLM prompt.

    Example output (style="kv"):
        Invoice Number : INV-00045
        Date           : 12/05/2021
        Total Amount   : $2,450.00
    """
    if not nodes:
        return "[No evidence retrieved]"

    lines = []
    for node in nodes:
        text = node.get("text", "").strip()
        if not text:
            continue

        if style == "kv":
            # Pair answer node with its label if available
            label = node.get("label", node.get("type", "Field"))
            label = label.title()
            lines.append(f"{label:<20} : {text}")

        elif style == "bullets":
            lines.append(f"• {text}")

        elif style == "plain":
            lines.append(text)

    if not lines:
        return "[No evidence retrieved]"

    separator = "\n" if style in ("kv", "bullets") else ". "
    context = separator.join(lines)

    # Approximate token budget (1 token ≈ 4 chars)
    if len(context) > max_tokens * 4:
        context = context[: max_tokens * 4] + "\n[... truncated]"

    return context


# ─────────────────────────────────────────────
# GRAPH-AWARE: build_context_from_graph()
# ─────────────────────────────────────────────


def build_context_from_graph(
    query: str, graph: dict, top_k: int = 5, style: str = "kv"
) -> str:
    """
    Full pipeline shortcut:
        query + graph → select_nodes → build_context → string

    This is what you'll call in the final RAG pipeline.

    Example:
        context = build_context_from_graph(
            "What is the invoice number?", graph
        )
        prompt = f"Answer using this context:\n{context}\n\nQ: {query}"
    """
    # Import here to avoid circular imports
    from chunks2graph.graph.funsd_graph_builder import select_nodes

    retrieved = select_nodes(query, graph, top_k=top_k)
    return build_context(retrieved, style=style)


# ─────────────────────────────────────────────
# KV-PAIR VERSION: build_context_from_kv_pairs()
# ─────────────────────────────────────────────


def build_context_from_kv_pairs(graph: dict, style: str = "kv") -> str:
    """
    Builds full-document context from ALL KV pairs in a graph.
    Useful for providing the LLM with the complete page content
    in a structured way (e.g. for summarization or full-page QA).

    Uses graph edges to correctly pair question → answer labels.
    """
    kv_pairs = get_kv_pairs(graph)

    if not kv_pairs:
        return "[No KV pairs found in graph]"

    if style == "kv":
        lines = [f"{q.rstrip(':'):<30} : {a}" for q, a in kv_pairs]
        return "\n".join(lines)

    elif style == "bullets":
        lines = [f"• {q.rstrip(':')} — {a}" for q, a in kv_pairs]
        return "\n".join(lines)

    elif style == "plain":
        parts = [f"{q.rstrip(':')} is {a}" for q, a in kv_pairs]
        return ". ".join(parts) + "."

    return ""


# ─────────────────────────────────────────────
# PROMPT BUILDER: wrap context into full prompt
# ─────────────────────────────────────────────


def build_prompt(query: str, context: str, system_hint: str = "") -> str:
    """
    Wraps context + query into a full LLM prompt string.

    Args:
        query       : The user's question
        context     : Output of build_context()
        system_hint : Optional instruction prefix for the LLM

    Returns:
        A complete prompt string.
    """
    hint = system_hint or (
        "You are a document understanding assistant. "
        "Answer the question using only the provided context. "
        "If the answer is not in the context, say 'Not found'."
    )

    prompt = (
        f"{hint}\n\n"
        f"Context:\n"
        f"--------\n"
        f"{context}\n"
        f"--------\n\n"
        f"Question: {query}\n"
        f"Answer:"
    )
    return prompt


# ─────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from chunks2graph.graph.funsd_graph_builder import load_graph_funsd, select_nodes
    from chunks2graph.graph.graph_interface import get_kv_pairs

    doc_id = "0000971160"
    graph = load_graph_funsd(doc_id)
    query = "What is the Date?"

    print("=" * 55)
    print("Context Formatter — Self Test")
    print("=" * 55)

    # ── Test 1: build_context() styles ──
    retrieved = select_nodes(query, graph, top_k=3)
    print(f"\n🔍 Query     : {query}")
    print(f"   Retrieved : {[n['text'] for n in retrieved]}")

    for style in ["kv", "bullets", "plain"]:
        ctx = build_context(retrieved, style=style)
        print(f"\n📋 Style: '{style}'")
        print(f"   {ctx}")

    # ── Test 2: build_context_from_graph() shortcut ──
    print("\n" + "-" * 55)
    print("build_context_from_graph() shortcut:")
    ctx = build_context_from_graph(query, graph, top_k=3)
    print(ctx)

    # ── Test 3: Full page KV context ──
    print("\n" + "-" * 55)
    print("Full-page KV context (all pairs):")
    full_ctx = build_context_from_kv_pairs(graph, style="kv")
    print(full_ctx)

    # ── Test 4: Complete LLM prompt ──
    print("\n" + "-" * 55)
    print("Complete LLM Prompt:")
    print("-" * 55)
    prompt = build_prompt(query, ctx)
    print(prompt)
