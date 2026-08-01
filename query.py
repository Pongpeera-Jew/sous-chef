"""
Query pipeline: turns a natural-language question into an answer grounded
in whatever recipes are actually in the database.
"""

import db
import embeddings
from groq_client import GroqAssistant

ai = GroqAssistant()

HISTORY_TURNS = 5  # how many recent turns to keep as context

def ask(question: str, user_id: str, top_k: int = 5) -> str:
    history = db.get_recent_turns(user_id, limit=HISTORY_TURNS)

    # Resolve context-dependent follow-ups into a standalone search query
    # BEFORE embedding -- this is what fixes "ทำยังไง" not matching anything.
    # search_query = ai.plan(question, history)
    search_query = question
    query_vector = embeddings.embed_text(search_query)
    ids, matrix = db.load_embedding_matrix(user_id)

    matches = embeddings.search(query_vector, ids, matrix, top_k=top_k)
    recipes = [db.get_recipe_by_id(recipe_id, user_id) for recipe_id, _score in matches]
    recipes = [r for r in recipes if r is not None]  # defensive: skip any stale/cross-user ids

    # The answer prompt gets the ORIGINAL question (natural to reply to)
    # plus history (for tone/continuity), but recipes came from the
    # rewritten search query (for correct retrieval).
    answer = ai.answer_question(search_query, recipes, history=history)
    db.add_turn(user_id, question, answer)
    return answer