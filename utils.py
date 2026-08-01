import validators
import re
from youtube_transcript_api import YouTubeTranscriptApi
from groq_client import GroqAssistant
import db
import embeddings
from typing import Dict, Any, Optional
import json
import re

def check_if_url(text: str) -> bool:
    return validators.url(text)

def extract_video_id(url):
    # Regex to capture ID from standard watch links, share links, and shorts
    pattern = r'(?:v=|\/shorts\/|\/embed\/|\/youtu\.be\/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def fetch_transcript_youtube(video_url: str) -> str:
    video_id = extract_video_id(video_url)

    if video_id:
        try:
            # 1. Instantiate the API client
            ytt_api = YouTubeTranscriptApi()
            
            transcript_list = ytt_api.list(video_id)
            transcript = transcript_list.find_transcript(['th', 'en'])

            transcript_obj = transcript.fetch()
            message = ""
            for snippet in transcript_obj.snippets:
                message += snippet.text
            return message

        except Exception as e:
            print(f"An error occurred: {e}")
    else:
        print("Invalid YouTube URL")
    
def summarize_recipe(transcript: str):
    ai = GroqAssistant()

    answer= ai.generate(
        prompt=transcript
    )
    return answer

def sanitize_recipe_json(raw_json_str: str) -> Optional[Dict[str, Any]]:
    """
    Cleans, fixes syntax errors, parses, and structures the incoming 
    recipe JSON data to ensure compatibility with file storage and vector DB pipelines.
    """
    # 1. Clean up stray markdown formatting wraps if present
    cleaned_str = raw_json_str.strip()
    if cleaned_str.startswith("```json"):
        cleaned_str = cleaned_str[7:]
    if cleaned_str.endswith("```"):
        cleaned_str = cleaned_str[:-3]
    cleaned_str = cleaned_str.strip()
    
    # 2. Fix common trailing commas inside arrays or objects before parsing
    # Fixes: [1, 2, ] -> [1, 2] or {"a": 1, } -> {"a": 1}
    cleaned_str = re.sub(r',\s*([\]}])', r'\1', cleaned_str)
    
    try:
        recipe_data = json.loads(cleaned_str)
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON string. Error: {e}")
        return None

    # 3. Structural Sanitization & Default Schema Injection
    sanitized = {
        "title": str(recipe_data.get("title", "เมนูไม่มีชื่อ")).strip(),
        "summary": str(recipe_data.get("summary", "")).strip(),
        "ingredients": [],
        "steps": [],
        "tags": []
    }
    
    # Clean and structure ingredients array
    raw_ingredients = recipe_data.get("ingredients", [])
    if isinstance(raw_ingredients, list):
        for ing in raw_ingredients:
            if isinstance(ing, dict) and "name" in ing:
                name = str(ing.get("name", "")).strip()
                # Keep quantity as string or explicitly clear to None
                qty = ing.get("quantity")
                qty_clean = str(qty).strip() if qty is not None else None
                
                if name:  # Ensure we don't save completely blank entries
                    sanitized["ingredients"].append({
                        "name": name, 
                        "quantity": qty_clean
                    })
                    
    # Clean steps array - filters out empty entries and bare strings
    raw_steps = recipe_data.get("steps", [])
    if isinstance(raw_steps, list):
        sanitized["steps"] = [
            str(step).strip() for step in raw_steps 
            if step and str(step).strip()
        ]
        
    # Clean tags array
    raw_tags = recipe_data.get("tags", [])
    if isinstance(raw_tags, list):
        sanitized["tags"] = [
            str(tag).strip() for tag in raw_tags 
            if tag and str(tag).strip()
        ]

    return sanitized

def ingest_url(url: str, user_id: str) -> db.Recipe:
    raw_transcript = fetch_transcript_youtube(url)
    recipe_json = summarize_recipe(raw_transcript)
    sanitized_json = sanitize_recipe_json(recipe_json)
    recipe_id = db.insert_recipe(sanitized_json, user_id=user_id, url=url, raw_transcript=raw_transcript)

    embed_text = embeddings.recipe_embedding_text(sanitized_json)
    vector = embeddings.embed_text(embed_text)
    db.insert_embedding(recipe_id, vector)

    return db.get_recipe_by_id(recipe_id, user_id)