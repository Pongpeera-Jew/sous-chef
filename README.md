# Sous-chef

A LINE chatbot that turns YouTube cooking videos into recipes you can ask questions about.

<img src="docs/chat-example.png" alt="LINE chat: the user asks how to make the dish, and Sous-chef replies in Thai with ingredients and steps for nam tok moo" width="360">

*The user asks "How do I make it?" and Sous-chef answers with the ingredients and steps for nam tok moo (spicy grilled pork salad).*

## Why I built it

I saw an ad for a whole app that did this, and thought it would work better inside LINE. People in Thailand already use LINE every day, so there is nothing new to install. I built this proof of concept for fun to try the idea.

## What it does

Send the bot a YouTube cooking video and it saves the recipe. Later, ask it things like:

- "I have pork, garlic and lime. What can I make?"
- "I want something spicy today."
- "What should I eat?"

It suggests a dish from your own saved recipes. Ask "How do I make it?" and it gives you the ingredients and steps. It is written for Thai speakers first.

## How it works

```mermaid
flowchart TD
    A[LINE message] --> B{YouTube link?}
    B -->|Yes| C[Fetch Thai or English captions]
    C --> D[LLM on Groq writes a structured recipe]
    D --> E[Create embedding with bge-m3 on Ollama]
    E --> F[(SQLite)]
    B -->|No, a question| G[Embed the question]
    G --> H[Find the 5 closest saved recipes]
    F --> H
    H --> I[LLM answers from those recipes]
    I --> J[Reply in LINE]
```

| File | Role |
|---|---|
| `main.py` | FastAPI webhook for LINE |
| `utils.py` | Captions, recipe clean-up and saving |
| `query.py` | Question answering |
| `embeddings.py` | Embeddings and similarity search |
| `db.py` | SQLite storage |
| `groq_client.py`, `templates/` | LLM calls and prompts |

## Design choices

- **Captions instead of speech-to-text.** My first idea was to transcribe the audio, but the models I tried were not reliable enough in Thai, the main language of the target users. Captions do not exist for every video, but they worked better.
- **SQLite instead of a vector database.** Each person has few recipes, so comparing a question with all of them in NumPy is simple and enough. A vector index can replace the search later if needed.
- **Separate recipes per user.** Search and lookup are both filtered by LINE user ID, so one user's recipes are not used to answer another.
- **Answers from saved recipes only.** The prompts tell the model not to invent ingredients or steps, and to say so when nothing matches.

## Run it yourself

You need Python 3.10 or newer, [Ollama](https://ollama.com), a [Groq API key](https://console.groq.com), and a [LINE Messaging API channel](https://developers.line.biz/en/docs/messaging-api/getting-started/).

1. Install the packages:

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt numpy jinja2
   ```

2. Download the embedding model, and keep Ollama running:

   ```bash
   ollama pull bge-m3
   ```

3. Create a `.env` file in the project folder:

   ```
   ACCESS_TOKEN=<LINE channel access token>
   CHANNEL_SECRET=<LINE channel secret>
   GROQ_API_KEY=<Groq API key>
   ```

4. Choose a current Groq model. The code uses `llama-3.3-70b-versatile`, which Groq scheduled for shutdown on 16 August 2026. Change `default_model` in `groq_client.py` to a model from [Groq's list](https://console.groq.com/docs/models). [Groq suggests](https://console.groq.com/docs/deprecations) `openai/gpt-oss-120b` as a replacement.

5. Start the bot from the project folder. It creates `recipes.db` on the first run:

   ```bash
   uvicorn main:app --port 8000
   ```

6. LINE needs a public HTTPS address. In a second terminal, open a tunnel, for example with [ngrok](https://ngrok.com/download) (it needs a free account):

   ```bash
   ngrok http 8000
   ```

7. In the LINE Developers Console, set the webhook URL to `https://<your-tunnel-address>/callback` and turn on **Use webhook**.

## Known limits

- **It needs captions.** Only YouTube videos with Thai or English captions work, including automatic ones. Videos with no speech, or with only on-screen text, fail without a helpful message.
- **The confirmation is raw.** After saving a video, the bot replies with the stored recipe data instead of a friendly summary.
- **Follow-up questions are basic.** The model sees recent chat history, but the search uses only the latest message. A step that rewrites follow-ups into full questions exists (`plan()` in `groq_client.py`) but is switched off.
- **It is a proof of concept.** It ran on my own computer and is not hosted. Serving many users would need hosting and paid API usage.

## Ideas for later

- Read on-screen text for videos without speech.
- Link to online shops such as Big C or ShopeeFood, so users can buy missing ingredients.
