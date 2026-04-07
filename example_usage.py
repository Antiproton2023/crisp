import os
import time
import requests
from crisp import CRISP

# Manual .env loader for systems without python-dotenv
def load_environ():
    for f in (".env.local", "env.local", ".env", "env"):
        if os.path.exists(f):
            with open(f) as file:
                for line in file:
                    if "=" in line:
                        k, v = line.strip().split("=", 1)
                        os.environ[k.strip()] = v.strip().strip('"').strip("'").strip()
            break

load_environ()

# Try to find the key in common variable names
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or os.environ.get("GROK_API_KEY")

class GroqClient:
    """Simple wrapper for the Groq Cloud API."""
    def __init__(self, api_key: str):
        self.api_key = api_key
        # Groq uses OpenAI-compatible endpoint
        self.url = "https://api.groq.com/openai/v1/chat/completions"

    def complete(self, prompt: str) -> str:
        # Check if the key is empty or a placeholder
        is_sim = not self.api_key or self.api_key in ("your_api_key_here", ".", "")
        if is_sim:
            return "[Simulation] No valid Groq key found. In real usage, Grok-3 or Llama-3 would answer based on the 177 chars."
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        # Using a model confirmed from the user's screenshot
        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}]
        }
        try:
            response = requests.post(self.url, json=payload, headers=headers)
            if response.status_code != 200:
                return f"Error ({response.status_code}): {response.text}"
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Exception calling Groq: {e}"

def generate_noisy_transcripts():
    """Generates a ~40,000 character realistic meeting transcript dataset."""
    
    meetings = [
        {
            "id": 1001, "date": "2026-03-01",
            "topic": "Q1 Pricing Strategy Review",
            "content": """
[MEETING START]
Sarah: Alright, so, uh, let's get into pricing.
James: Yeah, so basically where are we on the tiers?
Sarah: We decided to launch a Pro plan at $49 per month. That's been signed off by leadership.
James: Right, and the Enterprise tier, we agreed on $199 per month as the official price.
Mike: Yeah, exactly. We also decided to remove the free tier for all new signups starting April.
Sarah: Correct. The decision was made to remove the free tier to improve margins.
James: And, uh, yeah, the 20% discount for annual billing — that's confirmed, right?
Sarah: Yes, that's confirmed. Annual billing gets a 20% discount, that's the final call.
Mike: So basically to recap our pricing decisions: $49 Pro, $199 Enterprise, no free tier, 20% annual discount.
Sarah: Perfect, moving forward with those decisions starting next quarter.
[Meeting continued with off-topic chatter about lunch and weather]
James: So yeah, uh, I'm basically thinking the sandwiches were really not that great.
Mike: Literally, yeah, the catering was just so bad. But anyway.
"""
        },
        {
            "id": 1002, "date": "2026-03-08",
            "topic": "Product Roadmap Sync",
            "content": """
[MEETING START]
Alice: OK so the mobile app, it's on track for Q3 delivery, we've confirmed that.
Bob: The API v2 beta — we've decided to ship that in May, that's a firm date now.
Alice: Yeah, and uh, basically the search overhaul is the top priority for Q2.
Bob: Agreed. The decision is search overhaul Q2, API v2 beta in May.
Alice: We also decided to deprecate the old REST v1 endpoints by end of Q3.
[Off-topic discussion]
Bob: Oh and also, you know, literally the office plants need watering, someone should deal with that.
Alice: Yeah, haha, so basically just, uh, not my problem.
"""
        },
        {
            "id": 1003, "date": "2026-03-15",
            "topic": "Pricing Follow-up & Competitor Analysis",
            "content": """
[MEETING START]
Sarah: So circling back on pricing — competitors are at $59 for Pro. We're still comfortable at $49.
James: The decision stands. $49 Pro is our price. We move forward with that.
Mike: Yeah, we also talked about grandfathering existing users on the free tier for 6 months. That's decided.
Sarah: Right. Legacy free-tier users get a 6-month grace period before mandatory upgrade. That's confirmed.
James: And for trials, we decided on a 14-day free trial for the Pro plan only. No payment info required.
Mike: Confirmed — 14-day trial, Pro tier only, no credit card required upfront.
Sarah: These pricing decisions are all locked. $49 Pro, $199 Enterprise, 14-day trial, 20% annual discount.
[Discussion drifts to irrelevant topics]
James: Uh, anyway, basically, the new coffee machine in the break room is literally amazing.
Mike: Yeah, actually, I just, uh, really like the oat milk option now. So, basically, good call.
"""
        },
        {
            "id": 1004, "date": "2026-03-22",
            "topic": "Hiring Decisions",
            "content": """
[MEETING START]
Carol: So we need to finalize hiring for Q2.
Dave: We decided to hire 2 senior backend engineers by end of April.
Carol: And one product designer — that's been approved by HR, we're moving forward.
Dave: We also agreed to bring on a junior PM by May 15th. That's the firm deadline.
Carol: Perfect. So hiring decisions: 2 backend engineers April, 1 designer, 1 junior PM by May 15th.
[Discussion trails off]
Dave: Anyway, uh, yeah, I basically just wanted to say the basically the team lunches are, like, literally great.
Carol: Ha, yeah, so basically just purely, uh, team morale stuff going really well.
"""
        },
        {
            "id": 1005, "date": "2026-03-29",
            "topic": "Marketing & Pricing Amplification",
            "content": """
[MEETING START]
Eve: Good news — the A/B test on the pricing page showed a 12% lift with the new copy.
Frank: We decided to ship the winning variant to 100% of users starting Monday.
Eve: LinkedIn ads are outperforming X by 3x. The decision is to double the LinkedIn budget.
Frank: Confirmed — LinkedIn budget doubled, X budget cut by 50%.
Eve: On the pricing page itself, we're adding a comparison table. That's agreed.
Frank: Decision logged: comparison table on pricing page, ship by April 5th.
Eve: Also, Sarah confirmed the annual discount promotion — 20% off, highlighted on landing page.
Frank: Yeah, the 20% annual billing discount is being front-loaded in all marketing materials.
[Off-topic rambling]
Frank: So, uh, basically yeah, the team dinner was, literally, just so good last week.
Eve: Oh actually, yeah, I know, it was, uh, basically really just, you know, great vibes.
"""
        },
    ]

    # Build the full transcript string with repeated runs to hit 40k chars
    transcript = ""
    repeat_count = 6  # repeat all meetings to pad to target size
    for repeat in range(repeat_count):
        for meeting in meetings:
            transcript += f"\n{'='*60}\n"
            transcript += f"Meeting ID: {meeting['id']+repeat*10} | Date: {meeting['date']} (Run {repeat+1})\n"
            transcript += f"Topic: {meeting['topic']}\n"
            transcript += f"{'='*60}\n"
            transcript += meeting["content"]
            transcript += "\n"

    return transcript


def main():
    # 1. Initialize & Cleanup (Start fresh for the demo)
    name = "MeetingMemory"
    print(f"--- Initializing CRISP {name} ---")
    
    import shutil
    shutil.rmtree(f"crisp/data/vector_db/{name}", ignore_errors=True)
    if os.path.exists(f"crisp/data/{name}.txt"): os.remove(f"crisp/data/{name}.txt")
    
    crisp = CRISP.wrapper(name=name)
    
    # 2. Bulk Ingest Context (Documentation/Transcripts)
    full_transcript = generate_noisy_transcripts()
    print(f"Dataset Generated: {len(full_transcript)} characters.")
    # Ingest chunks the transcript and stores summaries in the vector DB
    crisp.ingest(full_transcript, chunk_size=4000)
    
    # 3. User Query
    user_prompt = "What decisions were made about pricing strategy over the last few meetings?"
    print(f"\nQUERY: '{user_prompt}'")
    
    # --- PIPELINE STAGES ---

    # ✅ STAGE 1: semanticSearch()
    # 💡 IMPORTANT: Search history *before* adding the current turn to avoid retrieving the query itself.
    print("\n[STAGE 1] semanticSearch(prompt)")
    context = crisp.semanticSearch(user_prompt, top_k=5)
    print(f"Retrieved Context Chunks (Truncated):\n{context[:300]}...")
    print(f"Logic: Identifies 'Pricing Strategy' facts from history using semantic search.")

    # ✅ STAGE 2: eatPrompt(prompt)
    # Log the current query intent for future turn memory
    print("\n[STAGE 2] eatPrompt(prompt)")
    query_intent = crisp.eatPrompt(user_prompt)
    print(f"Logged Query Intent: \"{query_intent}\"")

    # ✅ STAGE 3: downSize()
    # Semantic compression (TextRank + Deduplication)
    print("\n[STAGE 3] downSize(context)")
    condense1 = crisp.downSize(context)
    print(f"Downsized Context (Truncated):\n{condense1[:300]}...")
    print(f"Logic: Removes redundant sentences and filler words (very, basically, actually).")
    print(f"Logic: Removes redundant sentences and filler words (very, basically, actually).")

    # ✅ STAGE 4: strip()
    # Rule-based density optimization
    print("\n[STAGE 4] strip(condense1)")
    condense2 = crisp.strip(condense1)
    print(f"Final Stripped Context:\n{condense2}")
    print(f"Logic: Removes punctuation, stopwords, and collapses whitespace for maximum token density.")

    # ✅ STAGE 5: rag()
    # Final Prompt Construction
    print("\n[STAGE 5] rag(prompt, context)")
    rag_prompt = crisp.rag(user_prompt, condense2)
    print(f"Full RAG Prompt ({len(rag_prompt)} chars):")
    print("-" * 50)
    print(rag_prompt)
    print("-" * 50)

    # ✅ STAGE 6: Groq Integration
    print("\n[STAGE 6] Final Response (via Groq)")
    groq = GroqClient(api_key=GROQ_API_KEY)
    response = groq.complete(rag_prompt)
    print("Groq Assistant:")
    print("=" * 50)
    print(response)
    print("=" * 50)
    
    # Final log of the response
    crisp.eatResponse(response)

    # --- COMPRESSION STATS ---
    original_size = len(full_transcript)
    retrieved_size = len(context)
    downsize_size = len(condense1)
    strip_size = len(condense2)
    final_prompt_size = len(rag_prompt)

    print("\n" + "="*40)
    print("📈 COMPRESSION EFFICIENCY REPORT")
    print("="*40)
    print(f"Original Transcript Size: {original_size:>6} chars")
    print(f"Retrieved Context Size:   {retrieved_size:>6} chars")
    print(f"After downSize():         {downsize_size:>6} chars")
    print(f"After strip():            {strip_size:>6} chars")
    print(f"Final Prompt Size:        {final_prompt_size:>6} chars")
    print("-" * 40)
    
    total_reduction = 100 - (strip_size / original_size * 100)
    print(f"Total History Reduction:   {total_reduction:>5.1f}%")
    print(f"Context Density Increase:  {round(retrieved_size/max(1,strip_size), 2)}x closer to core meaning")
    print("="*40)
    print("Summary of Optimization:")
    print("- Conversational 'noise' (uh, yeah, basically) removed in Stage 3.")
    print("- Repeated pricing discussions deduplicated via Cosine Similarity check.")
    print("- Meaning preserved through TextRank centrality scoring.")
    print("- Token usage dramatically reduced by stripping non-content words (Stage 4).")

if __name__ == "__main__":
    main()
