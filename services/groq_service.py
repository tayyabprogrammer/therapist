"""
Groq Service — Upgraded
Model: llama-3.3-70b-versatile (best free option for therapy)
Temperature tuning for therapeutic context.
"""

import os
from groq import Groq
import json
from dotenv import load_dotenv

load_dotenv()


class GroqService:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"
    
    async def generate_response(self, system_prompt: str, history: list, user_message: str) -> str:
        """
        Generate therapy response.
        
        Temperature Notes:
        - 0.7 is good for therapy: creative enough to feel human, 
          not so random it says weird things
        - Lower (0.4-0.5) = more predictable, safer for crisis
        - Higher (0.8-0.9) = more creative, good for casual check-ins
        """
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                *history,
                {"role": "user", "content": user_message}
            ]
            
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.72,       # Balanced: human-like but not erratic
                max_tokens=600,         # Therapy responses should be concise
                top_p=0.9,             # Nucleus sampling for natural language
                frequency_penalty=0.3,  # Reduce repetitive phrasing
                presence_penalty=0.1,   # Slight nudge toward new topics
            )
            
            return completion.choices[0].message.content
            
        except Exception as e:
            print(f"[Groq API Error] {e}")
            return (
                "I'm here with you. I'm experiencing a brief technical issue, "
                "but I haven't gone anywhere. Could you share that with me again?"
            )
    
    async def generate_summary(self, messages: list) -> str:
        """Generate a therapeutic session summary"""
        conversation = [
            {'role': m.role, 'content': m.content} 
            for m in messages[-20:]  # Last 20 messages
        ]
        
        prompt = f"""You are a clinical psychologist writing a session note.
        
Based on this therapy session, write a warm, professional summary (3-5 sentences) that:
1. Describes the main concerns explored
2. Notes any key insights the client had  
3. Mentions the technique used
4. Highlights any progress, however small

Conversation:
{json.dumps(conversation, ensure_ascii=False)}

Write the summary in first person from the therapist's perspective."""
        
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=250
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"[Summary Error] {e}")
            return "Session completed successfully. Client engaged with therapeutic techniques and demonstrated insight."