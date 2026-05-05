"""
Intent Classifier — NLP-based
Classifies user messages into therapeutic intents:

Intents:
- CRISIS: Immediate danger / suicidal ideation
- VENTING: Just needs to be heard, not fixed
- HELP_SEEKING: Actively asking for advice/techniques
- SMALL_TALK: Casual, warming up
- ANSWERING: Responding to therapist question
- RESISTANCE: Pushing back, not ready
- CLOSING: Ending session signals
- GRATITUDE: Expressing thanks / positive feedback
"""

import re
from enum import Enum
from dataclasses import dataclass
from typing import List


class Intent(str, Enum):
    CRISIS = "crisis"
    VENTING = "venting"
    HELP_SEEKING = "help_seeking"
    SMALL_TALK = "small_talk"
    ANSWERING = "answering"
    RESISTANCE = "resistance"
    CLOSING = "closing"
    GRATITUDE = "gratitude"
    UNKNOWN = "unknown"


@dataclass
class IntentResult:
    primary: Intent
    secondary: Intent | None
    confidence: float
    signals: List[str]  # Which keywords triggered this


# === INTENT SIGNAL PATTERNS ===
# Each intent has weighted keyword signals

INTENT_SIGNALS = {
    Intent.CRISIS: {
        "weight": 10.0,  # Highest priority
        "keywords": [
            "suicide", "kill myself", "end my life", "want to die",
            "self harm", "hurt myself", "no reason to live",
            "better off dead", "khatam krna chahta", "marna chahta",
            "marna chahti", "zindagi khatam", "khud ko hurt",
            "mar jana chahta", "mar jana chahti", "jeena nahi",
            "kuch nahi bacha", "life khatam", "sab khatam",
            "nahi rehna", "mar jao", "mar jaun", "cut myself",
            "pills le lun", "overdose"
        ]
    },
    Intent.VENTING: {
        "weight": 2.0,
        "keywords": [
            "just wanted to say", "i just need to", "nobody listens",
            "no one understands", "sirf sunna chahta", "sirf sunna chahti",
            "bas sunlo", "samajh nahi aata", "kisi ko nahi pata",
            "vent", "share karna tha", "bata raha tha", "bata rahi thi",
            "i feel like", "mujhe lagta hai", "it's been so",
            "i've been feeling", "bohot ho gaya", "bahut ho gaya",
            "fed up", "had enough"
        ]
    },
    Intent.HELP_SEEKING: {
        "weight": 2.0,
        "keywords": [
            "help me", "what should i", "how do i", "can you",
            "advice", "suggest", "kya karun", "kya karu",
            "mujhe batao", "kuch btao", "kuch batao",
            "what to do", "how to deal", "kaise karun",
            "solution", "tips", "technique", "exercise",
            "i want to", "i need to", "mujhe chahiye",
            "please help", "guide me"
        ]
    },
    Intent.SMALL_TALK: {
        "weight": 1.5,
        "keywords": [
            "hello", "hi", "hey", "salam", "assalam",
            "how are you", "aap kaise", "good morning", "good night",
            "subha bakhair", "shab bakhair", "theek ho",
            "whats up", "kya haal", "nice to meet",
            "okay", "alright", "sure", "fine", "acha"
        ]
    },
    Intent.RESISTANCE: {
        "weight": 2.5,
        "keywords": [
            "i don't want to", "nahi karna", "not ready",
            "this won't work", "it's useless", "koi faida nahi",
            "pointless", "waste of time", "time waste",
            "you don't understand", "aap samajh nahi sakte",
            "leave me alone", "choro", "chhoro", "mujhe rehne do",
            "i'm fine", "theek hun", "nothing's wrong"
        ]
    },
    Intent.CLOSING: {
        "weight": 2.0,
        "keywords": [
            "bye", "goodbye", "khuda hafiz", "Allah hafiz",
            "have to go", "jana hai", "session end", "finish",
            "next time", "thank you", "thanks", "that's all",
            "i'm done", "ho gaya", "bs", "bas", "khatam"
        ]
    },
    Intent.GRATITUDE: {
        "weight": 2.0,
        "keywords": [
            "thank you", "thanks", "shukriya", "jazakallah",
            "helpful", "madadgar", "i feel better", "better ho gaya",
            "this helped", "isse faida hua", "appreciate",
            "you're great", "aap acha", "nice session"
        ]
    },
    Intent.ANSWERING: {
        "weight": 1.0,
        "keywords": [
            "yes", "no", "haan", "nahi", "maybe", "shayad",
            "i think", "mujhe lagta", "it's", "my", "i have",
            "mera", "meri", "mere", "because", "kyunke", "kyunki"
        ]
    }
}


class IntentClassifier:
    def classify(self, text: str) -> IntentResult:
        if not text or len(text.strip()) < 2:
            return IntentResult(
                primary=Intent.UNKNOWN,
                secondary=None,
                confidence=0.0,
                signals=[]
            )
        
        text_lower = text.lower()
        scores = {}
        all_signals = {}
        
        for intent, config in INTENT_SIGNALS.items():
            score = 0.0
            triggered = []
            
            for keyword in config["keywords"]:
                if keyword in text_lower:
                    score += config["weight"]
                    triggered.append(keyword)
            
            if score > 0:
                scores[intent] = score
                all_signals[intent] = triggered
        
        # Crisis always wins if detected
        if Intent.CRISIS in scores:
            return IntentResult(
                primary=Intent.CRISIS,
                secondary=None,
                confidence=1.0,
                signals=all_signals[Intent.CRISIS]
            )
        
        if not scores:
            # Default to ANSWERING for short responses
            return IntentResult(
                primary=Intent.ANSWERING,
                secondary=None,
                confidence=0.3,
                signals=[]
            )
        
        sorted_intents = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_intents[0][0]
        secondary = sorted_intents[1][0] if len(sorted_intents) > 1 else None
        
        total = sum(scores.values())
        confidence = round(scores[primary] / total, 2)
        
        return IntentResult(
            primary=primary,
            secondary=secondary,
            confidence=confidence,
            signals=all_signals.get(primary, [])
        )
    
    def should_reflect_first(self, intent: Intent) -> bool:
        """
        NLP therapeutic principle: Reflect before solving.
        For venting and emotional states — validate first, never jump to advice.
        """
        return intent in {Intent.VENTING, Intent.RESISTANCE}
    
    def get_response_strategy(self, intent: Intent) -> str:
        """
        Returns instruction for the AI on HOW to respond
        based on detected intent — this gets injected into system prompt.
        """
        strategies = {
            Intent.VENTING: (
                "⚡ STRATEGY: VALIDATE FIRST. The user needs to feel heard. "
                "DO NOT suggest any techniques yet. Simply reflect their feelings back. "
                "Use Rogerian active listening: mirror, validate, then gently explore. "
                "Example: 'That sounds really painful. Tell me more about that.'"
            ),
            Intent.HELP_SEEKING: (
                "⚡ STRATEGY: USER IS READY FOR GUIDANCE. "
                "Acknowledge their courage in asking, then offer a concrete, step-by-step technique. "
                "Keep it simple and actionable."
            ),
            Intent.RESISTANCE: (
                "⚡ STRATEGY: HANDLE RESISTANCE WITH COMPASSION. "
                "Do NOT push techniques or homework. Validate their reluctance. "
                "Say something like: 'It's completely okay to not be ready. We go at your pace.' "
                "Explore what's behind the resistance with curiosity."
            ),
            Intent.SMALL_TALK: (
                "⚡ STRATEGY: WARM GREETING. Keep it brief and warm. "
                "Gently transition to checking how they're really doing."
            ),
            Intent.CLOSING: (
                "⚡ STRATEGY: WRAP UP WARMLY. "
                "Summarize what was discussed, give a small homework if appropriate, "
                "and end with genuine warmth."
            ),
            Intent.GRATITUDE: (
                "⚡ STRATEGY: ACCEPT WARMLY but briefly. "
                "Don't over-thank. Redirect to their progress: "
                "'You did the hard work — this is all you.'"
            ),
            Intent.ANSWERING: (
                "⚡ STRATEGY: BUILD ON THEIR ANSWER. "
                "Reflect what they said, dig one level deeper with a follow-up question."
            ),
        }
        return strategies.get(intent, "")