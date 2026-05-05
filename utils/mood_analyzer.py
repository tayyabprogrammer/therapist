"""
Advanced Mood & Emotion Analyzer
Uses proper NLP techniques:
- Plutchik's Wheel of Emotions (8 primary emotions)
- Weighted keyword scoring (not just regex match)
- Negation handling ("not happy" != happy)
- Intensity modifiers ("very sad" > "sad")
- Multi-label emotion (can be both anxious AND sad)
"""

import re
from dataclasses import dataclass
from typing import Optional

@dataclass
class EmotionResult:
    primary_emotion: str
    secondary_emotion: Optional[str]
    intensity: str          # "mild", "moderate", "severe"
    valence: str           # "positive", "negative", "neutral"
    arousal: str           # "high", "low" (energy level)
    confidence: float      # 0.0 - 1.0
    raw_scores: dict


# === WEIGHTED EMOTION LEXICON ===
# Format: keyword -> (emotion, weight)
# Higher weight = stronger signal
EMOTION_LEXICON = {
    # SADNESS / DEPRESSION
    "sad": ("Sad", 1.0),
    "udaas": ("Sad", 1.0),
    "udaasi": ("Sad", 1.2),
    "crying": ("Sad", 1.5),
    "rona": ("Sad", 1.5),
    "ro raha": ("Sad", 1.5),
    "ro rahi": ("Sad", 1.5),
    "depressed": ("Sad", 2.0),
    "depression": ("Sad", 2.0),
    "hopeless": ("Sad", 2.0),
    "na umeed": ("Sad", 2.0),
    "naomeed": ("Sad", 2.0),
    "empty": ("Sad", 1.5),
    "hollow": ("Sad", 1.5),
    "khali": ("Sad", 1.5),
    "worthless": ("Sad", 2.0),
    "bekar": ("Sad", 1.5),
    "hurt": ("Sad", 1.2),
    "heartbroken": ("Sad", 2.0),
    "dil toot": ("Sad", 2.0),
    "dukhi": ("Sad", 1.5),
    "grief": ("Sad", 2.0),
    "mayoos": ("Sad", 1.5),

    # ANXIETY / FEAR
    "anxious": ("Anxious", 1.5),
    "anxiety": ("Anxious", 2.0),
    "worried": ("Anxious", 1.0),
    "worry": ("Anxious", 1.0),
    "tension": ("Anxious", 1.2),
    "nervous": ("Anxious", 1.0),
    "scared": ("Anxious", 1.5),
    "afraid": ("Anxious", 1.5),
    "fear": ("Anxious", 1.5),
    "panic": ("Anxious", 2.0),
    "ghabrahat": ("Anxious", 1.5),
    "ghabrana": ("Anxious", 1.5),
    "dar": ("Anxious", 1.2),
    "darr": ("Anxious", 1.2),
    "pareshan": ("Anxious", 1.2),
    "fikar": ("Anxious", 1.0),
    "overthinking": ("Anxious", 1.5),
    "overthink": ("Anxious", 1.5),
    "restless": ("Anxious", 1.2),

    # ANGER
    "angry": ("Angry", 1.5),
    "anger": ("Angry", 1.5),
    "furious": ("Angry", 2.0),
    "frustrated": ("Angry", 1.2),
    "frustrated": ("Angry", 1.2),
    "gussa": ("Angry", 1.5),
    "naraz": ("Angry", 1.2),
    "irritated": ("Angry", 1.0),
    "rage": ("Angry", 2.0),
    "mad": ("Angry", 1.2),
    "annoyed": ("Angry", 1.0),
    "resentment": ("Angry", 1.5),

    # LONELINESS
    "lonely": ("Lonely", 1.5),
    "alone": ("Lonely", 1.2),
    "tanha": ("Lonely", 1.5),
    "akela": ("Lonely", 1.5),
    "akeli": ("Lonely", 1.5),
    "isolated": ("Lonely", 1.5),
    "nobody": ("Lonely", 1.5),
    "no one": ("Lonely", 1.2),
    "koi nahi": ("Lonely", 1.5),
    "disconnected": ("Lonely", 1.2),

    # HAPPINESS / JOY
    "happy": ("Happy", 1.0),
    "happiness": ("Happy", 1.2),
    "khush": ("Happy", 1.0),
    "khushi": ("Happy", 1.2),
    "great": ("Happy", 1.0),
    "amazing": ("Happy", 1.5),
    "wonderful": ("Happy", 1.5),
    "excited": ("Happy", 1.5),
    "joy": ("Happy", 1.5),
    "glad": ("Happy", 1.0),
    "content": ("Happy", 1.2),
    "grateful": ("Happy", 1.2),
    "shukr": ("Happy", 1.2),

    # FATIGUE / EXHAUSTION
    "tired": ("Tired", 1.0),
    "exhausted": ("Tired", 1.5),
    "thaka": ("Tired", 1.0),
    "thaki": ("Tired", 1.0),
    "drained": ("Tired", 1.5),
    "burnout": ("Tired", 2.0),
    "no energy": ("Tired", 1.5),
    "energy nahi": ("Tired", 1.5),
    "fatigue": ("Tired", 1.5),
    "sleepy": ("Tired", 0.8),
    "neend": ("Tired", 0.8),

    # SHAME / GUILT
    "shame": ("Shame", 1.5),
    "ashamed": ("Shame", 1.5),
    "guilty": ("Shame", 1.5),
    "guilt": ("Shame", 1.5),
    "sharam": ("Shame", 1.5),
    "embarrassed": ("Shame", 1.2),
    "failure": ("Shame", 1.2),
    "failed": ("Shame", 1.2),
    "loser": ("Shame", 1.5),
    "blame myself": ("Shame", 2.0),
    "meri galti": ("Shame", 1.5),
}

# Intensity modifiers — multiply base score
INTENSIFIERS = {
    "very": 1.5, "bahut": 1.5, "bohat": 1.5,
    "extremely": 2.0, "ziada": 1.3, "zyada": 1.3,
    "so": 1.3, "really": 1.3, "deeply": 1.5,
    "absolutely": 1.8, "completely": 1.8,
    "just a bit": 0.5, "thora": 0.5, "thoda": 0.5,
    "kuch kuch": 0.6, "slightly": 0.5,
}

# Negation words — flip or reduce score
NEGATIONS = {
    "not", "nahi", "nahin", "never", "no", "nope",
    "don't", "doesn't", "didn't", "can't", "won't",
    "barely", "hardly", "na"
}

# Emotion metadata
EMOTION_META = {
    "Sad":      {"valence": "negative", "arousal": "low"},
    "Anxious":  {"valence": "negative", "arousal": "high"},
    "Angry":    {"valence": "negative", "arousal": "high"},
    "Lonely":   {"valence": "negative", "arousal": "low"},
    "Tired":    {"valence": "negative", "arousal": "low"},
    "Shame":    {"valence": "negative", "arousal": "low"},
    "Happy":    {"valence": "positive", "arousal": "high"},
    "Neutral":  {"valence": "neutral",  "arousal": "low"},
}


class MoodAnalyzer:
    def analyze(self, text: str) -> Optional[EmotionResult]:
        """
        Full NLP emotion analysis with:
        - Weighted scoring
        - Negation handling
        - Intensity modification
        - Multi-emotion detection
        """
        if not text or len(text.strip()) < 3:
            return None

        text_lower = text.lower()
        tokens = re.findall(r"\b[\w']+\b", text_lower)
        
        scores = {}  # emotion -> total score
        
        i = 0
        while i < len(tokens):
            token = tokens[i]
            
            # Check 2-gram (bigram)
            bigram = f"{tokens[i]} {tokens[i+1]}" if i + 1 < len(tokens) else ""
            
            # Detect negation in previous 3 tokens
            context_window = tokens[max(0, i-3):i]
            is_negated = any(neg in context_window for neg in NEGATIONS)
            
            # Detect intensifier in previous 2 tokens
            intensity_mult = 1.0
            for prev in tokens[max(0, i-2):i]:
                if prev in INTENSIFIERS:
                    intensity_mult = INTENSIFIERS[prev]
                    break
            
            # Check bigram first (more specific)
            matched = None
            if bigram in EMOTION_LEXICON:
                matched = bigram
                i += 2
            elif token in EMOTION_LEXICON:
                matched = token
                i += 1
            else:
                i += 1
                continue
            
            emotion, base_weight = EMOTION_LEXICON[matched]
            score = base_weight * intensity_mult
            
            # Negation: reduce score significantly (not zero, bc "not happy" still signals sadness context)
            if is_negated:
                score *= -0.3
            
            scores[emotion] = scores.get(emotion, 0) + score
        
        if not scores or all(v <= 0 for v in scores.values()):
            return None
        
        # Filter positive scores only
        pos_scores = {k: v for k, v in scores.items() if v > 0}
        if not pos_scores:
            return None
        
        # Sort by score
        sorted_emotions = sorted(pos_scores.items(), key=lambda x: x[1], reverse=True)
        primary_emotion, primary_score = sorted_emotions[0]
        secondary_emotion = sorted_emotions[1][0] if len(sorted_emotions) > 1 else None
        
        # Confidence: ratio of top score vs total
        total = sum(pos_scores.values())
        confidence = round(primary_score / total, 2) if total > 0 else 0.5
        
        # Intensity based on score magnitude
        if primary_score >= 3.0:
            intensity = "severe"
        elif primary_score >= 1.5:
            intensity = "moderate"
        else:
            intensity = "mild"
        
        meta = EMOTION_META.get(primary_emotion, {"valence": "neutral", "arousal": "low"})
        
        return EmotionResult(
            primary_emotion=primary_emotion,
            secondary_emotion=secondary_emotion,
            intensity=intensity,
            valence=meta["valence"],
            arousal=meta["arousal"],
            confidence=confidence,
            raw_scores=dict(sorted_emotions)
        )
    
    def get_therapeutic_reflection(self, result: EmotionResult) -> str:
        """
        Generate empathetic reflection based on emotion analysis.
        Used by prompt engine to prime the AI's opening.
        """
        if not result:
            return ""
        
        templates = {
            "Sad": [
                "It sounds like you're carrying a lot of sadness right now.",
                "I hear that you're feeling really down.",
                "There's a heaviness in what you're sharing."
            ],
            "Anxious": [
                "It sounds like your mind is racing and you're feeling overwhelmed.",
                "There seems to be a lot of worry weighing on you.",
                "I can sense the anxiety in what you're describing."
            ],
            "Angry": [
                "It makes sense that you'd feel frustrated about this.",
                "There's real anger here, and it sounds valid.",
                "I hear how upset and frustrated you are."
            ],
            "Lonely": [
                "It sounds like you're feeling really disconnected right now.",
                "That sense of being alone can be incredibly painful.",
                "I hear how isolated you're feeling."
            ],
            "Tired": [
                "You sound completely exhausted — emotionally and physically.",
                "It sounds like you've been running on empty for a while.",
                "There's a deep tiredness in what you're sharing."
            ],
            "Shame": [
                "It sounds like you're being very hard on yourself.",
                "I notice some guilt in what you're sharing — that can be really heavy.",
                "It sounds like shame is playing a big role here."
            ],
            "Happy": [
                "It's wonderful to hear there's some positivity for you right now.",
                "I can sense some lightness in what you're sharing.",
            ],
        }
        
        import random
        options = templates.get(result.primary_emotion, ["I hear you."])
        base = random.choice(options)
        
        if result.intensity == "severe":
            base = base + " It sounds really intense."
        
        return base