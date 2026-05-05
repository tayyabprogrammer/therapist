import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    MODEL_NAME = "llama-3.3-70b-versatile"
    
    # Session settings
    MAX_HISTORY = 20
    SESSION_TIMEOUT = 3600  # 1 hour
    
    # Crisis settings
    CRISIS_KEYWORDS = [
        'suicide', 'kill myself', 'end my life', 'want to die',
        'self harm', 'hurt myself', 'no reason to live',
        'better off dead', 'khatam krna', 'marna chahta',
        'zindagi khatam', 'khud ko hurt', 'mar jana',
        'jeena nahi', 'kuch nahi bacha'
    ]
    
    # Mood detection
    MOOD_PATTERNS = {
        'Happy': r'happy|great|amazing|wonderful|excited|joy|khushi|acha',
        'Sad': r'sad|crying|cry|depressed|hopeless|empty|udaas|mayoos',
        'Anxious': r'anxious|anxiety|worried|scared|fear|panic|ghabrahat|pareshan',
        'Angry': r'angry|frustrated|furious|mad|irritated|gussa|naraz',
        'Tired': r'tired|exhausted|burnout|drained|fatigue|thaka',
        'Lonely': r'lonely|alone|isolated|nobody|tanha|akela'
    }

config = Config()