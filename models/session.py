from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from datetime import datetime

class Phase(str, Enum):
    INTAKE = "intake"
    CHECKIN = "checkin"
    MAIN = "main"
    WRAPUP = "wrapup"
    CLOSED = "closed"

class Message(BaseModel):
    role: str
    content: str
    phase: str  # Store as string, not enum
    technique_context: Optional[str] = None
    timestamp: str = None  # Store as ISO string
    metadata: Optional[Dict[str, Any]] = None
    
    def __init__(self, **data):
        if 'timestamp' not in data or data['timestamp'] is None:
            data['timestamp'] = datetime.now().isoformat()
        elif isinstance(data['timestamp'], datetime):
            data['timestamp'] = data['timestamp'].isoformat()
        if 'phase' in data and isinstance(data['phase'], Phase):
            data['phase'] = data['phase'].value
        super().__init__(**data)

class IntakeData(BaseModel):
    phq9_score: Optional[int] = None
    gad7_score: Optional[int] = None
    presenting_concerns: List[str] = []
    goals: List[str] = []
    completed: bool = False

class CheckinData(BaseModel):
    mood_rating: Optional[int] = None
    sleep_quality: Optional[int] = None
    energy_level: Optional[int] = None
    homework_review: Optional[str] = None
    completed: bool = False

class MainSessionData(BaseModel):
    technique_used: Optional[str] = None
    worksheet_data: Optional[Dict[str, Any]] = None
    key_insights: List[str] = []
    completed: bool = False

class WrapupData(BaseModel):
    session_summary: Optional[str] = None
    homework_assigned: Optional[Dict[str, Any]] = None
    next_session_date: Optional[str] = None
    completed: bool = False

class Session(BaseModel):
    id: Optional[str] = None
    user_id: str
    session_number: int = 1
    phase: str = "intake"  # Store as string
    intake: IntakeData = IntakeData()
    checkin: CheckinData = CheckinData()
    main_session: MainSessionData = MainSessionData()
    wrapup: WrapupData = WrapupData()
    messages: List[Message] = []
    crisis_detected: bool = False
    detected_mood: Optional[str] = None
    created_at: str = None
    updated_at: str = None
    
    def __init__(self, **data):
        now = datetime.now().isoformat()
        if 'created_at' not in data or data['created_at'] is None:
            data['created_at'] = now
        elif isinstance(data['created_at'], datetime):
            data['created_at'] = data['created_at'].isoformat()
            
        if 'updated_at' not in data or data['updated_at'] is None:
            data['updated_at'] = now
        elif isinstance(data['updated_at'], datetime):
            data['updated_at'] = data['updated_at'].isoformat()
            
        if 'phase' in data and isinstance(data['phase'], Phase):
            data['phase'] = data['phase'].value
            
        super().__init__(**data)
    
    def dict(self, **kwargs):
        """Override dict to ensure JSON serialization"""
        d = super().dict(**kwargs)
        # Ensure all datetime are strings
        for key in ['created_at', 'updated_at']:
            if key in d and hasattr(d[key], 'isoformat'):
                d[key] = d[key].isoformat()
        # Convert messages
        if 'messages' in d:
            for msg in d['messages']:
                if 'timestamp' in msg and hasattr(msg['timestamp'], 'isoformat'):
                    msg['timestamp'] = msg['timestamp'].isoformat()
        return d