from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from services.session_manager import SessionManager
from models.session import Phase
import uvicorn
import traceback

app = FastAPI(
    title="Sakoon Therapy API",
    description="AI-powered mental health therapy sessions",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session_manager = SessionManager()

class MessageRequest(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None

class CloseSessionRequest(BaseModel):
    session_id: str

@app.get("/")
async def root():
    return {"message": "Sakoon Therapy API", "status": "running"}

@app.post("/session/start")
async def start_session(user_id: str):
    try:
        print(f"\n=== START SESSION ===")
        print(f"user_id: {user_id}")
        
        session = session_manager.get_or_create_session(user_id)
        session_id = f"{user_id}_{session.session_number}"
        
        # Test serialization
        try:
            session_dict = session.dict()
            print(f"✓ Serialization OK")
            print(f"session_id: {session_id}")
            print(f"phase: {session.phase}")
        except Exception as e:
            print(f"✗ Serialization FAILED: {e}")
            raise HTTPException(status_code=500, detail=f"Serialization error: {str(e)}")
        
        return {
            "success": True,
            "session": session_dict,
            "session_id": session_id,
            "message": f"Session {session.session_number} started"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"START ERROR: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/session/send")
async def send_message(request: MessageRequest):
    try:
        print(f"\n=== SEND MESSAGE ===")
        print(f"user_id: {request.user_id}")
        print(f"session_id: {request.session_id}")
        print(f"message: {request.message[:50]}...")
        
        # If no session_id, create new
        if not request.session_id:
            session = session_manager.get_or_create_session(request.user_id)
            request.session_id = f"{request.user_id}_{session.session_number}"
            print(f"Created new session_id: {request.session_id}")
        
        # Verify session exists
        if request.session_id not in session_manager.sessions:
            print(f"Session not found! Available: {list(session_manager.sessions.keys())}")
            # Recreate
            session = session_manager.get_or_create_session(request.user_id)
            request.session_id = f"{request.user_id}_{session.session_number}"
            print(f"Recreated: {request.session_id}")
        
        # Process message
        result = await session_manager.process_message(request.session_id, request.message)
        
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        
        print(f"✓ Message processed successfully")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"SEND ERROR: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/session/close")
async def close_session(request: CloseSessionRequest):
    try:
        print(f"\n=== CLOSE SESSION ===")
        print(f"session_id: {request.session_id}")
        
        if request.session_id not in session_manager.sessions:
            print("Session not found in memory; returning graceful close response.")
            return {
                "success": True,
                "summary": "Session completed.",
                "session": None,
                "warning": "Session was already closed or expired.",
            }
        
        result = await session_manager.close_session(request.session_id)
        
        if "error" in result:
            print(f"Close session fallback: {result['error']}")
            return {
                "success": True,
                "summary": "Session completed.",
                "session": session_manager.sessions.get(request.session_id).dict() if request.session_id in session_manager.sessions else None,
                "warning": result["error"],
            }
        
        print(f"✓ Session closed")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"CLOSE ERROR: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    try:
        session = session_manager.sessions.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"success": True, "session": session.dict()}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/techniques")
async def get_techniques():
    try:
        return {
            "success": True,
            "techniques": session_manager.techniques_db
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=3000, reload=False)