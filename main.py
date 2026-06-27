import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
import mysql.connector
from dotenv import load_dotenv
import cv2
import numpy as np
import base64
from insightface.app import FaceAnalysis

# Load Environment Variables
load_dotenv()

# Initialize FastAPI App
app = FastAPI(title="HRM Face Recognition API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database Connection Helper
def get_db_connection():
    try:
        return mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "hrm_db")
        )
    except Exception as e:
        print(f"Database connection error: {e}")
        return None

# Initialize InsightFace Model
# This downloads the models automatically if not present (to ~/.insightface/models)
print("Loading InsightFace Model (This may take a moment...)")
face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("InsightFace Model Loaded Successfully!")

# Helper: Decode Base64 Image to OpenCV Format
def decode_image(base64_string: str):
    try:
        # Remove data URI scheme prefix if present
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]
        
        img_data = base64.b64decode(base64_string)
        np_arr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid image format")

import json
from pydantic import BaseModel

class FaceData(BaseModel):
    user_id: int
    image: str

@app.post("/register")
async def register_face(data: FaceData):
    user_id = data.user_id
    image = data.image
    try:
        # 1. Decode base64 image
        img = decode_image(image)
        
        # 2. Extract faces
        faces = face_app.get(img)
        if len(faces) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image")
        if len(faces) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected. Please ensure only one person is in frame.")
        
        # 3. Get the 512D embedding
        embedding = faces[0].embedding.tolist() # Convert numpy array to list for JSON
        
        # 4. Save to Database
        db = get_db_connection()
        if not db:
            raise HTTPException(status_code=500, detail="Database connection failed")
        
        cursor = db.cursor()
        
        # Check if already registered
        cursor.execute("SELECT id FROM face_embeddings WHERE user_id = %s", (user_id,))
        if cursor.fetchone():
            cursor.close()
            db.close()
            raise HTTPException(status_code=400, detail="Face is already registered for this user")
            
        cursor.execute(
            "INSERT INTO face_embeddings (user_id, embedding) VALUES (%s, %s)",
            (user_id, json.dumps(embedding))
        )
        db.commit()
        cursor.close()
        db.close()
        
        return {"success": True, "message": "Face registered successfully"}
        
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        print(f"Error during registration: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during registration")

@app.post("/verify")
async def verify_face(data: FaceData):
    user_id = data.user_id
    image = data.image
    try:
        # 1. Decode base64 image
        img = decode_image(image)
        
        # 2. Extract faces
        faces = face_app.get(img)
        if len(faces) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the live photo")
        if len(faces) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected. Please ensure only the employee is in frame.")
            
        live_embedding = faces[0].embedding
        
        # 3. Fetch registered embedding from Database
        db = get_db_connection()
        if not db:
            raise HTTPException(status_code=500, detail="Database connection failed")
            
        cursor = db.cursor()
        cursor.execute("SELECT embedding FROM face_embeddings WHERE user_id = %s", (user_id,))
        result = cursor.fetchone()
        cursor.close()
        db.close()
        
        if not result:
            raise HTTPException(status_code=404, detail="No face registered for this user")
            
        registered_embedding = np.array(json.loads(result[0]))
        
        # 4. Compute Cosine Similarity
        # Since InsightFace embeddings are usually normalized, dot product is cosine similarity
        # But we do full cosine similarity formula to be safe
        similarity = np.dot(live_embedding, registered_embedding) / (np.linalg.norm(live_embedding) * np.linalg.norm(registered_embedding))
        
        print(f"User {user_id} Face Similarity: {similarity}")
        
        THRESHOLD = 0.50 # General threshold for InsightFace Buffalo_l model
        
        if similarity >= THRESHOLD:
            return {"verified": True, "similarity": float(similarity)}
        else:
            return {"verified": False, "similarity": float(similarity), "message": "Face does not match registered employee"}
            
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        print(f"Error during verification: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during verification")
