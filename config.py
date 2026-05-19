import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'you-will-never-guess'
    UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload size
    
    # Whisper configuration
    WHISPER_MODEL = "small"  # options: tiny, base, small, medium, large
    
    # MFCC configuration
    SR = 22050
    N_MFCC = 13
