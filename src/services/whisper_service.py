import whisper
import os
from flask import current_app

class WhisperService:
    _model = None

    @classmethod
    def get_model(cls):
        """Lazy load the Whisper model."""
        if cls._model is None:
            model_name = current_app.config.get('WHISPER_MODEL', 'base')
            current_app.logger.info(f"Loading Whisper model: {model_name}...")
            cls._model = whisper.load_model(model_name)
        return cls._model

    @classmethod
    def transcribe(cls, file_path):
        """
        Transcribe an audio file to text using Whisper.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found at: {file_path}")

        try:
            model = cls.get_model()
            # Added language hint and prompt for better accuracy in Indonesian academic context
            result = model.transcribe(
                file_path, 
                language='id', 
                initial_prompt="Ini adalah rekaman suara mahasiswa yang sedang menceritakan pengalaman belajar di mata kuliah, dosen, materi, pemrograman, dan motivasi belajar."
            )
            return result['text'].strip()
        except Exception as e:
            current_app.logger.error(f"Whisper transcription failed: {str(e)}")
            raise e
