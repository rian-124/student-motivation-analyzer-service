from flask import Flask
from flask_cors import CORS
from flasgger import Swagger
from config import Config
import os

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize Swagger
    swagger = Swagger(app, template={
        "info": {
            "title": "Student Motivation Analyzer - AI Service",
            "description": "AI Service for Audio Feature Extraction (MFCC) and Speech-to-Text (Whisper)",
            "version": "1.0.0"
        }
    })

    # Initialize CORS
    CORS(app)

    # Ensure upload folder exists
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])

    # Register blueprints
    from src.api.audio_routes import audio_bp
    app.register_blueprint(audio_bp, url_prefix='/api/audio')

    @app.route('/health', methods=['GET'])
    def health_check():
        return {'status': 'healthy', 'message': 'Audio processing service is running'}, 200

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)
