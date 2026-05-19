from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
import os
import uuid
from src.services.mfcc_service import MFCCService
from src.services.whisper_service import WhisperService
from src.services.prediction_service import PredictionService

audio_bp = Blueprint('audio', __name__)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'ogg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@audio_bp.route('/process', methods=['POST'])
def process_audio():
    # ... (header omitted for brevity, but it's there in the file)
    """
    Process audio: Extract MFCC, Transcribe with Whisper, and Predict Motivation
    ---
    tags:
      - Audio Processing
    parameters:
      - name: file
        in: formData
        type: file
        required: true
        description: Audio file to process (.wav, .mp3, .m4a, .ogg)
    responses:
      200:
        description: Successful processing and prediction
        schema:
          properties:
            success:
              type: boolean
            data:
              type: object
              properties:
                mfcc:
                  type: array
                  items:
                    type: number
                transcription:
                  type: string
                prediction:
                  type: object
                  properties:
                    prediction:
                      type: string
                    confidence:
                      type: number
                    probabilities:
                      type: array
                      items:
                        type: number
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = secure_filename(f"{uuid.uuid4()}.{ext}")
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(file_path)
            
            # 1. Extract MFCC
            mfcc_features = MFCCService.extract_full_features(file_path)
            
            # 2. Transcribe with Whisper
            transcription = WhisperService.transcribe(file_path)
            
            # 3. Predict Motivation using Model
            prediction_result = PredictionService.predict(transcription, mfcc_features)
            
            # Clean up
            os.remove(file_path)
            
            return jsonify({
                'success': True,
                'data': {
                    'mfcc': mfcc_features,
                    'transcription': transcription,
                    'prediction': prediction_result
                }
            }), 200
            
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@audio_bp.route('/mfcc', methods=['POST'])
def get_mfcc():
    """
    Extract MFCC features only
    ---
    tags:
      - Audio Processing
    parameters:
      - name: file
        in: formData
        type: file
        required: true
        description: Audio file to extract MFCC from
    responses:
      200:
        description: MFCC extracted successfully
        schema:
          properties:
            mfcc:
              type: array
              items:
                type: number
      400:
        description: Invalid request
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(f"mfcc_{uuid.uuid4()}.wav")
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        try:
            file.save(file_path)
            mfcc = MFCCService.extract_full_features(file_path)
            os.remove(file_path)
            return jsonify({'mfcc': mfcc}), 200
        except Exception as e:
            if os.path.exists(file_path): os.remove(file_path)
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file'}), 400

@audio_bp.route('/transcribe', methods=['POST'])
def transcribe_only():
    """
    Transcribe audio to text only
    ---
    tags:
      - Audio Processing
    parameters:
      - name: file
        in: formData
        type: file
        required: true
        description: Audio file to transcribe
    responses:
      200:
        description: Transcription successful
        schema:
          properties:
            transcription:
              type: string
      400:
        description: Invalid request
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(f"stt_{uuid.uuid4()}.wav")
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        try:
            file.save(file_path)
            text = WhisperService.transcribe(file_path)
            os.remove(file_path)
            return jsonify({'transcription': text}), 200
        except Exception as e:
            if os.path.exists(file_path): os.remove(file_path)
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file'}), 400
