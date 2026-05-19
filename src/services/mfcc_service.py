import librosa
import numpy as np
import os
from flask import current_app

class MFCCService:
    @staticmethod
    def extract_mfcc(file_path):
        """
        Extract MFCC features from an audio file.
        Returns a list of MFCC means.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found at: {file_path}")

        try:
            # Load audio file using settings from config
            sr = current_app.config.get('SR', 22050)
            n_mfcc = current_app.config.get('N_MFCC', 13)
            
            y, sr = librosa.load(file_path, sr=sr)

            # Extract MFCC
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=n_mfcc
            )

            # Calculate mean across time axis
            mfcc_mean = np.mean(mfcc.T, axis=0)

            return mfcc_mean.tolist()

        except Exception as e:
            current_app.logger.error(f"Failed to process audio for MFCC: {str(e)}")
            raise e

    @staticmethod
    def extract_full_features(file_path):
        """
        Extract full audio features: MFCC mean+std, RMS, ZCR, Pitch, Spectral Contrast.
        Total features: 37
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found at: {file_path}")

        try:
            sr = current_app.config.get('SR', 22050)
            y, sr = librosa.load(file_path, sr=sr)

            features = []

            # MFCC (13 mean + 13 std)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features.extend(np.mean(mfcc.T, axis=0).tolist())
            features.extend(np.std(mfcc.T, axis=0).tolist())

            # RMS Energy (1)
            rms = librosa.feature.rms(y=y)
            features.append(float(np.mean(rms)))

            # Zero Crossing Rate (1)
            zcr = librosa.feature.zero_crossing_rate(y)
            features.append(float(np.mean(zcr)))

            # Pitch (2)
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_values = pitches[magnitudes > np.median(magnitudes)]
            pitch_values = pitch_values[pitch_values > 0]
            if len(pitch_values) > 0:
                features.append(float(np.mean(pitch_values)))
                features.append(float(np.std(pitch_values)))
            else:
                features.extend([0.0, 0.0])

            # Spectral Contrast (7)
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            features.extend(np.mean(contrast.T, axis=0).tolist())

            return features

        except Exception as e:
            current_app.logger.error(f"Failed to extract full audio features: {str(e)}")
            raise e
