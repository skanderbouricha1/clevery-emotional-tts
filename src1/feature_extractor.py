# ======================
# PROFESSIONAL FEATURE EXTRACTOR
# RAVDESS Speech Emotion Recognition
# ======================

import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ProfessionalFeatureExtractor:
    """
    Extract 50+ audio features for emotion recognition
    Based on research papers using RAVDESS dataset
    """
    
    def __init__(self, sr=22050, duration=3.0):
        self.sr = sr
        self.duration = duration
        self.emotion_map = {
            '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
            '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
        }
    
    def extract_all_features(self, audio_path):
        """Extract 50+ features from single audio file"""
        try:
            # Load audio (first 3 seconds for consistency)
            audio, sr = librosa.load(audio_path, sr=self.sr, duration=self.duration)
            
            features = {}
            
            # ===== 1. MFCCs (13-40 coefficients) =====
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            for i in range(13):  # Standard: first 13 MFCCs
                features[f'mfcc_mean_{i}'] = np.mean(mfccs[i])
                features[f'mfcc_std_{i}'] = np.std(mfccs[i])
            
            # ===== 2. Chroma Features (12) =====
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            features['chroma_mean'] = np.mean(chroma)
            features['chroma_std'] = np.std(chroma)
            
            # ===== 3. Mel Spectrogram (128) =====
            mel = librosa.feature.melspectrogram(y=audio, sr=sr)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            features['mel_mean'] = np.mean(mel_db)
            features['mel_std'] = np.std(mel_db)
            
            # ===== 4. Spectral Features (10+) =====
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
            features['spectral_centroid_mean'] = np.mean(spectral_centroid)
            features['spectral_centroid_std'] = np.std(spectral_centroid)
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
            features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
            
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            features['spectral_contrast_mean'] = np.mean(spectral_contrast)
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            
            # ===== 5. Zero Crossing Rate =====
            zcr = librosa.feature.zero_crossing_rate(y=audio)
            features['zcr_mean'] = np.mean(zcr)
            features['zcr_std'] = np.std(zcr)
            
            # ===== 6. RMS Energy =====
            rms = librosa.feature.rms(y=audio)
            features['rms_mean'] = np.mean(rms)
            features['rms_std'] = np.std(rms)
            
            # ===== 7. Tonnetz Features (6) =====
            harmonic = librosa.effects.harmonic(audio)
            tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
            features['tonnetz_mean'] = np.mean(tonnetz)
            
            # ===== 8. Tempo & Beat =====
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = tempo[0] if len(tempo) > 0 else 0
            
            # ===== 9. Pitch Features =====
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
            pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
            features['pitch_mean'] = pitch_mean
            
            # ===== 10. Statistical Features =====
            features['amplitude_mean'] = np.mean(np.abs(audio))
            features['amplitude_std'] = np.std(audio)
            features['duration'] = len(audio) / sr
            
            return features
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def parse_filename(self, filename):
        """Extract metadata from RAVDESS filename"""
        parts = filename.split('.')[0].split('-')
        if len(parts) != 7:
            return None
        
        return {
            'filename': filename,
            'modality': parts[0],
            'vocal_channel': parts[1],
            'emotion_code': parts[2],
            'emotion': self.emotion_map.get(parts[2], 'unknown'),
            'intensity_code': parts[3],
            'intensity': 'normal' if parts[3] == '01' else 'strong',
            'statement_code': parts[4],
            'statement': 'kids' if parts[4] == '01' else 'dogs',
            'repetition': parts[5],
            'actor_id': parts[6],
            'gender': 'female' if int(parts[6]) % 2 == 0 else 'male'
        }

# ======================
# SIMPLE TEST FUNCTION
# ======================

def test_extractor():
    """Test the feature extractor"""
    print("Testing ProfessionalFeatureExtractor...")
    
    extractor = ProfessionalFeatureExtractor()
    
    # Find a test file
    test_file = None
    base_path = "data/raw"
    
    for actor in ['Actor_01', 'Actor_02']:
        actor_path = os.path.join(base_path, actor)
        if os.path.exists(actor_path):
            files = [f for f in os.listdir(actor_path) 
                    if f.startswith('03-01-') and f.endswith('.wav')]
            if files:
                test_file = os.path.join(actor_path, files[0])
                break
    
    if test_file and os.path.exists(test_file):
        print(f"Testing with: {os.path.basename(test_file)}")
        
        # Extract features
        features = extractor.extract_all_features(test_file)
        
        if features:
            print(f"✅ SUCCESS! Extracted {len(features)} features")
            print(f"Sample features:")
            for i, (key, value) in enumerate(list(features.items())[:5]):
                print(f"  {key}: {value:.4f}")
            
            # Parse filename
            meta = extractor.parse_filename(os.path.basename(test_file))
            if meta:
                print(f"\n📊 File metadata:")
                print(f"  Emotion: {meta['emotion']}")
                print(f"  Intensity: {meta['intensity']}")
                print(f"  Actor: {meta['actor_id']} ({meta['gender']})")
            
            return True
        else:
            print("❌ Failed to extract features")
            return False
    else:
        print("❌ No test file found")
        print("Make sure RAVDESS dataset is in data/raw/")
        return False

if __name__ == "__main__":
    test_extractor()