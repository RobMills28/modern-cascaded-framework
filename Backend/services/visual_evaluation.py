# services/visual_evaluation.py
import logging
import cv2
import numpy as np
import tempfile
import requests
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from scipy.stats import pearsonr
import librosa

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    
try:
    import lpips
    import torch
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

logger = logging.getLogger(__name__)

class VisualEvaluator:
    """Visual evaluation for video translation outputs"""
    
    def __init__(self):
        self.lpips_model = None
        if LPIPS_AVAILABLE:
            self.lpips_model = lpips.LPIPS(net='alex')
        
    def evaluate_visual_metrics(self, original_video_path: Path, translated_video_path: Path, 
                              translated_audio_path: Path, temp_dir: Path, process_id: str) -> Dict[str, Any]:
        """Main evaluation function that computes all visual metrics"""
        logger.info(f"[{process_id}] Computing visual evaluation metrics...")
        
        results = {}
        
        # 1. Lip-Sync Quality
        results['lip_sync_score'] = self._calculate_lip_sync_quality(
            translated_video_path, translated_audio_path, process_id
        )
        
        # 2. Visual Identity Preservation  
        results['visual_identity_similarity'] = self._calculate_visual_identity_similarity(
            original_video_path, translated_video_path, temp_dir, process_id
        )
        
        # 3. Visual Quality/Realism
        results['visual_quality_lpips'] = self._calculate_visual_quality(
            original_video_path, translated_video_path, temp_dir, process_id
        )
        
        # 4. Deepfake Detection Score
        results['deepfake_score'] = self._get_deepfake_score(translated_video_path, process_id)
        
        return results
    
    def _calculate_lip_sync_quality(self, video_path: Path, audio_path: Path, process_id: str) -> float:
        """Calculate lip-sync quality using MediaPipe landmarks and audio correlation"""
        logger.info(f"[{process_id}] Calculating lip-sync quality...")
        
        if not MEDIAPIPE_AVAILABLE:
            logger.warning(f"[{process_id}] MediaPipe not available, returning default lip-sync score")
            return 0.0
            
        try:
            # Initialise MediaPipe Face Mesh
            mp_face_mesh = mp.solutions.face_mesh
            face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Extract mouth openings from video
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0:
                logger.warning(f"[{process_id}] Could not get video FPS")
                return 0.0
                
            mouth_openings = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0]
                    
                    # Get mouth landmarks (upper and lower lip center points)
                    # Using MediaPipe face mesh landmark indices
                    upper_lip = landmarks.landmark[13]  # Upper lip center
                    lower_lip = landmarks.landmark[14]  # Lower lip center
                    
                    # Calculate mouth opening (Euclidean distance)
                    mouth_opening = np.sqrt(
                        (upper_lip.x - lower_lip.x)**2 + (upper_lip.y - lower_lip.y)**2
                    )
                    mouth_openings.append(mouth_opening)
                else:
                    mouth_openings.append(0.0)
                    
                frame_count += 1
                
            cap.release()
            
            # Extract audio envelope
            y, sr = librosa.load(str(audio_path), sr=16000)
            frame_length = int(sr / fps)
            
            audio_envelope = []
            for i in range(0, len(y), frame_length):
                chunk = y[i:i + frame_length]
                if len(chunk) > 0:
                    audio_envelope.append(np.mean(np.abs(chunk)))
                    
            # Calculate correlation
            min_len = min(len(mouth_openings), len(audio_envelope))
            if min_len > 1:
                correlation, _ = pearsonr(mouth_openings[:min_len], audio_envelope[:min_len])
                return float(correlation) if not np.isnan(correlation) else 0.0
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"[{process_id}] Lip-sync calculation failed: {e}")
            return 0.0
    
    def _calculate_visual_identity_similarity(self, original_video: Path, translated_video: Path, 
                                           temp_dir: Path, process_id: str) -> float:
        """Calculate facial identity similarity using DeepFace"""
        logger.info(f"[{process_id}] Calculating visual identity similarity...")
        
        if not DEEPFACE_AVAILABLE:
            logger.warning(f"[{process_id}] DeepFace not available, returning default identity score")
            return 0.0
            
        try:
            # Extract middle frames from both videos
            cap1 = cv2.VideoCapture(str(original_video))
            frame_count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            cap1.set(cv2.CAP_PROP_POS_FRAMES, frame_count1 // 2)
            ret1, frame1 = cap1.read()
            cap1.release()
            
            cap2 = cv2.VideoCapture(str(translated_video))
            frame_count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_count2 // 2)
            ret2, frame2 = cap2.read()
            cap2.release()
            
            if not ret1 or not ret2:
                logger.warning(f"[{process_id}] Could not extract frames for identity comparison")
                return 0.0
                
            # Save temporary frames
            frame1_path = temp_dir / f"{process_id}_original_frame.jpg"
            frame2_path = temp_dir / f"{process_id}_translated_frame.jpg"
            cv2.imwrite(str(frame1_path), frame1)
            cv2.imwrite(str(frame2_path), frame2)
            
            # Calculate similarity using DeepFace
            result = DeepFace.verify(
                str(frame1_path), 
                str(frame2_path),
                model_name="ArcFace",
                enforce_detection=False
            )
            
            # DeepFace returns distance, convert to similarity (lower distance = higher similarity)
            distance = result['distance']
            similarity = 1.0 / (1.0 + distance)  # Convert distance to similarity score
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"[{process_id}] Visual identity similarity calculation failed: {e}")
            return 0.0
    
    def _calculate_visual_quality(self, original_video: Path, translated_video: Path, 
                                temp_dir: Path, process_id: str) -> float:
        """Calculate visual quality using LPIPS perceptual metric"""
        logger.info(f"[{process_id}] Calculating visual quality (LPIPS)...")
        
        if not LPIPS_AVAILABLE:
            logger.warning(f"[{process_id}] LPIPS not available, using basic quality metric")
            return self._calculate_basic_visual_quality(original_video, translated_video, process_id)
            
        try:
            # Extract middle frames
            cap1 = cv2.VideoCapture(str(original_video))
            frame_count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            cap1.set(cv2.CAP_PROP_POS_FRAMES, frame_count1 // 2)
            ret1, frame1 = cap1.read()
            cap1.release()
            
            cap2 = cv2.VideoCapture(str(translated_video))
            frame_count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_count2 // 2)
            ret2, frame2 = cap2.read()
            cap2.release()
            
            if not ret1 or not ret2:
                return 0.0
                
            # Preprocess frames for LPIPS
            def preprocess_frame(frame):
                # Convert to RGB and resize
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (224, 224))
                # Convert to tensor and normalize to [-1, 1]
                tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float()
                tensor = (tensor / 255.0) * 2.0 - 1.0
                return tensor.unsqueeze(0)
            
            tensor1 = preprocess_frame(frame1)
            tensor2 = preprocess_frame(frame2)
            
            # Calculate LPIPS distance
            with torch.no_grad():
                lpips_distance = self.lpips_model(tensor1, tensor2)
            
            return float(lpips_distance.item())
            
        except Exception as e:
            logger.error(f"[{process_id}] LPIPS calculation failed: {e}")
            return self._calculate_basic_visual_quality(original_video, translated_video, process_id)
    
    def _calculate_basic_visual_quality(self, original_video: Path, translated_video: Path, process_id: str) -> float:
        """Fallback basic visual quality metric using SSIM"""
        try:
            from skimage.metrics import structural_similarity as ssim
            
            # Extract frames
            cap1 = cv2.VideoCapture(str(original_video))
            frame_count1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
            cap1.set(cv2.CAP_PROP_POS_FRAMES, frame_count1 // 2)
            ret1, frame1 = cap1.read()
            cap1.release()
            
            cap2 = cv2.VideoCapture(str(translated_video))
            frame_count2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_count2 // 2)
            ret2, frame2 = cap2.read()
            cap2.release()
            
            if not ret1 or not ret2:
                return 0.0
                
            # Convert to grayscale and resize
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            
            # Resize to same dimensions
            height, width = min(gray1.shape[0], gray2.shape[0]), min(gray1.shape[1], gray2.shape[1])
            gray1 = cv2.resize(gray1, (width, height))
            gray2 = cv2.resize(gray2, (width, height))
            
            ssim_score = ssim(gray1, gray2)
            return float(ssim_score)
            
        except Exception as e:
            logger.error(f"[{process_id}] Basic visual quality calculation failed: {e}")
            return 0.0
    
    def _get_deepfake_score(self, video_path: Path, process_id: str) -> float:
        """Basic deepfake detection using video quality heuristics"""
        logger.info(f"[{process_id}] Running basic deepfake detection...")
        
        try:
            # Extract middle frame
            cap = cv2.VideoCapture(str(video_path))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return 0.5
                
            # Simple heuristics that correlate with synthetic content
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Check for compression artifacts (synthetic videos often have different patterns)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Check for unnatural smoothness (over-smoothed synthetic faces)
            blur_measure = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Simple scoring based on these features
            # Higher blur and lower edge variance often indicate synthetic content
            if laplacian_var < 100:  # Very smooth, potentially synthetic
                score = 0.7
            elif laplacian_var < 200:  # Moderately smooth
                score = 0.4
            else:  # Good edge definition, likely real
                score = 0.2
                
            return float(score)
            
        except Exception as e:
            logger.error(f"[{process_id}] Basic deepfake detection failed: {e}")
            return 0.5