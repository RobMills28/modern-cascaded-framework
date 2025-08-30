# services/video_routes.py
import os
import time
import torch
import logging
import tempfile
import numpy as np
from pathlib import Path
from flask import Response, stream_with_context 
from werkzeug.utils import secure_filename
import json
import subprocess
import base64
import torchaudio
import sys 
import shutil
from typing import Generator, Dict, Any, Union, Optional, Tuple
import uuid
import requests
from datetime import datetime
from audiowmark import WaterMark

from .audio_processor import AudioProcessor
from .translation_strategy import TranslationBackend 

MUSETALK_API_URL = os.getenv("MUSETALK_API_URL", "http://localhost:8003")

logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self):
        logger.info("Initializing VideoProcessor (relies on passed-in backend for translation)")
        self.audio_processor = AudioProcessor()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.base_project_dir = Path(__file__).resolve().parent.parent 
        self.base_temp_dir = self.base_project_dir / 'temp_video_processing_requests' 
        self.base_temp_dir.mkdir(parents=True, exist_ok=True) 
        logger.info(f"VideoProcessor base temp directory for requests: {self.base_temp_dir.resolve()}")

    def _convert_to_mp4(self, input_path: Path, output_path: Path) -> Path:
        """Converts any video file to a standard MP4 format."""
        logger.info(f"Converting video {input_path.name} to MP4 format at {output_path}.")
        command = [
            'ffmpeg', '-y', '-i', str(input_path), 
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', 
            '-c:a', 'aac', '-b:a', '128k', 
            str(output_path)
        ]
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
            logger.info("Video successfully converted to MP4.")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg conversion failed. STDERR: {e.stderr}")
            raise ValueError(f"FFmpeg conversion error: {e.stderr}")
        except Exception as e:
            logger.error(f"An unexpected error occurred during video conversion: {e}", exc_info=True)
            raise
    
    def _progress_event(self, progress: int, phase: str) -> str:
        logger.debug(f"Progress: {progress}% - {phase}")
        return f"data: {json.dumps({'progress': progress, 'phase': phase})}\n\n"

    def _cleanup_request_files(self, request_dir: Path):
        if request_dir and request_dir.exists() and request_dir.is_dir():
            if not str(request_dir.resolve()).startswith(str(self.base_temp_dir.resolve())):
                logger.error(f"CRITICAL SECURITY: Attempt to delete directory outside base temp path: {request_dir}. Aborting cleanup for this path.")
                return
            logger.info(f"Cleaning up temporary request directory: {request_dir}")
            try:
                shutil.rmtree(request_dir)
                logger.info(f"Successfully removed {request_dir}")
            except Exception as e:
                logger.error(f"Failed to cleanup request directory {request_dir}: {str(e)}")
        else:
            logger.debug(f"Cleanup skipped: Temporary request directory {request_dir} not found or not a directory.")

    def extract_audio(self, video_path: Path, request_temp_dir: Path) -> Path:
        audio_output_path = request_temp_dir / f"{video_path.stem}_extracted_audio.wav"
        logger.info(f"Extracting audio from {video_path} to {audio_output_path}")
        try:
            command = ['ffmpeg', '-y', '-i', str(video_path), 
                       '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', 
                       str(audio_output_path)]
            logger.debug(f"FFmpeg audio extraction command: {' '.join(command)}")
            result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
            if result.returncode != 0:
                logger.error(f"FFmpeg audio extraction failed. STDERR: {result.stderr}")
                raise ValueError(f"FFmpeg audio extraction error: {result.stderr}")
            if not audio_output_path.exists() or audio_output_path.stat().st_size == 0:
                raise ValueError("FFmpeg audio extraction produced empty/no file.")
            logger.info(f"Audio extracted: {audio_output_path} (size: {audio_output_path.stat().st_size} bytes)")
            return audio_output_path
        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg audio extraction timed out for {video_path}.")
            raise TimeoutError("Audio extraction timed out.")
        except Exception as e: 
            logger.error(f"General error in extract_audio: {e}", exc_info=True)
            raise

    def save_audio_tensor(self, audio_tensor: torch.Tensor, output_path: Path, sample_rate: int = 16000):
        logger.info(f"Saving audio tensor shape {audio_tensor.shape} to {output_path}")
        try:
            waveform_to_save = audio_tensor.squeeze().cpu()
            if waveform_to_save.ndim == 0: waveform_to_save = waveform_to_save.unsqueeze(0)
            if waveform_to_save.ndim == 1: waveform_to_save = waveform_to_save.unsqueeze(0)
            torchaudio.save(str(output_path), waveform_to_save, sample_rate=sample_rate)
            if not output_path.exists() or output_path.stat().st_size == 0:
                 raise ValueError(f"Torchaudio save failed for {output_path}")
            logger.info(f"Audio tensor saved: {output_path} (size: {output_path.stat().st_size} bytes)")
        except Exception as e:
            logger.error(f"Failed to save audio tensor to {output_path}: {e}", exc_info=True); raise

    # REPLACE the old apply_lip_sync method in VideoProcessor class with this one.
    def apply_lip_sync(self, original_video_path: Path, translated_audio_path: Path, lip_synced_video_output_path: Path) -> bool:
        """
        Calls Wav2Lip locally using a robust subprocess call with enhanced logging and error capture.
        This is the definitive debugging approach.
        """
        request_id_short = lip_synced_video_output_path.stem.split('_')[0]
        logger.info(f"[{request_id_short}] Applying lip sync locally using Wav2Lip.")

        try:
            # --- Define Correct, Robust Paths ---
            # This robustly finds the project root ('Expressive Translation')
            project_root = Path(__file__).resolve().parent.parent.parent
            
            # Path to the directory containing the Wav2Lip scripts
            wav2lip_dir = project_root / 'Backend' / 'services' / 'wav2lip'
            
            # Path to the inference script itself
            inference_script = wav2lip_dir / 'inference.py'
            
            # Correct path to the main model checkpoint in the project root
            checkpoint_path = project_root / 'checkpoints' / 'wav2lip_gan.pth'

            # Get the path to the python executable from our active conda environment
            conda_python_executable = shutil.which("python")
            if not conda_python_executable:
                logger.error("FATAL: Could not find the python executable. Is the 'speech_env' conda environment active?")
                return False

            # --- Build the Final, Correct Command ---
            command = [
                conda_python_executable,
                str(inference_script),
                '--checkpoint_path', str(checkpoint_path),
                '--face', str(original_video_path),
                '--audio', str(translated_audio_path),
                '--outfile', str(lip_synced_video_output_path),
            ]

            logger.info(f"[{request_id_short}] Executing Wav2Lip command: {' '.join(command)}")
            logger.debug(f"[{request_id_short}] Running from directory: {str(wav2lip_dir)}")

            # --- Execute with Full Error Capture ---
            # This runs the command from within the 'wav2lip' directory, which solves all import issues.
            # It captures all output (stdout and stderr) for complete debugging.
            result = subprocess.run(
                command,
                cwd=str(wav2lip_dir),
                capture_output=True,
                text=True,
                timeout=1800  # 30 minute timeout
            )

            # --- Log All Output for Analysis ---
            # This is the most important part for debugging.
            if result.stdout:
                logger.info(f"[{request_id_short}] Wav2Lip STDOUT:\n{result.stdout}")
            if result.stderr:
                # We log stderr as an ERROR to make it stand out.
                logger.error(f"[{request_id_short}] Wav2Lip STDERR:\n{result.stderr}")

            # --- Check the Result ---
            if result.returncode == 0 and lip_synced_video_output_path.exists() and lip_synced_video_output_path.stat().st_size > 1000:
                logger.info(f"[{request_id_short}] Wav2Lip process completed successfully.")
                return True
            else:
                logger.error(f"[{request_id_short}] Wav2Lip process failed. Return Code: {result.returncode}")
                logger.error(f"[{request_id_short}] Please check the STDERR log above for the detailed error message from the script.")
                return False

        except subprocess.TimeoutExpired:
            logger.error(f"[{request_id_short}] Wav2Lip process timed out after 30 minutes.")
            return False
        except Exception as e:
            logger.error(f"[{request_id_short}] A fatal exception occurred while trying to run the Wav2Lip subprocess: {e}", exc_info=True)
            return False
            
    def combine_audio_video(self, final_audio_path: Path, original_video_path: Path, output_video_path: Path):
        request_id_short = output_video_path.stem.split('_')[0] 
        logger.info(f"[{request_id_short}] Combining audio '{final_audio_path.name}' with video from '{original_video_path.name}' into '{output_video_path.name}'")
        command = [
            'ffmpeg', '-y',
            '-i', str(original_video_path),   
            '-i', str(final_audio_path),     
            '-map', '0:v:0',                 
            '-map', '1:a:0',                 
            '-c:v', 'copy',                  
            '-c:a', 'aac',                   
            '-shortest',                     
            str(output_video_path)
        ]
        logger.debug(f"[{request_id_short}] FFmpeg combine command: {' '.join(command)}")
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
            if result.returncode != 0:
                logger.error(f"[{request_id_short}] FFmpeg combine failed. STDERR: {result.stderr}")
                raise ValueError(f"FFmpeg combine error: {result.stderr}")
            if not output_video_path.exists() or output_video_path.stat().st_size == 0:
                raise ValueError("FFmpeg combine produced empty/no file.")
            logger.info(f"[{request_id_short}] Final video saved by combine_audio_video: {output_video_path}")
        except subprocess.TimeoutExpired:
            logger.error(f"[{request_id_short}] FFmpeg combine_audio_video timed out for {original_video_path.name}.")
            raise TimeoutError("Video and audio combination timed out.")
        except Exception as e: 
            logger.error(f"[{request_id_short}] General error in combine_audio_video: {e}", exc_info=True); raise

    def process_video(self, video_file_storage, target_language: str, backend_instance: TranslationBackend, apply_lip_sync_enabled: bool, original_text: Optional[str] = None, source_language: str = 'eng') -> Generator[str, None, None]:

        request_id = str(uuid.uuid4())
        request_temp_dir = self.base_temp_dir / request_id
        request_temp_dir.mkdir(exist_ok=True)
        phase_logger_str = f"[{request_id}]"
        logger.info(f"{phase_logger_str} VideoProcessing START. Target: {target_language}")
        
        try:
            # Step 1: File Handling
            current_phase_for_error = "Saving and analyzing video"
            yield self._progress_event(5, current_phase_for_error)
            temp_original_video_path = request_temp_dir / secure_filename(video_file_storage.filename)
            video_file_storage.save(str(temp_original_video_path))
            extracted_original_audio_path = self.extract_audio(temp_original_video_path, request_temp_dir)
            audio_tensor = self.audio_processor.process_audio(str(extracted_original_audio_path))

            # Step 2: Generate Temporally-Mapped Translated Audio
            current_phase_for_error = "Translating speech with temporal mapping"
            yield self._progress_event(20, current_phase_for_error)
            
            translation_result = backend_instance.translate_speech(
                audio_tensor=audio_tensor, 
                source_lang=source_language,
                target_lang=target_language,
                original_video_path=temp_original_video_path,
                original_text=original_text
            )

            # Store the final video path for visual evaluation (will be set later)
            final_video_to_serve_path = None
            mapped_audio_tensor = translation_result["audio"]
            source_text, target_text = translation_result["transcripts"]["source"], translation_result["transcripts"]["target"]

            # Step 3: Save Final Audio
            path_for_final_audio = request_temp_dir / f"{request_id}_mapped_audio.wav"
            self.save_audio_tensor(mapped_audio_tensor, path_for_final_audio)

            # Create and embed watermark
            provenance_data = {
                "timestamp": datetime.now().isoformat(),
                "source_lang": "eng",
                "target_lang": target_language,
                "pipeline": "cascaded",
                "request_id": request_id
            }

            try:
                # Embed watermark in the final audio
                watermarked_path = WaterMark.add_watermark(
                    str(path_for_final_audio), 
                    json.dumps(provenance_data).encode('utf-8')
                )
                # Replace the original with watermarked version
                WaterMark.write_audio(watermarked_path, str(path_for_final_audio))
                logger.info(f"{phase_logger_str} Watermark embedded: {json.dumps(provenance_data)}")
            except Exception as e:
                logger.warning(f"{phase_logger_str} Watermarking failed: {e}")
            
            # Log duration comparison
            original_duration = len(audio_tensor.squeeze()) / 16000
            mapped_duration = len(mapped_audio_tensor.squeeze()) / 16000
            logger.info(f"TEMPORAL MAPPING: Original {original_duration:.2f}s -> Mapped {mapped_duration:.2f}s")

            # Step 4: Apply Lip-Sync or Combine Audio
            final_video_to_serve_path = None
            if apply_lip_sync_enabled:
                current_phase_for_error = "Applying lip synchronization"
                yield self._progress_event(60, "Applying lip synchronization...")
                
                path_for_lip_synced_video = request_temp_dir / f"{request_id}_lip_synced_video.mp4"
                
                # Set the translated video path for visual evaluation
                backend_instance._current_translated_video_path = path_for_lip_synced_video
                
                lip_sync_success = self.apply_lip_sync(temp_original_video_path, path_for_final_audio, path_for_lip_synced_video)
                
                if lip_sync_success:
                   final_video_to_serve_path = path_for_lip_synced_video

                   # Run visual evaluation
                   try:
                       from .visual_evaluation import VisualEvaluator
                       visual_evaluator = VisualEvaluator()
                       visual_metrics = visual_evaluator.evaluate_visual_metrics(
                           original_video_path=temp_original_video_path,
                           translated_video_path=final_video_to_serve_path,
                           translated_audio_path=path_for_final_audio,
                           temp_dir=request_temp_dir,
                           process_id=request_id
                       )
                       logger.info(f"{phase_logger_str} Visual metrics: {visual_metrics}")
                       
                       # Add visual emotion analysis
                       try:
                           from .evaluation_helpers import get_visual_emotion
                           temp_emotion_path = request_temp_dir
                           original_visual_emotion = get_visual_emotion(temp_original_video_path, temp_emotion_path)
                           translated_visual_emotion = get_visual_emotion(final_video_to_serve_path, temp_emotion_path)
                           emotion_consistent = (original_visual_emotion == translated_visual_emotion)
                           logger.info(f"{phase_logger_str} Visual emotion - Original: {original_visual_emotion}, Translated: {translated_visual_emotion}, Consistent: {emotion_consistent}")
                       except Exception as e:
                           logger.warning(f"{phase_logger_str} Visual emotion analysis failed: {e}")
                           
                   except Exception as e:
                       logger.error(f"{phase_logger_str} Visual evaluation failed: {e}")
                else:
                   logger.warning("Lip sync failed. Fallback: Merging audio with original video.")
                   fallback_path = request_temp_dir / "fallback_video.mp4"
                   self.combine_audio_video(path_for_final_audio, temp_original_video_path, fallback_path)
                   final_video_to_serve_path = fallback_path
            else:
               logger.info("Lip sync disabled. Combining audio with original video.")
               combined_path = request_temp_dir / "combined_video.mp4"
               self.combine_audio_video(path_for_final_audio, temp_original_video_path, combined_path)
               final_video_to_serve_path = combined_path
                
            # Step 5: Finalization
            if not final_video_to_serve_path or not final_video_to_serve_path.exists():
                raise IOError("Final video file was not created.")

            yield self._progress_event(95, "Finalizing...")
            with open(final_video_to_serve_path, 'rb') as f_video:
                video_data_b64 = base64.b64encode(f_video.read()).decode('utf-8')

            yield f"data: {json.dumps({'result': video_data_b64, 'transcripts': {'source': source_text, 'target': target_text}})}\n\n"
            # Pass the final video path to the translation result for visual evaluation
            translation_result["final_video_path"] = final_video_to_serve_path
            logger.info(f"{phase_logger_str} Video processing COMPLETED successfully.")

        except Exception as e:
            phase_at_error = locals().get('current_phase_for_error', "Unknown Phase")
            logger.error(f"{phase_logger_str} FAILED during '{phase_at_error}': {e}", exc_info=True)
            yield f"data: {json.dumps({'error': str(e), 'phase': f'Error: {phase_at_error}'})}\n\n"
        finally:
            self._cleanup_request_files(request_temp_dir)

# MODIFIED: Added apply_lip_sync to the function signature
def handle_video_processing(request_files: Dict[str, Any], target_language: str, backend_instance: TranslationBackend, apply_lip_sync: bool, original_text: Optional[str] = None, source_language: str = 'eng'):
    logger.info(f"handle_video_processing for lang: {target_language}, using backend: {type(backend_instance).__name__}, LipSync: {apply_lip_sync}")
    
    if 'video' not in request_files:
        logger.error("No 'video' in request_files."); 
        def error_stream_no_file(): yield f"data: {json.dumps({'error': 'No video file provided.', 'phase': 'File Upload Error'})}\n\n"
        return Response(stream_with_context(error_stream_no_file()),mimetype='text/event-stream', status=400)
    
    video_file_storage = request_files['video'] 
    if not video_file_storage.filename:
        logger.error("Empty video filename."); 
        def error_stream_no_filename(): yield f"data: {json.dumps({'error': 'No file selected (empty filename).', 'phase': 'File Upload Error'})}\n\n"
        return Response(stream_with_context(error_stream_no_filename()),mimetype='text/event-stream', status=400)
    
    processor_instance = VideoProcessor() 
    # MODIFIED: Pass apply_lip_sync to the processor's method
    return Response(
        stream_with_context(processor_instance.process_video(video_file_storage, target_language, backend_instance, apply_lip_sync, original_text, source_language)), 
        mimetype='text/event-stream'
    )