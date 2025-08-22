# services/visual_temporal_mapper.py (FINAL STRATEGY VERSION)
import numpy as np
import librosa
from typing import List, Dict, Any
from pathlib import Path
import logging

from .visual_speech_detector import VisualSpeechDetector

logger = logging.getLogger(__name__)

# This dictionary is based on the linguistic research you found.
# It contains conservative, academically defensible factors for subtle speed adjustments.
LANGUAGE_SPEED_FACTORS = {
    'eng': 1.0,     # English (baseline)
    'cmn': 1.05,    # Mandarin: Allow speech to be 5% longer to sound natural.
    'jpn': 1.1,     # Japanese: Allow speech to be 10% longer.
    'kor': 1.0,     # Korean: Similar to English.
    'fra': 0.95,    # French: Speech can be 5% shorter.
    'spa': 0.9,     # Spanish: Speech can be 10% shorter.
}

class VisualTemporalMapper:
    """
    Implements the "Subtle Nudge" strategy for temporal mapping.
    It preserves the original speaker's pause rhythm while applying gentle,
    research-informed speed adjustments to the speech segments to match
    the natural flow of the target language.
    """
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.visual_detector = VisualSpeechDetector()

    def initialize(self):
        """Initializes the visual speech detector component."""
        return self.visual_detector.initialize()

    def apply_visual_temporal_mapping(self, raw_translated_audio: np.ndarray, original_video_path: Path, source_lang: str, target_lang: str) -> np.ndarray:
        """
        The main public method to orchestrate the intelligent re-timing of audio.
        """
        logger.info("Applying 'Subtle Nudge' temporal mapping...")
        
        # Step 1: Create the "Performance Blueprint" from the original video.
        performance_map = self._create_performance_map(original_video_path)
        
        # Step 2: Intelligently re-time the audio using the blueprint.
        retimed_audio = self._retime_audio_from_map(
            raw_translated_audio,
            performance_map,
            source_lang,
            target_lang
        )
        
        return retimed_audio

    def _create_performance_map(self, video_path: Path) -> List[Dict[str, Any]]:
        """
        Analyzes the source video to create a blueprint of speech and pause segments.
        """
        logger.info(f"Creating performance map from video: {video_path.name}")
        visual_analysis = self.visual_detector.analyze_video_speech_activity(video_path)
        
        performance_map = []
        last_end_time = 0.0
        
        speech_segments = visual_analysis.get('speech_segments', [])
        if not speech_segments:
            performance_map.append({'type': 'pause', 'duration': visual_analysis['total_duration']})
        else:
            for segment in speech_segments:
                start, end = segment['start'], segment['end']
                if start > last_end_time:
                    performance_map.append({'type': 'pause', 'duration': start - last_end_time})
                performance_map.append({'type': 'speech', 'duration': end - start})
                last_end_time = end

            if last_end_time < visual_analysis['total_duration']:
                performance_map.append({'type': 'pause', 'duration': visual_analysis['total_duration'] - last_end_time})

        logger.info(f"Performance map created with {len(performance_map)} segments.")
        return performance_map

    def _retime_audio_from_map(self, raw_audio: np.ndarray, p_map: List[Dict], src_lang: str, tgt_lang: str) -> np.ndarray:
        """
        Re-assembles the audio track according to the performance map.
        """
        # First, split the raw audio into its own speech and silence parts.
        speech_parts = librosa.effects.split(raw_audio, top_db=40)
        
        # Concatenate all speech parts into one continuous block of speech.
        if len(speech_parts) > 0:
            pure_speech = np.concatenate([raw_audio[start:end] for start, end in speech_parts])
        else:
            pure_speech = np.array([], dtype=np.float32)

        total_speech_duration_in_map = sum(s['duration'] for s in p_map if s['type'] == 'speech')
        
        # Apply the subtle, research-informed speed adjustment.
        source_factor = LANGUAGE_SPEED_FACTORS.get(src_lang, 1.0)
        target_factor = LANGUAGE_SPEED_FACTORS.get(tgt_lang, 1.0)
        final_target_duration = total_speech_duration_in_map * (target_factor / source_factor)

        # Calculate the stretch rate needed to make the pure speech fit this new target duration.
        current_pure_speech_duration = librosa.get_duration(y=pure_speech, sr=self.sample_rate)
        if current_pure_speech_duration > 0.1:
            stretch_rate = current_pure_speech_duration / final_target_duration
            # Clamp the rate to prevent extreme, unnatural sounds.
            stretch_rate = np.clip(stretch_rate, 0.75, 1.35) 
            logger.info(f"Target speech duration: {final_target_duration:.2f}s. Audio speech content: {current_pure_speech_duration:.2f}s. Final stretch rate: {stretch_rate:.2f}")
            stretched_speech = librosa.effects.time_stretch(pure_speech, rate=stretch_rate)
        else:
            stretched_speech = pure_speech

        # Now, re-assemble the final audio track according to the blueprint.
        final_audio_segments = []
        
        for segment in p_map:
            if segment['type'] == 'speech':
                # Place the stretched speech into the speech slots.
                # If we run out of speech, the rest will be silent, which is a natural failure mode.
                segment_samples = int(segment['duration'] * self.sample_rate)
                if len(stretched_speech) > 0:
                    part_to_add = stretched_speech[:segment_samples]
                    stretched_speech = stretched_speech[segment_samples:]
                    final_audio_segments.append(part_to_add)
                
            elif segment['type'] == 'pause':
                # Re-insert the original pauses. This preserves the speaker's rhythm.
                pause_samples = int(segment['duration'] * self.sample_rate)
                final_audio_segments.append(np.zeros(pause_samples, dtype=np.float32))

        return np.concatenate(final_audio_segments)

    def cleanup(self):
        """Cleans up the visual speech detector."""
        self.visual_detector.cleanup()