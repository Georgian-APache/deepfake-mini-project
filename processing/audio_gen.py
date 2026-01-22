from gtts import gTTS
from moviepy import VideoFileClip, AudioFileClip
import os

from processing.voice_cloning import VoiceCloner

class AudioGenerator:
    def __init__(self):
        self.cloner = VoiceCloner()

    def text_to_speech(self, text, output_path, lang='en', slow=False, speaker_wav=None):
        """
        Generates audio from text using Google TTS (Online) or Coqui TTS (Cloning).
        """
        if speaker_wav:
             print(f"Attempting Voice Cloning with: {speaker_wav}")
             success, msg = self.cloner.clone_voice(text, speaker_wav, output_path, lang)
             if success:
                 return True, msg
             else:
                 return False, msg
        
        try:
            tts = gTTS(text=text, lang=lang, slow=slow)
            tts.save(output_path)
            return True, "Audio Generated Successfully (Standard)"
        except Exception as e:
            return False, f"Error: {str(e)}"

    def replace_video_audio(self, video_path, audio_path, output_path):
        """
        Replaces the audio track of a video with a new audio file.
        """
        try:
            # MoviePy v2 compatible
            video = VideoFileClip(video_path)
            audio = AudioFileClip(audio_path)
            
            # v2 uses with_audio and with_duration usually, but let's be robust
            if hasattr(video, 'with_audio'):
                new_video = video.with_audio(audio)
            else:
                new_video = video.set_audio(audio)

            if hasattr(new_video, 'with_duration'):
                final_video = new_video.with_duration(audio.duration)
            else:
                final_video = new_video.set_duration(audio.duration)
            
            final_video.write_videofile(output_path, codec='libx264', audio_codec='aac')
            return True, "Video Audio Replaced"
        except Exception as e:
            return False, f"Error: {str(e)}"
