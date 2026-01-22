import os
import torch
import shutil

try:
    from TTS.api import TTS
except ImportError:
    TTS = None

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None

class VoiceCloner:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = None
        self.model_name = "tts_models/multilingual/multi-dataset/your_tts"
        
        if TTS is not None:
            print(f"VoiceCloner: TTS available. Device: {self.device}")
        else:
            print("VoiceCloner: TTS library NOT installed.")

    def load_model(self):
        if self.tts is None and TTS is not None:
            print(f"VoiceCloner: Initializing {self.model_name}...")
            try:
                self.tts = TTS(model_name=self.model_name, progress_bar=True, gpu=(self.device == "cuda"))
                print("VoiceCloner: Model Loaded.")
            except Exception as e:
                print(f"VoiceCloner: Initial model load failed ({e}). Attempting manual download...")
                # Force re-download if possible or handle error
                raise e

    def preprocess_audio(self, input_wav):
        """Standardizes reference audio to 16kHz Mono WAV as required by many neural engines."""
        if AudioSegment is None:
            print("pydub not found. Skipping audio normalization.")
            return input_wav
        
        try:
            print(f"Pre-processing reference audio: {input_wav}")
            audio = AudioSegment.from_file(input_wav)
            # Standardize for Neural Engine: 16000Hz, Mono, 16-bit
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            
            # Save to a temporary clean file
            temp_clean = os.path.join("output", "temp_normal_voice.wav")
            audio.export(temp_clean, format="wav")
            return os.path.abspath(temp_clean)
        except Exception as e:
            print(f"Audio pre-processing failed: {e}. Using original file.")
            return input_wav

    def clone_voice(self, text, speaker_wav, output_path, language="en"):
        if TTS is None:
            return False, "TTS Library missing. Please install 'TTS'."
        
        try:
            self.load_model()
            
            # 1. Standardize the speaker sample
            clean_speaker_wav = self.preprocess_audio(speaker_wav)
            
            # 2. Ensure paths are absolute (some engines fail with relative paths)
            abs_speaker = os.path.abspath(clean_speaker_wav)
            abs_output = os.path.abspath(output_path)
            
            print(f"Executing Synthesis: [Text: {text[:30]}...] [Reference: {abs_speaker}]")
            
            # 3. Perform Synthesis
            # For your_tts, we must specify the language and speaker_wav.
            # We also set the speaker name to something that exists in the model or use speaker_wav directly.
            # In your_tts, if we want zero-shot, we omit the 'speaker' name or use the reference wav.
            
            print(f"Executing Synthesis: [Language: {language}] [Ref: {abs_speaker}]")
            
            self.tts.tts_to_file(
                text=text,
                speaker_wav=abs_speaker,
                language=language,
                split_sentences=False,
                file_path=abs_output
            )
            
            if os.path.exists(abs_output) and os.path.getsize(abs_output) > 1000:
                return True, f"Voice successfully cloned to {os.path.basename(output_path)}"
            else:
                return False, "Output file was not created or is empty."
                
        except Exception as e:
            error_msg = f"Cloning Engine Error: {str(e)}"
            print(f"ERROR: {error_msg}")
            return False, error_msg
