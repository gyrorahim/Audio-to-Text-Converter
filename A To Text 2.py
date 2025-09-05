import whisper
import warnings
import sys
import os

# Setup
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore", category=UserWarning)

def transcribe_full_message(audio_file, output_file="transcribed_text.txt"):
    if not os.path.exists(audio_file):
        print(f" File not found: {audio_file}")
        return

    print(" Loading Whisper 'small' model (fast & lightweight)...")
    model = whisper.load_model("small")
    print(" Model loaded.")

    try:
        print(" Transcribing audio...")
        result = model.transcribe(audio_file, task="transcribe")  # Keeps original language

        detected_language = result.get("language", "unknown")
        full_message = result["text"]

        print(f"\n Detected Language: {detected_language}")
        print("\n Transcribed Message:\n")
        print(full_message)

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(full_message)

        print(f"\n Transcription saved to: {output_file}")
    except Exception as e:
        print(f" Error during transcription: {e}")

if __name__ == "__main__":
    transcribe_full_message("5.wav")
