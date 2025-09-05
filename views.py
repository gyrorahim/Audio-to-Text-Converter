import os
import sys
import whisper
import warnings
import tempfile

from pydub import AudioSegment
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=UserWarning)

ALLOWED_EXTENSIONS = [
    '.wav', '.aiff', '.aif', '.bwf', '.pcm', '.flac', '.m4a', '.ape', '.wv',
    '.mp3', '.aac', '.ogg', '.wma', '.opus', '.ra', '.rm', '.midi', '.mid',
    '.mod', '.xm', '.s3m', '.dsf', '.bff', '.cdda', '.voc', '.aud', '.amr',
    '.vox', '.au'
]

WHISPER_MODEL = whisper.load_model("small")


class TempAudioFile:
    """Context manager to save an uploaded Django file to a temp location."""

    def __init__(self, uploaded_file):
        self.uploaded_file = uploaded_file
        self.temp_path = None

    def __enter__(self):
        suffix = os.path.splitext(self.uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            for chunk in self.uploaded_file.chunks():
                temp_file.write(chunk)
            self.temp_path = temp_file.name
        return self.temp_path

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.temp_path and os.path.exists(self.temp_path):
            os.remove(self.temp_path)


class WavConverter:
    """Context manager to convert any audio file to WAV and remove it afterwards."""

    def __init__(self, input_path):
        self.input_path = input_path
        self.wav_path = None

    def __enter__(self):
        self.wav_path = self.input_path.rsplit('.', 1)[0] + "_converted.wav"
        audio = AudioSegment.from_file(self.input_path)
        audio.export(self.wav_path, format="wav")
        return self.wav_path

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.wav_path and os.path.exists(self.wav_path):
            os.remove(self.wav_path)


def validate_audio_file(file_obj):
    """Validate file extension (no size or duration limit)."""
    if not file_obj:
        return False, "No file uploaded."
    _, ext = os.path.splitext(file_obj.name)
    if ext.lower() not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file extension: {ext} for {file_obj.name}"
    return True, "Valid"


@csrf_exempt
def transcribe_audio(request):
    """Handle multiple audio file uploads and transcribe using Whisper."""
    if request.method != "POST":
        return JsonResponse(
            {"status": False, "error": "Only POST requests allowed."}, status=405
        )

    if not request.FILES:
        return JsonResponse({"status": False, "error": "No files uploaded."}, status=400)

    field_name = list(request.FILES.keys())[0]
    files = request.FILES.getlist(field_name)
    lang_code = request.POST.get("lang", "").strip()

    results = []
    errors = []

    try:
        for audio_file in files:
            is_valid, message = validate_audio_file(audio_file)
            if not is_valid:
                errors.append({"file": audio_file.name, "error": message})
                continue

            try:
                with TempAudioFile(audio_file) as temp_path:
                    with WavConverter(temp_path) as wav_path:
                        if lang_code:
                            result = WHISPER_MODEL.transcribe(
                                wav_path, language=lang_code, task="transcribe"
                            )
                        else:
                            result = WHISPER_MODEL.transcribe(
                                wav_path, task="transcribe"
                            )

                        results.append({
                            "file": audio_file.name,
                            "language_used": lang_code if lang_code else result.get("language", "unknown"),
                            "transcribed_text": result.get("text", "")
                        })

            except Exception as e:
                errors.append({"file": audio_file.name, "error": str(e)})

        return JsonResponse({"status": True, "results": results, "errors": errors})

    except Exception as e:
        return JsonResponse(
            {"status": False, "error": f"Unexpected error: {str(e)}"}, status=500
        )
