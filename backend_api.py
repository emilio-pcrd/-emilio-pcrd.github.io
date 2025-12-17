from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torchaudio
import numpy as np
import io
import base64
from pathlib import Path
import json
import tempfile
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for GitHub Pages

# Configure paths
MODEL_DIR = Path("./models")
EXAMPLES_DIR = Path("./examples")
CACHE_DIR = Path("./cache")

# Create directories if they don't exist
for dir_path in [MODEL_DIR, EXAMPLES_DIR, CACHE_DIR]:
    dir_path.mkdir(exist_ok=True)

# Global model variables (load once at startup)
vae_decoder = None
diffusion_model = None
conditioner = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_models():
    """Load all models at startup"""
    global vae_decoder, diffusion_model, conditioner
    
    print("Loading models...")
    # TODO: Load your actual models here
    # vae_decoder = torch.load(MODEL_DIR / "vae_decoder.pt", map_location=device)
    # diffusion_model = torch.load(MODEL_DIR / "diffusion_model.pt", map_location=device)
    # conditioner = torch.load(MODEL_DIR / "mert_conditioner.pt", map_location=device)
    
    # For now, mock loading
    print(f"Models loaded on device: {device}")

def slice_audio(audio, sr, chunk_duration=10.24, overlap=0.5):
    """
    Slice audio into overlapping chunks
    
    Args:
        audio: torch tensor of shape (channels, samples)
        sr: sample rate
        chunk_duration: duration of each chunk in seconds
        overlap: overlap ratio (0.5 means 50% overlap)
    
    Returns:
        list of audio chunks
    """
    chunk_samples = int(chunk_duration * sr)
    hop_samples = int(chunk_samples * (1 - overlap))
    
    chunks = []
    start = 0
    
    while start < audio.shape[1]:
        end = min(start + chunk_samples, audio.shape[1])
        chunk = audio[:, start:end]
        
        # Pad if necessary
        if chunk.shape[1] < chunk_samples:
            padding = chunk_samples - chunk.shape[1]
            chunk = torch.nn.functional.pad(chunk, (0, padding))
        
        chunks.append(chunk)
        start += hop_samples
        
        # Stop if we've covered the whole audio
        if end >= audio.shape[1]:
            break
    
    return chunks

def process_chunk(audio_chunk, difficulty_level=2):
    """
    Process a single audio chunk through the model
    
    Args:
        audio_chunk: torch tensor (1, samples)
        difficulty_level: int from 1-5
    
    Returns:
        piano_roll: torch tensor (1, 96, 1024)
    """
    # TODO: Implement actual model inference
    # 1. Pass through MERT conditioner
    # condition = conditioner(audio_chunk)
    
    # 2. Generate latent code with diffusion
    # latent = diffusion_model.sample(condition, difficulty=difficulty_level)
    
    # 3. Decode latent to piano roll
    # piano_roll = vae_decoder(latent)
    
    # Mock output for now
    piano_roll = torch.randn(1, 96, 1024)
    return piano_roll

def crossfade_piano_rolls(piano_rolls, overlap_frames=512):
    """
    Crossfade overlapping piano rolls
    
    Args:
        piano_rolls: list of tensors (1, 96, 1024)
        overlap_frames: number of frames to crossfade
    
    Returns:
        concatenated piano roll
    """
    if len(piano_rolls) == 1:
        return piano_rolls[0]
    
    result = piano_rolls[0]
    
    for i in range(1, len(piano_rolls)):
        # Create crossfade weights
        fade_out = torch.linspace(1, 0, overlap_frames).view(1, 1, -1)
        fade_in = torch.linspace(0, 1, overlap_frames).view(1, 1, -1)
        
        # Get overlapping regions
        overlap_prev = result[:, :, -overlap_frames:] * fade_out
        overlap_next = piano_rolls[i][:, :, :overlap_frames] * fade_in
        
        # Combine
        blended = overlap_prev + overlap_next
        result = torch.cat([
            result[:, :, :-overlap_frames],
            blended,
            piano_rolls[i][:, :, overlap_frames:]
        ], dim=2)
    
    return result

def piano_roll_to_midi_data(piano_roll, threshold=0.5):
    """
    Convert piano roll to MIDI-like data structure
    
    Args:
        piano_roll: numpy array (96, time_steps)
        threshold: activation threshold
    
    Returns:
        list of note events {pitch, start, duration, velocity}
    """
    notes = []
    
    for pitch in range(piano_roll.shape[0]):
        active = False
        start_time = 0
        
        for t in range(piano_roll.shape[1]):
            value = piano_roll[pitch, t]
            
            if value > threshold and not active:
                # Note onset
                active = True
                start_time = t
                velocity = min(value, 1.0)
            elif (value <= threshold or t == piano_roll.shape[1] - 1) and active:
                # Note offset
                active = False
                duration = t - start_time
                notes.append({
                    'pitch': pitch + 21,  # MIDI pitch offset (A0 = 21)
                    'start': start_time / 100.0,  # Convert to seconds
                    'duration': duration / 100.0,
                    'velocity': velocity
                })
    
    return notes

def synthesize_piano_audio(piano_roll, sr=22050):
    """
    Simple piano synthesis from piano roll
    This is a placeholder - you might want to use a better synthesizer
    
    Args:
        piano_roll: tensor (1, 96, time_steps)
        sr: sample rate
    
    Returns:
        audio: tensor (1, samples)
    """
    # TODO: Implement actual piano synthesis
    # Could use: FluidSynth, pretty_midi, or your own synthesizer
    
    # Mock: generate sine waves for active notes
    duration = piano_roll.shape[2] / 100.0  # Assuming 100 fps
    samples = int(duration * sr)
    audio = torch.zeros(1, samples)
    
    # This is a very basic synthesis - replace with proper method
    piano_roll_np = piano_roll.squeeze().numpy()
    notes = piano_roll_to_midi_data(piano_roll_np)
    
    for note in notes:
        freq = 440 * (2 ** ((note['pitch'] - 69) / 12))  # A4 = 440Hz
        start_sample = int(note['start'] * sr)
        duration_samples = int(note['duration'] * sr)
        end_sample = min(start_sample + duration_samples, samples)
        
        t = torch.linspace(0, note['duration'], end_sample - start_sample)
        wave = note['velocity'] * torch.sin(2 * np.pi * freq * t)
        
        # Apply envelope
        envelope = torch.exp(-3 * t / note['duration'])
        wave *= envelope
        
        audio[0, start_sample:end_sample] += wave
    
    # Normalize
    audio = audio / (torch.max(torch.abs(audio)) + 1e-8)
    return audio

@app.route('/api/health', methods=['GET'])
def health_check():
    """Check if API is running"""
    return jsonify({
        'status': 'ok',
        'device': device,
        'models_loaded': vae_decoder is not None
    })

@app.route('/api/examples', methods=['GET'])
def get_examples():
    """List available example audio files"""
    examples = []
    
    for audio_file in EXAMPLES_DIR.glob("*.wav"):
        cache_file = CACHE_DIR / f"{audio_file.stem}_processed.json"
        
        examples.append({
            'id': audio_file.stem,
            'name': audio_file.stem.replace('_', ' ').title(),
            'cached': cache_file.exists()
        })
    
    return jsonify({'examples': examples})

@app.route('/api/process', methods=['POST'])
def process_audio():
    """
    Process uploaded audio file
    
    Expected JSON:
    {
        "audio": "base64_encoded_wav",
        "difficulty": 2,
        "max_duration": 30
    }
    
    Returns:
    {
        "piano_audio": "base64_encoded_wav",
        "original_audio": "base64_encoded_wav",
        "piano_roll": [[notes...]],
        "processing_time": 1.23
    }
    """
    import time
    start_time = time.time()
    
    try:
        data = request.json
        
        # Decode audio
        audio_b64 = data.get('audio', '')
        audio_bytes = base64.b64decode(audio_b64)
        
        # Load audio with torchaudio
        audio, sr = torchaudio.load(io.BytesIO(audio_bytes))
        
        # Convert to mono if stereo
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        # Resample if needed
        target_sr = 22050
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            audio = resampler(audio)
            sr = target_sr
        
        # Limit duration
        max_duration = data.get('max_duration', 30)
        max_samples = int(max_duration * sr)
        if audio.shape[1] > max_samples:
            audio = audio[:, :max_samples]
        
        difficulty = data.get('difficulty', 2)
        
        # Process audio
        print(f"Processing audio: {audio.shape}, sr={sr}, difficulty={difficulty}")
        
        # 1. Slice into chunks
        chunks = slice_audio(audio, sr, chunk_duration=10.24, overlap=0.5)
        print(f"Created {len(chunks)} chunks")
        
        # 2. Process each chunk
        piano_rolls = []
        for i, chunk in enumerate(chunks):
            print(f"Processing chunk {i+1}/{len(chunks)}")
            piano_roll = process_chunk(chunk, difficulty)
            piano_rolls.append(piano_roll)
        
        # 3. Crossfade and concatenate
        final_piano_roll = crossfade_piano_rolls(piano_rolls)
        print(f"Final piano roll shape: {final_piano_roll.shape}")
        
        # 4. Synthesize piano audio
        piano_audio = synthesize_piano_audio(final_piano_roll, sr)
        print(f"Piano audio shape: {piano_audio.shape}")
        
        # 5. Convert piano roll to note data for visualization
        piano_roll_np = final_piano_roll.squeeze().numpy()
        notes = piano_roll_to_midi_data(piano_roll_np, threshold=0.3)
        
        # 6. Encode audio as base64
        # Piano audio
        piano_buffer = io.BytesIO()
        torchaudio.save(piano_buffer, piano_audio, sr, format='wav')
        piano_b64 = base64.b64encode(piano_buffer.getvalue()).decode()
        
        # Original audio
        original_buffer = io.BytesIO()
        torchaudio.save(original_buffer, audio, sr, format='wav')
        original_b64 = base64.b64encode(original_buffer.getvalue()).decode()
        
        processing_time = time.time() - start_time
        print(f"Processing completed in {processing_time:.2f}s")
        
        return jsonify({
            'piano_audio': piano_b64,
            'original_audio': original_b64,
            'piano_roll': notes,
            'duration': audio.shape[1] / sr,
            'processing_time': processing_time,
            'num_notes': len(notes)
        })
        
    except Exception as e:
        print(f"Error processing audio: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/example/<example_id>', methods=['GET'])
def get_example(example_id):
    """
    Get a pre-processed example
    
    Returns cached result or processes on-the-fly
    """
    cache_file = CACHE_DIR / f"{example_id}_processed.json"
    
    # Check cache
    if cache_file.exists():
        with open(cache_file, 'r') as f:
            return jsonify(json.load(f))
    
    # Process example
    audio_file = EXAMPLES_DIR / f"{example_id}.wav"
    if not audio_file.exists():
        return jsonify({'error': 'Example not found'}), 404
    
    # Load and encode audio
    with open(audio_file, 'rb') as f:
        audio_bytes = f.read()
        audio_b64 = base64.b64encode(audio_bytes).decode()
    
    # Process through the pipeline
    result = process_audio_internal(audio_b64, difficulty=2, max_duration=30)
    
    # Cache result
    with open(cache_file, 'w') as f:
        json.dump(result, f)
    
    return jsonify(result)

def process_audio_internal(audio_b64, difficulty=2, max_duration=30):
    """Internal processing function for caching"""
    # Same as process_audio but without Flask request handling
    pass

@app.route('/api/stereo_mix', methods=['POST'])
def create_stereo_mix():
    """
    Create stereo audio with piano on left, original on right
    
    Expected JSON:
    {
        "piano_audio": "base64_wav",
        "original_audio": "base64_wav"
    }
    
    Returns:
        Stereo WAV file with piano left, original right
    """
    try:
        data = request.json
        
        # Decode both audio files
        piano_bytes = base64.b64decode(data['piano_audio'])
        original_bytes = base64.b64decode(data['original_audio'])
        
        piano, sr1 = torchaudio.load(io.BytesIO(piano_bytes))
        original, sr2 = torchaudio.load(io.BytesIO(original_bytes))
        
        # Ensure same sample rate
        if sr1 != sr2:
            resampler = torchaudio.transforms.Resample(sr2, sr1)
            original = resampler(original)
        
        # Ensure same length
        min_len = min(piano.shape[1], original.shape[1])
        piano = piano[:, :min_len]
        original = original[:, :min_len]
        
        # Create stereo (2, samples)
        stereo = torch.cat([piano, original], dim=0)
        
        # Encode as base64
        buffer = io.BytesIO()
        torchaudio.save(buffer, stereo, sr1, format='wav')
        stereo_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        return jsonify({'stereo_audio': stereo_b64})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load models at startup
    load_models()
    
    # Run server
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)