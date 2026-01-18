import numpy as np
import sounddevice as sd

def interpolate_path(path_points, target_length):
    """
    Interpolates a complex path (N,) to a target length (M, 2) [real, imag].
    """
    if target_length <= 0:
        return np.empty((0, 2), dtype=np.float32)
    
    current_length = len(path_points)
    if current_length == 0:
        return np.zeros((target_length, 2), dtype=np.float32)
    if current_length == 1:
        pt = path_points[0]
        return np.tile([pt.real, pt.imag], (target_length, 1)).astype(np.float32)
        
    # Input indices (0 to 1)
    input_indices = np.linspace(0, 1, current_length)
    # Target indices
    target_indices = np.linspace(0, 1, target_length)
    
    # Interpolate
    x = np.interp(target_indices, input_indices, path_points.real)
    y = np.interp(target_indices, input_indices, path_points.imag)
    
    return np.stack((x, y), axis=1).astype(np.float32)

def generate_frame_audio(paths, n_samples, transit_speed=20.0):
    """
    Generates audio samples for a single video frame, fitting exactly into n_samples.
    """
    if n_samples <= 0:
        return np.empty((0, 2), dtype=np.float32)
    
    if not paths:
        return np.zeros((n_samples, 2), dtype=np.float32)
        
    # Calculate lengths
    path_lengths = []
    for p in paths:
        # Sum of distances between points
        if len(p) < 2:
            path_lengths.append(0)
            continue
        dist = np.sum(np.abs(np.diff(p)))
        path_lengths.append(dist)
        
    # Calculate transit lengths
    transit_lengths = []
    num_paths = len(paths)
    for i in range(num_paths):
        end_pt = paths[i][-1]
        start_next = paths[(i+1)%num_paths][0]
        dist = np.abs(start_next - end_pt)
        transit_lengths.append(dist)
        
    total_path_len = sum(path_lengths)
    total_transit_len = sum(transit_lengths)
    
    # Effective length with transit speedup
    # speed_factor = transit_speed. higher = faster transit = less samples.
    # We want to divide N_samples proportional to (len / speed).
    # path speed = 1.
    
    speed_factor = max(1.0, transit_speed)
    effective_len = total_path_len + (total_transit_len / speed_factor)
    
    if effective_len == 0:
        # Just points?
        return np.zeros((n_samples, 2), dtype=np.float32)

    signal_parts = []
    samples_generated = 0
    
    for i in range(num_paths):
        # 1. Path
        if path_lengths[i] > 0:
            count = int((path_lengths[i] / effective_len) * n_samples)
            if count < 2: count = 2 # Minimum to prevent loss
            
            # Interpolate
            sig = interpolate_path(paths[i], count)
            signal_parts.append(sig)
            samples_generated += count
            
        elif len(paths[i]) == 1:
             # Single point logic if needed, usually filtered out
             pass

        # 2. Transit (to next)
        t_len = transit_lengths[i]
        if t_len > 0:
            count = int(((t_len / speed_factor) / effective_len) * n_samples)
            if count < 4: count = 4 # Minimum transit
            
            start_pt = paths[i][-1]
            end_pt = paths[(i+1)%num_paths][0]
            transit = np.array([start_pt, end_pt]) # 2 points
            
            sig = interpolate_path(transit, count)
            signal_parts.append(sig)
            samples_generated += count
            
    if not signal_parts:
        return np.zeros((n_samples, 2), dtype=np.float32)
        
    full_signal = np.concatenate(signal_parts)
    
    # Resize to exact n_samples
    # If we generated too few or too many due to rounding/min-clamping
    if len(full_signal) != n_samples:
        # Re-interpolate the whole thing
        # Reuse interpolate_path but it accepts complex, ours is float (N,2).
        # Split complex
        c_sig = full_signal[:, 0] + 1j * full_signal[:, 1]
        full_signal = interpolate_path(c_sig, n_samples)
        
    return full_signal

def stream_audio_generator(audio_gen_func, sample_rate=48000, block_size=1600):
    """
    Streams audio from a generator.
    audio_gen_func: A generator that yields (N, 2) chunks.
    """
    
    # We use a Queue or just act as a consumer in the callback?
    # Callback is pulled by sounddevice. We generally want to push data.
    # Or we can use a blocking stream.write().
    
    print(f"Starting Audio Stream @ {sample_rate}Hz... Ctrl+C to stop.")
    stream = sd.OutputStream(samplerate=sample_rate, channels=2, blocksize=block_size)
    stream.start()
    
    try:
        for chunk in audio_gen_func():
            # If chunk is too small? write() handles it.
            # If chunk is None? stop.
            if chunk is None:
                break
                
            stream.write(chunk)
            
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        stream.close()

def save_audio(signal, filename, sample_rate=48000):
    """
    Saves the signal to a file (WAV or MP3).
    """
    from scipy.io.wavfile import write
    import os
    
    # Normalize to 16-bit PCM for compatibility
    # Signal is float32 [-1, 1].
    # Clip to avoid wrapping
    signal = np.clip(signal, -1.0, 1.0)
    
    # Check extension
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".wav":
        write(filename, sample_rate, signal)
        print(f"Saved to {filename}")
    elif ext == ".mp3":
        # Save temp wav then convert
        temp_wav = filename + ".tmp.wav"
        write(temp_wav, sample_rate, signal)
        
        try:
            # Try pydub first
            from pydub import AudioSegment
            print("Converting to MP3 with pydub...")
            audio = AudioSegment.from_wav(temp_wav)
            audio.export(filename, format="mp3", bitrate="320k")
            print(f"Saved to {filename}")
            
        except ImportError:
            # Fallback to direct ffmpeg call
            print("pydub/audioop error. Trying ffmpeg directly...")
            import subprocess
            try:
                 cmd = ["ffmpeg", "-y", "-i", temp_wav, "-b:a", "320k", filename]
                 subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 print(f"Saved to {filename} (via ffmpeg)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                 print("Error: Could not convert to MP3. Ensure 'ffmpeg' is installed or pydub is working.")
                 
        except Exception as e:
            # Catch pydub specific runtime errors
            print(f"pydub failed: {e}. Trying ffmpeg directly...")
            import subprocess
            try:
                 cmd = ["ffmpeg", "-y", "-i", temp_wav, "-b:a", "320k", filename]
                 subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 print(f"Saved to {filename} (via ffmpeg)")
            except Exception as e2:
                 print(f"ffmpeg also failed: {e2}")

        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
    else:
        print(f"Unsupported format: {ext}. Saving as WAV.")
        write(filename + ".wav", sample_rate, signal)
