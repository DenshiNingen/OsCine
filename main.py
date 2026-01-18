import argparse
import sys
import time
from oscine.video import VideoReader
from oscine.vision import process_frame
from oscine.audio import generate_frame_audio, stream_audio_generator, save_audio
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="OsCine: Video to Oscilloscope Audio")
    parser.add_argument("input_video", help="Path to MP4 video file")
    parser.add_argument("--play", action="store_true", help="Play the audio stream")
    parser.add_argument("--output", help="Output file path (e.g. out.wav, out.mp3)")
    parser.add_argument("--sample-rate", type=int, default=48000, help="Audio sample rate")
    parser.add_argument("--transit-speed", type=float, default=20.0, help="Transit line speed factor")
    
    args = parser.parse_args()
    
    if not args.play and not args.output:
        print("Use --play to hear/see the output, or --output to save to file.")
        return

    try:
        video = VideoReader(args.input_video)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
        
    # ... (rest of logic needs adjustment to collect samples if saving) ...
    
    samples_per_frame = int(args.sample_rate / video.fps)
    print(f"Video info: {video.width}x{video.height} @ {video.fps}fps")
    print(f"Sync: {samples_per_frame} samples/frame")
    
    # If playing, we stream.
    # If saving, we need to accumulate.
    # We can do both? Yes.
    
    accumulated_signal = []
    
    def audio_processor():
        frame_count = 0
        for frame in video.get_frames():
            paths = process_frame(frame)
            chunk = generate_frame_audio(paths, samples_per_frame, args.transit_speed)
            
            if args.output:
                accumulated_signal.append(chunk)
                
            yield chunk
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed frame {frame_count}...", end='\r')
                
        print("\nVideo finished.")
        
    # Execute
    if args.play:
        stream_audio_generator(audio_processor, sample_rate=args.sample_rate, block_size=samples_per_frame)
    else:
        # Just run the generator to completion
        for _ in audio_processor():
            pass
            
    if args.output:
        print(f"\nSaving to {args.output}...")
        if accumulated_signal:
            full_sig = np.concatenate(accumulated_signal)
            save_audio(full_sig, args.output, args.sample_rate)
        else:
            print("No audio generated.")
            
    video.close()

if __name__ == "__main__":
    main()
