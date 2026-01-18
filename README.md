# OsCine - Oscilloscope Cinema

**OsCine** is a tool to convert MP4 videos into XY oscilloscope audio signals.

## Features
- **Video to XY Audio**: Convert video frames to vector paths in real-time.
- **Edge Detection**: Extracts contours using Canny edge detection.
- **Audio Synthesis**: Generates stereo audio signals synchronized to video framerate.
- **Export Support**: Save output as WAV (recommended) or MP3.
- **Live Preview**: Play video and audio simultaneously.

## Installation

```bash
pip install -r requirements.txt
# For MP3 export, ensure ffmpeg is installed
```

## Usage

### Live Playback
Watch the video on your oscilloscope (via audio output):
```bash
python main.py input.mp4 --play
```

### Adjust Settings
Control the brightness/speed of transit lines (lines between shapes):
```bash
# Higher value = faster transits (dimmer lines)
python main.py input.mp4 --play --transit-speed 50
```

### Export to File
Save the generated audio for later playback:
```bash
# Save as WAV (Best quality for oscilloscope)
python main.py input.mp4 --output audio.wav

# Save as MP3
python main.py input.mp4 --output audio.mp3
```
