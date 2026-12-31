# string-music-player
**Pluck** turns your webcam into a musical instrument. Pinch with both hands and pull them apart to draw a string. Release, then swipe a fingertip across the string to play a note. Move an endpoint to change its pitch.

- [Browser version](WEB.txt) — run `python -m http.server 3000 --bind 127.0.0.1` from the repository root and open [localhost:3000](http://localhost:3000). You can also play with a mouse or touchscreen.
- [Python desktop version](README.txt) — see the setup instructions and keyboard controls. On Windows with Python 3.12, run `Start-Pluck.bat`.

Hand tracking runs locally using [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker). Pluck does not upload camera frames or request microphone access.
