PLUCK  /  Two-hand air strings

Start the Python desktop app

Windows
Extract the entire ZIP to a writable folder. Install 64-bit Python 3.12 from
python.org if needed. Double-click Start-Pluck.bat in the extracted folder.
It creates a local .venv folder and installs the packages in requirements.txt
on the first run. Allow camera access for desktop apps in Windows Settings.

macOS or Linux
Use a desktop with Python 3.10, 3.11 or 3.12 and a webcam. Open a terminal
in the extracted folder and run these commands in order.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python pluck.py

On macOS, allow your terminal to use the camera. If your first camera is
unavailable, close other camera apps or add --camera 1 to the last command.
For Windows command-line use, substitute .venv\Scripts\python.exe for
.venv/bin/python and use py -3.12 -m venv .venv to create the environment.

Play

1. Step back until both palms fit in the camera view. Use even front lighting.
   Green dots and red lines follow your hands. The view is mirrored.
2. Touch thumb to index finger on each hand. Hold both pinches and pull apart.
   Open your fingers to leave your string in place. Repeat to add strings.
3. Sweep your fingertips across a string. A fast swipe can play several.
4. Pinch near one endpoint and drag it to retune the string. You can keep
   playing with your other hand. A shorter string gives a higher note.
5. Hold an upright open palm at the far left for 1.5 seconds to clear.
   Move it away to cancel. Use Undo to restore the cleared strings.

Desktop shortcuts

U  Undo last string or recover a cleared set
C  Clear strings
H  Show or hide hand outlines
+ and -  Adjust volume
Q or Escape  Quit and release the camera

All tracking runs locally. Pluck requests video only. It does not record or
upload frames. The package includes Google's MediaPipe Hand Landmarker
float16 model v1. Running pluck.py alone downloads the missing model from
Google on first use. Pluck synthesizes its notes locally.

The Python tests run with python -m unittest -v in the environment above.
