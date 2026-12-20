@echo off
rem Serves the repository root so the viewer can load the robot URDF from manipulation_experiment/.
cd /d "%~dp0\..\.."
echo Open http://localhost:8899/docs/urdf_viewer/index.html
python -m http.server 8899
