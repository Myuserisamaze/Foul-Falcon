# Foul Falcon

### Computer-Vision Referee Assistance for FIRST Robotics Competition matches

Foul Falcon is a computer-vision system I developed to help human referees with rule violations during FRC matches.

During a match, six robots are moving quickly simultaneously, making it difficult for human referees to see every split-second violation. Foul Falcon takes a look at match footage to track robots, evaluate their interactions and positions, and flag violations.

## How It Works

The system uses a custom-trained YOLOv8 object-detection model, robot tracking, camera-perspective calibration, and rule-based foul detection.

## Development

I created 65,065 training annotations and trained, created, and analyzed seven detection models of...varying performance. I also developed the tracking, geometric contact-detection, auto field calibration, and game-rule logic.

## Technologies used

I used Python, Ultralytics YOLOv8, OpenCV, and Roboflow

## Project Background

I am the president and electrical lead of Vikings Robotics, FRC Team 2984. My experiences as both an FRC driver and volunteer referee motivated me to develop this project.

## Timeline

This project, from start to where I am now, was around 4 months of work. Looking to improve occlusion handling, set up 3D detection, and integrate with the Field Management System for an easier experience on referees.

## Running and reviewing matches

Run `python yolo_live.py` with the existing weights in the project root or in
`models/`. The latter takes precedence. PyTorch uses CUDA when available and
falls back to CPU. Enter `camera`, a local video filename, or a supported URL.
Only URL input requires yt-dlp.

- Set up the field and start the match with P, or use E for an endgame test.
  Space pauses playback. Z resets the match while keeping the field setup.
- Camera inference runs asynchronously. Recorded playback waits for inference
  on the first frame and every second frame. Slow computers may play below
  real time. Match and pin timers follow video time, with a frame/FPS fallback
  when the decoder reports no timestamp.
- AUTO and tower alerts require three consecutive qualifying contact samples.
  A gap over 0.35 seconds breaks a partial streak. Once reported, the same
  offender and pair need three consecutive visible samples without qualifying
  contact to rearm. A missing track alone cannot prove separation. A track ID
  switch can still split a single incident.
- The final report lists source time, seconds into the phase, and offender
  and affected track IDs. For a camera, source time starts at capture and
  excludes pauses. Track IDs are local to the tracker and can change.

## Regression tests

Run `python -m unittest -v test_contact_events` with Python alone. For the full
suite, run `python -m unittest -v test_contact_events test_playback` with
NumPy and OpenCV installed. The playback tests generate a short MJPEG video
and supply scripted boxes to the real tracker, geometry and rule loop.
They require no model, network access, display or GPU. They test rule behavior
and cannot measure real detector precision or recall.

## Development plan using the existing weights

1. **Establish a baseline.** Replay the same matches from multiple venues and
   compare alerts with referee-reviewed timestamps. Track false alerts per
   match, missed incidents, duplicate alerts, timing error and ID switches
   separately for each rule. Keep a set of unseen matches for comparisons.
2. **Improve contact and pin evidence.** Use existing field projections and
   motion history to compare bumper gaps, movement before contact and escape
   routes near obstacles. Review near misses and occlusions before changing
   thresholds. Preserve uncertainty when tracks disappear.
3. **Expand review coverage.** Flag possible multi-robot blockades using
   available routes through the calibrated field. Show trajectories and
   short replay clips for referee review. Keep these candidates out of
   penalty totals until their reliability and rule exceptions are evaluated.
4. **Evaluate a second camera** if occlusions still account for many misses.
   Synchronize timestamps and compare field positions across views before
   combining observations. No additional model training is planned.
