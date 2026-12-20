# Architecture

How the system is put together, from the spoken command to the motors. Topics, services and message formats are
listed per node in [NODE_MAP.md](../NODE_MAP.md); deviations from the stock robot are in
[VENDOR_CHANGES.md](../VENDOR_CHANGES.md).

## System overview

```mermaid
flowchart LR
  subgraph Laptop["Operator laptop (no ROS)"]
    MIC[Microphone]
    SPK[Speaker]
    PANEL[Control panel<br/>aiohttp server + web UI]
  end
  subgraph Robot["Robot: Jetson Orin Nano 8 GB, ROS 2 Humble"]
    ASR[asr_node<br/>whisper.cpp]
    TTS[tts_node<br/>piper]
    MM[mission_manager<br/>state machine]
    PL[llm_planner<br/>rules → Qwen3-4B → validator]
    WM[world_model_node]
    SS[skill_server<br/>goto · scan_zone · pick · place_on · press_button]
    YOLO[yolo_pose_node<br/>YOLOv8-pose + colour vote]
    VLM[vlm_detector<br/>Gemini Flash]
    DO[depth_obstacles<br/>rear depth cloud]
    NAV[Nav2<br/>AMCL · MPPI + AxisAlignCritic · costmaps]
    WL[wheel_limiter]
    ARM[arm IK + calibration map]
    BR[panel_bridge<br/>HTTP :8770, 64 MB]
  end
  MIC -->|WAV over HTTP :8765| ASR
  TTS -->|WAV over HTTP :8766| SPK
  ASR -->|command| MM
  MM -->|say| TTS
  MM -->|plan request| PL
  WM --> PL
  MM -->|skill calls| SS
  SS -->|Nav2 goals| NAV
  SS --> ARM
  YOLO --> SS
  VLM --> WM
  SS --> WM
  DO --> NAV
  NAV --> WL --> BASE[Mecanum base]
  ARM --> SERVO[Arm servos]
  PANEL <-->|HTTP| BR
  BR --- MM
```

## Mission state machine

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> LISTENING: push-to-talk or typed command
  LISTENING --> EXPLORING
  EXPLORING --> EXPLORING: zone unreachable → second try
  EXPLORING --> PLANNING
  PLANNING --> EXECUTING: plan valid
  PLANNING --> FAILED: infeasible (reason spoken)
  EXECUTING --> EXECUTING: missed grasp → new close-up, re-grasp
  EXECUTING --> RECOVER: step failed
  RECOVER --> PLANNING: set down, rescan, re-plan (≤ 2)
  RECOVER --> FAILED: still failing
  EXECUTING --> DONE
  DONE --> IDLE: return home
  FAILED --> IDLE: return home and report
  IDLE --> CANCELLED: STOP from any state
```

## Planning pipeline

The language model only proposes plans. Code checks each plan before the robot moves.

```mermaid
flowchart TD
  C[Command + world model] --> R{Rules: does everything named exist?}
  R -- no --> SAY[Explain why; no model called]
  R -- yes --> L[Fine-tuned Qwen3-4B writes a JSON plan]
  L --> V[Validator simulates the plan:<br/>position, gripper, stacks, targets,<br/>result matches the command?]
  V -- ok --> REP[Auto-repair: missing goto / unstack] --> EXEC[Execute]
  V -- rejected --> L2[Retry once with the reason]
  L2 --> V2{valid?}
  V2 -- yes --> REP
  V2 -- no --> G[Gemini Flash] --> V3{valid?}
  V3 -- yes --> REP
  V3 -- no --> RULES[Command parser writes the plan] --> REP
```

## Zone docking

```mermaid
flowchart LR
  A[Nav2 to a staging pose<br/>≥ 10 cm clear] --> B[Straight creep on AMCL<br/>stop 4 cm short]
  B --> C{Back wall visible<br/>to the lidar?}
  C -- yes --> D[ICP: live scan vs the zone's reference scan<br/>move, stop, measure until < 5 mm and < 0.6°]
  C -- no --> E[Keep the AMCL pose<br/>or use the recorded wall reading]
  D --> F[Re-anchor AMCL to the zone pose]
  E --> F
```

## Control panel

```mermaid
flowchart LR
  subgraph Laptop
    UI[Browser UI<br/>Mission · Drive · Calibrate · Record · Stats · Console · Arena]
    SRV[server.py<br/>proxy · WebSocket hub · recorder · SSH · speech · export]
    UI <-->|WebSocket| SRV
  end
  subgraph Robot
    BR[panel_bridge.py<br/>status · logs · camera · map · bring-up/down · stop · teleop · rosbag · stats]
    ROS[ROS 2 stack]
    BR <--> ROS
  end
  SRV <-->|HTTP :8770, token| BR
  SRV <-->|SSH| SH[robot shell:<br/>terminals, bridge start, bag copy]
```

The robot runs headless. Desktop tools measured on the robot (VS Code server, NoMachine, GNOME) use about 1.6 GB,
while only about 260 MB stays free with the planner loaded, so everything with a user interface runs on the laptop.

## Diagnosing the 3 cm grasp offset

An example of the measurement-first approach used throughout the project.

```mermaid
flowchart TD
  S[Grasp lands 3 cm behind the cube on the box] --> H1[Box height wrong?<br/>corrected to 63.5 mm: worse]
  H1 --> H2[Battery at 9.3 V?<br/>recharged to 11.8 V: unchanged]
  H2 --> M[New measurement: 30 mm cube top and 38 mm opening<br/>as rulers in every look pose]
  M --> H3[Focal length? rms 11 mm ✗]
  M --> H4[Camera shifted 6 cm? contradicts desk calibration ✗]
  M --> H5[Camera pitched 11.5°? fits all data,<br/>but the mount is rigid]
  H5 --> U[Joint 3 moves by hand: ~10° of backlash]
  U --> F[Tighten, measure the residual offset,<br/>compensate in every command, recalibrate: 2.4 mm]
```

## Insertion into the box opening

```mermaid
sequenceDiagram
  participant Cam as Wrist camera
  participant Arm
  Cam->>Cam: find the dark 36 × 38 mm opening
  Arm->>Arm: place the cube beside the opening
  Cam->>Cam: measure the cube-to-opening offset in one image
  Arm->>Arm: line up the forward axis in measured steps
  Arm->>Arm: choose one tool lean that reaches every pose of the move
  Arm->>Arm: grip near the top, move over the opening
  Arm->>Arm: lower 10–18 mm into the opening, release
  Cam->>Cam: verify, and if wedged push the raised edge down, grip, lift and retry
```
