"""Demo layer: world model, VLM, planner, TTS, (ASR), mission manager, skill server.

Does NOT start Nav2, the robot controller or the depth camera: those come from
  ros2 launch navigation navigation.launch.py map:=arena
(and YOLO from `ros2 launch yolo_detector pose_estimation.launch.py`). See CLAUDE.md "How to run".

  ros2 launch demo_mission mission.launch.py                       # typed commands: /mission/command
  ros2 launch demo_mission mission.launch.py asr:=true             # + asr_node: PC mic via pc_mic_client.py -> /mission/command
  ros2 launch demo_mission mission.launch.py skill_server:=false   # skill_server runs in its own terminal
  ros2 launch demo_mission mission.launch.py backends:="[gemini,ollama]" dry_run:=true

Args:
  asr (false)           start asr_node (HTTP :8765/transcribe for the PC mic client -> /mission/command)
  local_mic (false)     a mic is plugged into the ROBOT: /mission/start then listens via /asr/listen (needs asr:=true)
  skill_server (true)   start skill_server here (false: run it separately, e.g. for debugging)
  backends ([ollama,gemini])  planner backend order: local qwen2.5:3b first (user decision 2026-12-08: Gemini had
                        503s / timeouts; run start_ollama.sh --warm first), Gemini Flash second, then the command rules
  dry_run (false)       mission_manager prints skill calls instead of calling them
  skip_explore (false)  plan from the current world model (no goto/scan of the zones)
  quick_explore (true)  exploration = one picture per zone from ~30 cm back, read while driving on; a zone gets
                        its close scan when the plan first works there (false = dock + full scan at every zone)
  return_home (true)    goto home (the start pose) at the end of every mission, also a failed one
  table_height (0.165)  zone table height in m (measured 2026-12-04); 0 = items on the floor
  hole_precise (true)   place_on hole: camera-relative insertion into the box opening (false = old simple drop)
  grasp_fwd (-0.009), grasp_down (0.015)  grab point vs the calibrated spot, metres (too far forward -> negative grasp_fwd)
  wrist_sign (1.0), wrist_offset_deg (0.0)   real wrist vs the arm model: see scripts/wrist_test.py
"""
from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _saved_obstacle_mode():
    import os
    try:
        return 'false' if open(os.path.expanduser('~/panel_logs/obstacle_mode')).read().strip() == 'off' else 'true'
    except OSError:
        return 'true'


def generate_launch_description():
    args = [
        DeclareLaunchArgument('asr', default_value='false'),
        DeclareLaunchArgument('tts_persona', default_value='plain'),   # plain | yo | jamaican | pirate | sassy
        DeclareLaunchArgument('local_mic', default_value='false'),
        DeclareLaunchArgument('skill_server', default_value='true'),
        DeclareLaunchArgument('backends', default_value='[ollama,gemini]'),
        DeclareLaunchArgument('ollama_model', default_value='team5-planner'),  # fine-tuned (default since 2026-12-11); old: qwen2.5:3b with ollama_prompt_style:=full
        DeclareLaunchArgument('ollama_prompt_style', default_value='compact'),  # compact = for the fine-tuned model; full = stock models
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('skip_explore', default_value='false'),
        DeclareLaunchArgument('quick_explore', default_value='true'),
        DeclareLaunchArgument('return_home', default_value='true'),
        DeclareLaunchArgument('table_height', default_value='0.165'),
        DeclareLaunchArgument('hole_precise', default_value='true'),
        DeclareLaunchArgument('grasp_fwd', default_value='-0.009'),
        DeclareLaunchArgument('grasp_down', default_value='0.015'),
        DeclareLaunchArgument('wrist_sign', default_value='1.0'),
        DeclareLaunchArgument('wrist_offset_deg', default_value='0.0'),
        # obstacle_mode: true = careful version (line-up + crawl at narrow openings), false = fast version (Nav2 by
        # itself); the obstacle memory is on in both. Default = what the panel's switch last saved in ~/panel_logs/obstacle_mode (none: true)
        DeclareLaunchArgument('obstacle_mode', default_value=_saved_obstacle_mode()),
        DeclareLaunchArgument('j3_offset_deg', default_value='4.6'),     # elbow zero error, measured 2026-12-17 after the 4th tightening (was 2.6, 3.7)
        DeclareLaunchArgument('arm_calib', default_value='~/ros2_ws/src/demo_mission/config/arm_calib.yaml'),  # none = no map
    ]

    def node(exe, params=None, condition=None):
        return Node(package='demo_mission', executable=exe, name=exe, output='screen',
                    parameters=params or [], condition=condition, emulate_tty=True)

    return LaunchDescription(args + [
        node('skill_server', [{'table_height': ParameterValue(LC('table_height'), value_type=float),
                               'hole_precise': ParameterValue(LC('hole_precise'), value_type=bool),
                               'grasp_fwd': ParameterValue(LC('grasp_fwd'), value_type=float),
                               'grasp_down': ParameterValue(LC('grasp_down'), value_type=float),
                               'wrist_sign': ParameterValue(LC('wrist_sign'), value_type=float),
                               'wrist_offset_deg': ParameterValue(LC('wrist_offset_deg'), value_type=float),
                               'j3_offset_deg': ParameterValue(LC('j3_offset_deg'), value_type=float),
                               'obstacle_mode': ParameterValue(LC('obstacle_mode'), value_type=bool),
                               'arm_calib_file': ParameterValue(LC('arm_calib'), value_type=str)}],
             condition=IfCondition(LC('skill_server'))),
        node('world_model_node'),
        node('vlm_detector'),
        node('llm_planner', [{
            'backends': ParameterValue(LC('backends'), value_type=List[str]),
            'ollama_model': LC('ollama_model'),
            'ollama_prompt_style': LC('ollama_prompt_style'),   # compact = fine-tuned model
            'ollama_timeout': 90.0,
            'gemini_model': 'gemini-3.5-flash-lite',
            'gemini_fallback_models': ['gemini-3.5-flash', 'gemini-3.1-flash-lite'],
            'warmup': False,          # never preload ollama (2 GB RAM) while Nav2/YOLO run
            'max_retries': 2,
        }]),
        node('tts_node', [{'persona': LC('tts_persona')}]),
        node('asr_node', [{'backend': 'whisper_server', 'model': 'base.en', 'gemini_fallback': True}],
             condition=IfCondition(LC('asr'))),
        node('mission_manager', [{
            'skill_prefix': '/skill',
            'use_asr': ParameterValue(LC('local_mic'), value_type=bool),
            'dry_run': ParameterValue(LC('dry_run'), value_type=bool),
            'skip_explore': ParameterValue(LC('skip_explore'), value_type=bool),
            'return_home': ParameterValue(LC('return_home'), value_type=bool),
            'quick_explore': ParameterValue(LC('quick_explore'), value_type=bool),
            'speak_progress': True,
            'max_retries': 1,
            'plan_timeout': 240.0,
        }]),
    ])
