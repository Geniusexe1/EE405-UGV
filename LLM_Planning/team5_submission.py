import os
import sys
import re
import time

from google import genai
from google.genai import types

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

sys.path.append('/home/ubuntu/ros2_ws/src/manipulation_experiment')
from run_action_group import ActionGroupExecution

API_KEY = os.environ['API_KEY']
client = genai.Client(api_key=API_KEY)

# Action groups (.d6a files in /home/ubuntu/software/arm_pc/ActionGroups) the LLM may use
PHASE_1_ACTIONS = ['look_left', 'look_center', 'look_right']
# The center cube already sits in front of the robot, so only the left and right cubes are moved,
# one to each of the two place spots in front of the robot.
PHASE_2_ACTIONS = ['pick_left', 'pick_right', 'place_center', 'place_center1', 'init']
MAX_PLAN_ATTEMPTS = 3


def get_image_bytes(node):
    image_bytes = None

    def callback(msg):
        nonlocal image_bytes
        image_bytes = bytes(msg.data)

    sub = node.create_subscription(CompressedImage, '/depth_cam/rgb/image_raw/compressed', callback, 1)
    while image_bytes is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    return image_bytes


def get_action_from_gemini(image_bytes, prompt):
    contents = [prompt]
    if image_bytes is not None:
        image = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')
        contents = [image, prompt]

    response = client.models.generate_content(
        model='gemini-3.5-flash-lite',
        contents=contents
    )

    return response.text


def parse_action_list(output, allowed_actions):
    """Turn LLM text like "'Look right', 'Look center'" into ['look_right', 'look_center'].

    Splits on commas / newlines, strips quotes and brackets, normalises case and spaces,
    and keeps only names that exist in allowed_actions (in the order given by the LLM).
    """
    action_list = []
    for token in re.split(r'[,\n]+', output):
        name = token.strip().strip('\'"`[]()*.- ').lower()
        name = re.sub(r'[\s\-]+', '_', name)
        if name in allowed_actions:
            action_list.append(name)
    return action_list


def validate_plan(action_list):
    """Check a Phase 2 plan before it reaches the arm. Returns an error message, or None if valid."""
    if not action_list:
        return "The plan is empty or contains no available actions."

    holding = None
    picked, used_spots = set(), set()
    for i, action in enumerate(action_list):
        if action.startswith('pick_'):
            if holding is not None:
                return f"Step {i + 1} '{action}': the gripper is still holding the cube from '{holding}'. Place it first."
            if action in picked:
                return f"Step {i + 1} '{action}': that cube was already picked."
            holding = action
            picked.add(action)
        elif action.startswith('place_'):
            if holding is None:
                return f"Step {i + 1} '{action}': the gripper is empty, there is nothing to place."
            if action in used_spots:
                return f"Step {i + 1} '{action}': a cube was already placed on this spot."
            holding = None
            used_spots.add(action)

    if holding is not None:
        return f"The plan ends while still holding the cube from '{holding}'."
    return None


def extract_output(response):
    if '[Output]' in response:
        return response.split('[Output]')[1]
    return response


def main():
    rclpy.init()
    node = ActionGroupExecution("action_group_execution")

    # Phase 1: scan the environment
    environment_description = "Environment Description: There is a mobile robot equipped with a robotic arm and a gripper. Three colored cubes are positioned to the left, center, and right of the robot."

    # DO NOT CHANGE THIS !!!!
    task_goal = "Task Goal: Pick up and place all the cubes in front of the robot."
    output_prompt = (
        "Output: Before acting, the robot must first observe the scene to find out exactly where the cubes are "
        "and what color each one is. Make an action plan for observing the scene.\n"
        "Available actions are:\n"
        "- look_left: point the camera at the area to the left of the robot\n"
        "- look_center: point the camera at the area in front of the robot\n"
        "- look_right: point the camera at the area to the right of the robot\n"
        "Use only the available actions. Briefly explain your reasoning, then write a line "
        "starting with [Output] followed by the action names separated by commas, "
        "e.g. [Output] look_right, look_center, look_left"
    )
    prompt = environment_description + '\n' + task_goal + '\n' + output_prompt

    print("[Get Action] Asking Gemini...")
    response = get_action_from_gemini(get_image_bytes(node), prompt)
    print(response)

    output = extract_output(response)

    action_list = parse_action_list(output, PHASE_1_ACTIONS)
    if not action_list:
        print("[Warning] Could not parse a scan plan, falling back to looking left, center, right.")
        action_list = list(PHASE_1_ACTIONS)
    print(f"[Phase 1] Action list: {action_list}")

    analysis_response = "Environment analysis: "

    for action_name in action_list:
        node.execute_action_group(action_name)
        node.get_logger().info(f"Action group '{action_name}' execution finished.")
        time.sleep(1.0)
        # print(f"[Debug] Execute action group: {action_name}")

        direction = action_name.replace('look_', '')
        output_prompt = (
            f"Output: The robot just executed '{action_name}', so the image shows the {direction} area of the robot. "
            "Describe only what is relevant for the task: is there a cube in this area? If so, what color is it? "
            "Answer in one or two short sentences, "
            f"starting with '{direction}:'."
        )
        prompt = environment_description + '\n' + task_goal + '\n' + output_prompt

        print("[Environment Analysis] Asking Gemini...")
        response = get_action_from_gemini(get_image_bytes(node), prompt)
        print(response)
        analysis_response += response.strip() + '\n'

    # Phase 2: execute the actions
    output_prompt = (
        "Output: Using the environment analysis above, make the action plan to achieve the task goal.\n"
        "Available actions are:\n"
        "- pick_left: grasp and lift the cube on the left of the robot\n"
        "- pick_right: grasp and lift the cube on the right of the robot\n"
        "- place_center: put the held cube down in front of the robot (spot A)\n"
        "- place_center1: put the held cube down in front of the robot, slightly to the right of spot A (spot B)\n"
        "- init: move the arm back to its initial pose\n"
        "Rules: the cube in the center is already in front of the robot, so it must not be moved. "
        "Only the left and right cubes need to be moved in front of the robot. "
        "The gripper can hold only one cube at a time, so every pick must be followed by a place "
        "before the next pick. Only pick from areas where the analysis says there is a cube. "
        "Each place spot can hold only one cube, so never use the same place action twice. End with init.\n"
        "Use only the available actions. Briefly explain your reasoning, then write a line "
        "starting with [Output] followed by the action names separated by commas, "
        "e.g. [Output] pick_left, place_center, init"
    )
    prompt = environment_description + '\n' + task_goal + '\n' + analysis_response + '\n' + output_prompt

    action_list = []
    retry_note = ''
    for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
        print(f"[Execute Actions] Asking Gemini... (attempt {attempt}/{MAX_PLAN_ATTEMPTS})")
        response = get_action_from_gemini(None, prompt + retry_note)  # text only: the plan is based on the analysis
        print(response)

        output = extract_output(response)

        action_list = parse_action_list(output, PHASE_2_ACTIONS)
        error = validate_plan(action_list)
        if error is None:
            break
        print(f"[Phase 2] Rejected plan {action_list}: {error}")
        retry_note = (f"\nYour previous plan was: {', '.join(action_list) or '(none)'}\n"
                      f"It is invalid because: {error}\nMake a corrected plan.")
    else:
        print("[Phase 2] No valid plan after retries. Not moving the arm.")
        action_list = []

    if action_list and action_list[-1] != 'init':
        action_list.append('init')
    print(f"[Phase 2] Action list: {action_list}")

    for action_name in action_list:
        node.execute_action_group(action_name)
        node.get_logger().info(f"Action '{action_name}' execution finished.")
        time.sleep(1.0)
        # print(f"[Debug] Execute action group: {action_name}")

    node.destroy_node()
    rclpy.shutdown()


if __name__=='__main__':
    main()
