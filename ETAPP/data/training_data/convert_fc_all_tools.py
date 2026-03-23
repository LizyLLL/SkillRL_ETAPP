"""
Convert training_data_qwen_format_fc.json:
Replace the selective tools in each data item's system prompt with ALL 35 API tools
from ETAPP/toolkit/*/config.json, keeping the function calling format unchanged.

Output: training_data_qwen_format_fc_all_tools.json
"""

import json
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLKIT_DIR = os.path.join(SCRIPT_DIR, "../../toolkit")
INPUT_FILE = os.path.join(SCRIPT_DIR, "training_data_qwen_format_fc.json")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "training_data_qwen_format_fc_all_tools.json")

# Directories to skip when scanning toolkit folders
SKIP_DIRS = {"__pycache__", "Messaging_platform"}
SKIP_FILES = {"__init__.py", "tool_manager.py", "tool_list.json", "utils.py"}


def load_all_tools_from_configs():
    """
    Load all tool definitions from ETAPP/toolkit/*/config.json files.
    Returns a list of tool dicts in function calling format.
    """
    all_tools = []
    seen_names = set()

    toolkit_abs = os.path.abspath(TOOLKIT_DIR)
    for folder in sorted(os.listdir(toolkit_abs)):
        folder_path = os.path.join(toolkit_abs, folder)
        if not os.path.isdir(folder_path):
            continue
        if folder in SKIP_DIRS or folder.startswith("__"):
            continue

        config_path = os.path.join(folder_path, "config.json")
        if not os.path.exists(config_path):
            continue

        with open(config_path, "r", encoding="utf-8") as f:
            tools = json.load(f)

        for tool in tools:
            tool_name = tool["function"]["name"]
            if tool_name not in seen_names:
                seen_names.add(tool_name)
                all_tools.append(tool)

    return all_tools


def format_tools_for_system_prompt(tools):
    """
    Format tool definitions into the Qwen function calling system prompt format.
    Matches the original format: each tool as a one-line JSON inside <tools></tools>.
    """
    tool_lines = []
    for tool in tools:
        tool_lines.append(json.dumps(tool, ensure_ascii=False))
    return "\n".join(tool_lines)


def replace_tools_in_input(input_text, all_tools_text):
    """
    Replace the <tools>...</tools> section in the input's system prompt
    with the full set of all tools.
    """
    pattern = r"<tools>\n(.*?)\n</tools>"
    replacement = f"<tools>\n{all_tools_text}\n</tools>"
    new_input = re.sub(pattern, replacement, input_text, flags=re.DOTALL)
    return new_input


def main():
    # Step 1: Load all tool definitions
    all_tools = load_all_tools_from_configs()
    tool_names = [t["function"]["name"] for t in all_tools]
    print(f"Loaded {len(all_tools)} tools from config files:")
    for name in tool_names:
        print(f"  - {name}")

    # Step 2: Format tools text
    all_tools_text = format_tools_for_system_prompt(all_tools)

    # Step 3: Load original training data
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        training_data = json.load(f)
    print(f"\nLoaded {len(training_data)} training samples from input file.")

    # Step 4: Replace tools in each sample
    converted_count = 0
    for item in training_data:
        original_input = item["input"]
        if "<tools>" in original_input and "</tools>" in original_input:
            item["input"] = replace_tools_in_input(original_input, all_tools_text)
            converted_count += 1

    print(f"Converted {converted_count} / {len(training_data)} samples (rest had no <tools> section).")

    # Step 5: Save to output file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(training_data, f, ensure_ascii=False, indent=4)
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
