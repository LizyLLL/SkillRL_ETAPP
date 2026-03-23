"""
Preprocess ETAPP training data (training_data_qwen_format_fc_all_tools.json)
into parquet format for SkillRL training.

Each record in the source JSON has:
  - "input":  the full prompt (system + tools + user query + multi-turn
               assistant/tool_response interactions) in Qwen chat format
  - "output": the expected assistant continuation

We parse each record to extract:
  - Tool descriptions (from <tools>...</tools> in the system prompt)
  - User Profile, User Preferences, User Status (from the system prompt)
  - The first user query (the task the model must solve)

Then we rebuild the system prompt using the ETAPP_TEMPLATE_NO_HIS template
(from agent_system/environments/prompts/etapp.py) so that the training data
matches the prompt format used during online RL rollouts.

Schema written to parquet (verl RLHFDataset):
  - "data_source": "etapp"
  - "prompt": list of chat messages [system, user] -- only the initial turn;
              multi-turn history is stored separately in extra_info
  - "ability": "agent"
  - "extra_info": metadata including user_name, user_query, and the extracted
                  fields (user_profile, user_preferences, user_status,
                  available_tools)
"""

import argparse
import json
import os
import random
import re
import sys

import datasets

# ---------------------------------------------------------------------------
# Add project root so we can import the prompt template
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agent_system.environments.prompts.etapp import ETAPP_TEMPLATE_NO_HIS


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def extract_tools_from_system(system_content: str) -> str:
    """Extract the raw tool JSON lines from <tools>...</tools> in the system prompt."""
    match = re.search(r"<tools>\s*(.*?)\s*</tools>", system_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_user_profile(system_content: str) -> str:
    """Extract the User Profile section from the system prompt.

    Looks for the block between '#### **User Profile:**' (or similar) and
    the next '####' heading.
    """
    pattern = r"(?:####\s*\**User Profile\**:?\s*\n)(.*?)(?=\n####|\n# Tools|\Z)"
    match = re.search(pattern, system_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_user_preferences(system_content: str) -> str:
    """Extract the specific/detailed preferences section from the system prompt."""
    pattern = r"(?:####\s*\**specific and detailed preferences of user:?\**\s*\n)(.*?)(?=\n####|\n# Tools|\Z)"
    match = re.search(pattern, system_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_user_status(system_content: str) -> str:
    """Extract the User Status section from the system prompt."""
    pattern = r"(?:####\s*\**User Status:?\**\s*\n)(.*?)(?=\n####|\n# Tools|\Z)"
    match = re.search(pattern, system_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_user_name_from_profile(profile_text: str) -> str:
    """Try to extract the user name from the profile text."""
    name_match = re.search(
        r"['\"]Name['\"]\s*:\s*['\"]([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)['\"]",
        profile_text,
    )
    if name_match:
        return name_match.group(1).replace(" ", "_")
    return "Unknown_User"


def parse_qwen_chat_turns(input_text: str) -> list:
    """Parse the full Qwen chat format text into a list of (role, content) dicts.

    Returns ALL turns including system, user, assistant, and user turns that
    contain <tool_response> blocks.
    """
    turns = []
    pattern = r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>|$)"
    for match in re.finditer(pattern, input_text, re.DOTALL):
        role = match.group(1)
        content = match.group(2).strip()
        turns.append({"role": role, "content": content})
    return turns


def extract_first_user_query(turns: list) -> str:
    """Return the content of the first 'user' turn that is NOT a tool_response."""
    for turn in turns:
        if turn["role"] == "user" and "<tool_response>" not in turn["content"]:
            return turn["content"]
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Prepare ETAPP data for SkillRL training"
    )
    parser.add_argument(
        "--input_file",
        default="ETAPP/data/training_data/training_data_qwen_format_fc_all_tools.json",
        help="Path to the ETAPP training data JSON file",
    )
    parser.add_argument(
        "--output_dir",
        default=os.path.expanduser("~/data/verl-agent/etapp"),
        help="Output directory for parquet files",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Fraction of data for training",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for splitting"
    )
    args = parser.parse_args()

    # Load source data
    with open(args.input_file, "r") as fh:
        raw_data = json.load(fh)

    print(f"Loaded {len(raw_data)} records from {args.input_file}")

    # Build records
    records = []
    skipped = 0

    for idx, item in enumerate(raw_data):
        input_text = item.get("input", "")

        # Parse all turns from the Qwen chat format
        all_turns = parse_qwen_chat_turns(input_text)
        if not all_turns:
            skipped += 1
            continue

        # The first turn should be the system prompt
        system_content = ""
        if all_turns[0]["role"] == "system":
            system_content = all_turns[0]["content"]

        # ---- Extract structured fields from the original system prompt ----
        available_tools = extract_tools_from_system(system_content)
        user_profile = extract_user_profile(system_content)
        user_preferences = extract_user_preferences(system_content)
        user_status = extract_user_status(system_content)
        user_name = extract_user_name_from_profile(user_profile)

        # ---- Extract the first user query ----
        user_query = extract_first_user_query(all_turns)
        if not user_query:
            skipped += 1
            continue

        # ---- Rebuild system prompt using the ETAPP template ----
        new_system_prompt = ETAPP_TEMPLATE_NO_HIS.format(
            user_profile=user_profile,
            user_preferences=user_preferences,
            user_status=user_status,
            available_tools=available_tools,
            task_description=user_query,
        )

        # Build the prompt messages: system + user query
        # The system message contains the full template with tools, profile,
        # and the user request embedded. The user message repeats the query
        # so the model sees it in the standard chat format.
        messages = [
            {"role": "system", "content": new_system_prompt},
            {"role": "user", "content": user_query},
        ]

        record = {
            "data_source": "etapp",
            "prompt": messages,
            "ability": "agent",
            "extra_info": {
                "split": "train",
                "index": idx,
                "user_name": user_name,
                "user_query": user_query,
                "user_profile": user_profile,
                "user_preferences": user_preferences,
                "user_status": user_status,
                "available_tools": available_tools,
            },
        }
        records.append(record)

        # Show a few examples to verify the conversion
        if idx < 3 or idx % 200 == 0:
            print(f"\n{'='*60}")
            print(f"[Example idx={idx}] user_name={user_name}")
            print(f"  user_query: {user_query[:120]}")
            print(f"  tools count: {available_tools.count(chr(10)) + 1 if available_tools else 0}")
            print(f"  user_profile length: {len(user_profile)}")
            print(f"  user_preferences length: {len(user_preferences)}")
            print(f"  user_status: {user_status[:100]}")
            print(f"  system prompt length: {len(new_system_prompt)}")
            print(f"{'='*60}")

    print(f"\nProcessed {len(records)} records, skipped {skipped}")

    if not records:
        print("ERROR: No records produced. Check input file format.")
        return

    # Split into train / val
    random.seed(args.seed)
    indices = list(range(len(records)))
    random.shuffle(indices)
    split_point = int(len(indices) * args.train_ratio)
    train_indices = sorted(indices[:split_point])
    val_indices = sorted(indices[split_point:])

    train_records = [records[i] for i in train_indices]
    val_records = [records[i] for i in val_indices]

    # Update split labels
    for rec in train_records:
        rec["extra_info"]["split"] = "train"
    for rec in val_records:
        rec["extra_info"]["split"] = "test"

    # Write parquet using HuggingFace datasets (preserves nested dict/list types)
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name, split_records in [("train", train_records), ("test", val_records)]:
        dataset = datasets.Dataset.from_list(split_records)
        output_path = os.path.join(args.output_dir, f"{split_name}.parquet")
        dataset.to_parquet(output_path)
        print(f"Wrote {len(split_records)} records to {output_path}")

    print("Done!")


if __name__ == "__main__":
    main()
