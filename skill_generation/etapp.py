"""
Generate skills for ETAPP personal assistant agent using score-based distillation.

Unlike ALFWorld which uses binary success/failure, ETAPP uses score-based
distillation:
  - HIGH-SCORING trajectories: normalised score > 0.85
  - LOW-SCORING trajectories: normalised score < 0.7
  - Trajectories with scores in between are excluded from distillation.

The normalised score is computed as:
  (Procedure + Personalization + Proactivity) / 15.0

Output format matches the SkillsOnlyMemory expected schema:
{
    "general_skills": [...],
    "task_specific_skills": { "<category>": [...] },
    "common_mistakes": [...]
}
"""

import json
import os
from typing import List, Dict, Any

from openai import OpenAI


HIGH_SCORE_THRESHOLD = 0.85
LOW_SCORE_THRESHOLD = 0.7

# ETAPP task categories derived from tool usage
ETAPP_TASK_CATEGORIES = [
    "calendar_management",
    "email_communication",
    "health_wellness",
    "music_entertainment",
    "navigation_travel",
    "shopping",
    "smart_home",
    "web_browsing",
    "multi_tool_complex",
]


class LLMClient:
    """LLM client for skill generation using the configured API."""

    def __init__(self, api_key=None, base_url=None, model=None, max_new_tokens=4096):
        self.api_key = api_key or os.getenv("LLM_API_KEY", "e07ffcdcd21e415cb215fef722ed7530")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://1688openai.alibaba-inc.com/v1")
        self.model = model or os.getenv("LLM_MODEL", "qwen3-max")
        self.max_new_tokens = max_new_tokens
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate_response(self, messages: list) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=0.7,
        )
        return response.choices[0].message.content


def load_memories(json_path: str) -> List[Dict]:
    """Load trajectory memory data with scores."""
    with open(json_path, "r") as fh:
        return json.load(fh)


def categorize_by_score(memories: List[Dict]) -> Dict[str, List[Dict]]:
    """Categorize trajectories by normalised score into high/low groups.

    High-scoring: normalised_score > 0.85
    Low-scoring:  normalised_score < 0.7
    """
    high_score = []
    low_score = []

    for mem in memories:
        score = mem.get("normalized_score", 0.0)
        if score > HIGH_SCORE_THRESHOLD:
            high_score.append(mem)
        elif score < LOW_SCORE_THRESHOLD:
            low_score.append(mem)

    return {"high_score": high_score, "low_score": low_score}


def categorize_by_task_category(memories: List[Dict]) -> Dict[str, Dict[str, List]]:
    """Categorize memories by task category and score tier."""
    # Tool-name to category mapping (from ETAPP/Inference/constant.py)
    tool_to_category = {
        "add_event_in_calendar": "calendar_management",
        "view_today_events_in_calendar": "calendar_management",
        "view_events_in_calendar_by_providing_time_range": "calendar_management",
        "delete_event_in_calendar": "calendar_management",
        "add_alarm": "calendar_management",
        "remove_alarm": "calendar_management",
        "view_today_alarms": "calendar_management",
        "send_email": "email_communication",
        "get_today_emails_until_now": "email_communication",
        "search_email_by_sender_and_receiver": "email_communication",
        "search_email_by_content": "email_communication",
        "delete_email": "email_communication",
        "get_current_health_and_mood_status": "health_wellness",
        "get_recent_health_and_mood_summary": "health_wellness",
        "get_user_recent_workout_records": "health_wellness",
        "play_music": "music_entertainment",
        "search_music_by_name": "music_entertainment",
        "get_music_list_in_favorites": "music_entertainment",
        "find_accommodations": "navigation_travel",
        "find_attractions": "navigation_travel",
        "find_restaurants": "navigation_travel",
        "find_flight": "navigation_travel",
        "add_product_to_cart": "shopping",
        "remove_product_from_cart": "shopping",
        "purchase_product_in_shopping_manager": "shopping",
        "search_products_in_shopping_manager": "shopping",
        "get_status_information_of_purchased_products": "shopping",
        "view_cart_in_shopping_manager": "shopping",
        "set_temperature_and_humidity_in_home": "smart_home",
        "get_home_temperature_and_humidity": "smart_home",
        "control_light_in_home": "smart_home",
        "get_lighting_status_in_home": "smart_home",
        "control_curtains_in_home": "smart_home",
        "control_bathtub_in_home": "smart_home",
        "boil_water_in_home": "smart_home",
        "search_news_by_category": "web_browsing",
        "search_heat_news": "web_browsing",
        "search_from_wikipedia": "web_browsing",
        "get_today_weather": "multi_tool_complex",
        "get_future_weather": "multi_tool_complex",
        "get_weather_for_current_hour": "multi_tool_complex",
    }

    categorized = {cat: {"high_score": [], "low_score": []} for cat in ETAPP_TASK_CATEGORIES}

    for mem in memories:
        score = mem.get("normalized_score", 0.0)
        tier = None
        if score > HIGH_SCORE_THRESHOLD:
            tier = "high_score"
        elif score < LOW_SCORE_THRESHOLD:
            tier = "low_score"
        else:
            continue

        # Determine category from tools used
        tools_used = mem.get("tools_used", [])
        assigned_categories = set()
        for tool_name in tools_used:
            category = tool_to_category.get(tool_name, "multi_tool_complex")
            assigned_categories.add(category)

        if len(assigned_categories) > 1:
            assigned_categories.add("multi_tool_complex")

        for category in assigned_categories:
            if category in categorized:
                categorized[category][tier].append(mem)

    return categorized


def extract_trajectory_patterns(memories: List[Dict], max_count: int = 8) -> str:
    """Extract key patterns from trajectory memories for the LLM prompt."""
    patterns = []
    for mem in memories[:max_count]:
        query = mem.get("query", "")
        score = mem.get("normalized_score", 0.0)
        tools_used = mem.get("tools_used", [])
        conversation = mem.get("conversation_history", [])

        # Extract assistant actions and tool results
        steps = []
        for msg in conversation:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "assistant":
                tool_calls = msg.get("tool_calls", [])
                step_info = {"action": content[:200]}
                if tool_calls:
                    step_info["tools_called"] = [tc.get("name", "") for tc in tool_calls]
                steps.append(step_info)
            elif role == "tool":
                steps.append({"tool_result": content[:150]})

        pattern = {
            "query": query,
            "score": round(score, 3),
            "tools_used": tools_used[:10],
            "steps": steps[:6],
        }
        patterns.append(pattern)

    return json.dumps(patterns, indent=2, ensure_ascii=False)


def generate_general_skills(client: LLMClient, score_groups: Dict[str, List]) -> List[Dict]:
    """Generate general skills from high-scoring and low-scoring trajectories."""
    high_patterns = extract_trajectory_patterns(score_groups["high_score"])
    low_patterns = extract_trajectory_patterns(score_groups["low_score"])

    prompt = f"""You are an expert at distilling agent behavior patterns into concise, actionable skills.

Analyze these HIGH-SCORING and LOW-SCORING trajectories from a personal AI assistant that helps users with daily tasks (calendar, email, shopping, smart home, health, music, navigation, web browsing).

HIGH-SCORING TRAJECTORIES (score > {HIGH_SCORE_THRESHOLD}):
{high_patterns}

LOW-SCORING TRAJECTORIES (score < {LOW_SCORE_THRESHOLD}):
{low_patterns}

Generate 8-12 GENERAL SKILLS that apply across ALL task types. These should be:
1. **Concise** - Each skill should be 1-2 sentences max
2. **Actionable** - Clear what to do, not vague principles
3. **Transferable** - Apply to calendar, email, shopping, smart home, health, music, navigation tasks
4. **Score-aware** - Derived from what distinguishes high-scoring from low-scoring behaviors

Format as JSON array:
[
    {{
        "skill_id": "gen_001",
        "title": "Short title (3-5 words)",
        "principle": "The core actionable insight in 1-2 sentences",
        "when_to_apply": "Specific trigger condition"
    }}
]

Focus on:
- Personalization strategies (using user preferences effectively)
- Proactive behavior (anticipating needs beyond explicit requests)
- Tool usage accuracy (correct parameters, appropriate tool selection)
- Response quality (comprehensive yet concise final answers)
- Error handling and recovery patterns

Return ONLY the JSON array, no other text."""

    response = client.generate_response([{"role": "user", "content": prompt}])

    try:
        json_start = response.find("[")
        json_end = response.rfind("]") + 1
        if json_start != -1 and json_end > json_start:
            return json.loads(response[json_start:json_end])
    except json.JSONDecodeError:
        pass

    return []


def generate_task_specific_skills(
    client: LLMClient,
    category: str,
    high_score_mems: List[Dict],
    low_score_mems: List[Dict],
) -> List[Dict]:
    """Generate task-specific skills for a particular ETAPP category."""
    if not high_score_mems and not low_score_mems:
        return []

    high_patterns = extract_trajectory_patterns(high_score_mems)
    low_patterns = extract_trajectory_patterns(low_score_mems) if low_score_mems else "[]"

    category_descriptions = {
        "calendar_management": "Managing calendar events, alarms, and scheduling",
        "email_communication": "Sending, searching, and managing emails",
        "health_wellness": "Checking health status, mood, and workout records",
        "music_entertainment": "Playing music, searching songs, managing favorites",
        "navigation_travel": "Finding accommodations, attractions, restaurants, flights",
        "shopping": "Searching products, managing cart, purchasing items",
        "smart_home": "Controlling lights, temperature, curtains, bathtub, kettle",
        "web_browsing": "Searching news, Wikipedia, hot topics",
        "multi_tool_complex": "Tasks requiring multiple tool categories",
    }

    prompt = f"""You are an expert at distilling agent behavior patterns into concise, actionable skills.

Task Category: {category.upper().replace('_', ' ')}
Description: {category_descriptions.get(category, '')}

HIGH-SCORING TRAJECTORIES (score > {HIGH_SCORE_THRESHOLD}):
{high_patterns}

LOW-SCORING TRAJECTORIES (score < {LOW_SCORE_THRESHOLD}):
{low_patterns}

Generate 4-6 CATEGORY-SPECIFIC SKILLS for {category} tasks. These should be:
1. **Concise** - 1-2 sentences max per skill
2. **Specific** - Apply specifically to {category} tasks
3. **Actionable** - Clear steps or decision rules
4. **Score-based** - Identify what makes high-scoring vs low-scoring behavior

Format as JSON array:
[
    {{
        "skill_id": "{category[:4]}_001",
        "title": "Short title (3-5 words)",
        "principle": "The core actionable insight",
        "when_to_apply": "Specific trigger condition"
    }}
]

Return ONLY the JSON array, no other text."""

    response = client.generate_response([{"role": "user", "content": prompt}])

    try:
        json_start = response.find("[")
        json_end = response.rfind("]") + 1
        if json_start != -1 and json_end > json_start:
            return json.loads(response[json_start:json_end])
    except json.JSONDecodeError:
        pass

    return []


def generate_common_mistakes(client: LLMClient, score_groups: Dict[str, List]) -> List[Dict]:
    """Generate common mistakes to avoid from low-scoring trajectories."""
    low_patterns = extract_trajectory_patterns(score_groups["low_score"], max_count=15)

    prompt = f"""You are an expert at analyzing agent failures and distilling them into avoidable mistakes.

Analyze these LOW-SCORING trajectories from a personal AI assistant (score < {LOW_SCORE_THRESHOLD}):

{low_patterns}

Generate 8-12 COMMON MISTAKES to avoid. Format as JSON array:
[
    {{
        "mistake_id": "err_001",
        "description": "What the mistake is (1 sentence)",
        "why_it_happens": "Why agents make this mistake (1 sentence)",
        "how_to_avoid": "Concrete actionable fix (1-2 sentences)"
    }}
]

Focus on:
- Ignoring user preferences when calling tools
- Missing proactive opportunities
- Incorrect tool parameters or unnecessary tool calls
- Incomplete or generic final answers
- Not considering user context (time, location, health status)

Return ONLY the JSON array, no other text."""

    response = client.generate_response([{"role": "user", "content": prompt}])

    try:
        json_start = response.find("[")
        json_end = response.rfind("]") + 1
        if json_start != -1 and json_end > json_start:
            return json.loads(response[json_start:json_end])
    except json.JSONDecodeError:
        pass

    return []


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate skills for ETAPP using score-based distillation")
    parser.add_argument(
        "--memory_json_path",
        default="memory_data/etapp/generated_memories_etapp.json",
        help="Path to trajectory memories with scores",
    )
    parser.add_argument(
        "--output_path",
        default="memory_data/etapp/etapp_skills.json",
        help="Output path for generated skills",
    )
    parser.add_argument("--api_key", default=None, help="LLM API key")
    parser.add_argument("--base_url", default=None, help="LLM base URL")
    parser.add_argument("--model", default=None, help="LLM model name")
    parser.add_argument(
        "--high_threshold",
        type=float,
        default=HIGH_SCORE_THRESHOLD,
        help="Threshold for high-scoring trajectories",
    )
    parser.add_argument(
        "--low_threshold",
        type=float,
        default=LOW_SCORE_THRESHOLD,
        help="Threshold for low-scoring trajectories",
    )
    args = parser.parse_args()

    global HIGH_SCORE_THRESHOLD, LOW_SCORE_THRESHOLD
    HIGH_SCORE_THRESHOLD = args.high_threshold
    LOW_SCORE_THRESHOLD = args.low_threshold

    client = LLMClient(api_key=args.api_key, base_url=args.base_url, model=args.model)

    print("Loading trajectory memories...")
    memories = load_memories(args.memory_json_path)
    print(f"Loaded {len(memories)} memories")

    print(f"\nCategorizing by score (high > {HIGH_SCORE_THRESHOLD}, low < {LOW_SCORE_THRESHOLD})...")
    score_groups = categorize_by_score(memories)
    print(f"  High-scoring: {len(score_groups['high_score'])}")
    print(f"  Low-scoring: {len(score_groups['low_score'])}")

    print("\nCategorizing by task category...")
    categorized = categorize_by_task_category(memories)
    for category, data in categorized.items():
        high_count = len(data["high_score"])
        low_count = len(data["low_score"])
        if high_count + low_count > 0:
            print(f"  {category}: {high_count} high, {low_count} low")

    print("\nGenerating general skills...")
    general_skills = generate_general_skills(client, score_groups)
    print(f"Generated {len(general_skills)} general skills")

    print("\nGenerating task-specific skills...")
    task_specific_skills = {}
    for category, data in categorized.items():
        if len(data["high_score"]) + len(data["low_score"]) > 0:
            print(f"  Generating skills for {category}...")
            skills = generate_task_specific_skills(
                client, category, data["high_score"], data["low_score"]
            )
            if skills:
                task_specific_skills[category] = skills
                print(f"    Generated {len(skills)} skills")

    print("\nGenerating common mistakes...")
    common_mistakes = generate_common_mistakes(client, score_groups)
    print(f"Generated {len(common_mistakes)} common mistakes")

    # Assemble output
    output = {
        "metadata": {
            "high_score_threshold": HIGH_SCORE_THRESHOLD,
            "low_score_threshold": LOW_SCORE_THRESHOLD,
            "total_memories": len(memories),
            "high_score_count": len(score_groups["high_score"]),
            "low_score_count": len(score_groups["low_score"]),
        },
        "general_skills": general_skills,
        "task_specific_skills": task_specific_skills,
        "common_mistakes": common_mistakes,
    }

    # Save
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print(f"\nSaved to {args.output_path}")
    print("\n=== Summary ===")
    print(f"General skills: {len(general_skills)}")
    print(f"Task-specific skills: {sum(len(s) for s in task_specific_skills.values())}")
    print(f"Common mistakes: {len(common_mistakes)}")

    # Print sample output
    print("\n=== Sample General Skills ===")
    for skill in general_skills[:3]:
        print(f"\n[{skill.get('skill_id', 'N/A')}] {skill.get('title', 'N/A')}")
        print(f"  {skill.get('principle', 'N/A')}")


if __name__ == "__main__":
    main()
