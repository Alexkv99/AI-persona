#!/usr/bin/env python3
"""
AI Persona Pipeline — Content Calendar Generator

Generates weekly/monthly content plans with scene suggestions, outfit ideas,
captions, hashtags, and posting schedules. Outputs Markdown, CSV, and JSON.

Usage:
    python scripts/content_planner.py --weeks 4 --output ./plans/
    python scripts/content_planner.py --weeks 1 --output ./plans/ --theme lifestyle
"""

import argparse
import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

# ──────────────────────────────────────────────
# Content Configuration
# ──────────────────────────────────────────────

CATEGORIES = {
    "lifestyle": {
        "scenes": [
            "Morning coffee at home",
            "Brunch at a sunny cafe",
            "Window shopping downtown",
            "Sunset walk in the park",
            "Reading in a cozy nook",
            "Farmer's market visit",
        ],
        "outfits": [
            "casual sundress",
            "jeans and crop top",
            "oversized sweater and leggings",
            "midi skirt and blouse",
            "linen pants and tank top",
        ],
        "moods": ["relaxed", "joyful", "thoughtful", "carefree"],
        "hashtags": ["#lifestyle", "#dailylife", "#aesthetic", "#vibes", "#livingmybestlife"],
    },
    "fashion": {
        "scenes": [
            "Street style photoshoot",
            "Boutique fitting room",
            "Rooftop fashion editorial",
            "Autumn leaves backdrop",
            "Urban graffiti wall",
            "Minimalist studio shoot",
        ],
        "outfits": [
            "leather jacket and boots",
            "elegant evening gown",
            "monochrome power suit",
            "boho maxi dress",
            "streetwear hoodie and sneakers",
        ],
        "moods": ["confident", "edgy", "elegant", "playful"],
        "hashtags": ["#fashion", "#ootd", "#styleinspo", "#fashionista", "#lookoftheday"],
    },
    "fitness": {
        "scenes": [
            "Gym workout session",
            "Outdoor yoga at sunrise",
            "Running in the park",
            "Post-workout smoothie",
            "Home workout routine",
            "Hiking trail adventure",
        ],
        "outfits": [
            "sports bra and leggings",
            "running shorts and tank top",
            "yoga outfit",
            "athleisure matching set",
            "compression wear",
        ],
        "moods": ["energetic", "strong", "determined", "refreshed"],
        "hashtags": ["#fitness", "#workout", "#gymlife", "#fitspo", "#healthylifestyle"],
    },
    "travel": {
        "scenes": [
            "Beach paradise getaway",
            "European old town cobblestone streets",
            "Mountain viewpoint panorama",
            "Tropical pool resort",
            "Desert landscape adventure",
            "Lakeside cabin retreat",
        ],
        "outfits": [
            "white sundress and sun hat",
            "bikini and sarong",
            "hiking gear and backpack",
            "flowy travel dress",
            "comfortable travel outfit",
        ],
        "moods": ["adventurous", "peaceful", "excited", "wanderlust"],
        "hashtags": ["#travel", "#wanderlust", "#explore", "#travelgram", "#vacation"],
    },
    "cozy_home": {
        "scenes": [
            "Cozy evening with candles",
            "Baking in the kitchen",
            "Movie night on the couch",
            "Morning routine self-care",
            "Journaling by the window",
            "Rainy day indoors",
        ],
        "outfits": [
            "oversized hoodie and shorts",
            "silk pajama set",
            "cozy knit sweater",
            "fluffy robe and slippers",
            "comfy loungewear set",
        ],
        "moods": ["cozy", "warm", "peaceful", "content"],
        "hashtags": ["#cozy", "#homebody", "#selfcare", "#hygge", "#comfyvibes"],
    },
}

# Posting schedule (best times vary by platform)
POSTING_TIMES = {
    0: "09:00",  # Monday
    1: "12:00",  # Tuesday
    2: "18:00",  # Wednesday
    3: "09:00",  # Thursday
    4: "17:00",  # Friday
    5: "11:00",  # Saturday
    6: "10:00",  # Sunday
}

CAPTION_TEMPLATES = [
    "Living my best {mood} life {emoji}",
    "This {mood} vibe hits different {emoji}",
    "{scene} kind of day {emoji}",
    "Feeling {mood} in my {outfit} {emoji}",
    "Can't get enough of this {emoji}",
    "New day, new {scene} adventures {emoji}",
    "That {mood} feeling when {scene} {emoji}",
]

EMOJI_MAP = {
    "relaxed": "☀️", "joyful": "✨", "thoughtful": "🤍", "carefree": "🌸",
    "confident": "💫", "edgy": "🖤", "elegant": "🥂", "playful": "🎀",
    "energetic": "💪", "strong": "🔥", "determined": "⚡", "refreshed": "🌿",
    "adventurous": "🌍", "peaceful": "🕊️", "excited": "🎉", "wanderlust": "✈️",
    "cozy": "🧸", "warm": "🕯️", "content": "☕",
}


def generate_caption(scene: str, outfit: str, mood: str) -> list:
    """Generate 3 caption options for a post."""
    emoji = EMOJI_MAP.get(mood, "✨")
    captions = []
    templates = random.sample(CAPTION_TEMPLATES, min(3, len(CAPTION_TEMPLATES)))
    for template in templates:
        caption = template.format(
            mood=mood, scene=scene.lower(), outfit=outfit.lower(), emoji=emoji
        )
        captions.append(caption)
    return captions


def generate_week(start_date: datetime, used_categories: list) -> list:
    """Generate a 7-day content plan."""
    # Rotate through categories to ensure variety
    available = list(CATEGORIES.keys())
    random.shuffle(available)

    # Track what we've used to avoid repetition
    week_plan = []

    for day_offset in range(7):
        current_date = start_date + timedelta(days=day_offset)
        day_name = current_date.strftime("%A")

        # Pick a category that hasn't been used recently
        cat_name = available[day_offset % len(available)]
        while cat_name in used_categories[-2:] and len(available) > 2:
            available.append(available.pop(0))
            cat_name = available[day_offset % len(available)]

        category = CATEGORIES[cat_name]
        scene = random.choice(category["scenes"])
        outfit = random.choice(category["outfits"])
        mood = random.choice(category["moods"])
        hashtags = " ".join(random.sample(category["hashtags"], min(3, len(category["hashtags"]))))
        hashtags += " #aiart #digitalcreator #contentcreator"
        captions = generate_caption(scene, outfit, mood)
        posting_time = POSTING_TIMES.get(current_date.weekday(), "12:00")

        day_plan = {
            "date": current_date.strftime("%Y-%m-%d"),
            "day": day_name,
            "category": cat_name,
            "scene": scene,
            "outfit": outfit,
            "mood": mood,
            "captions": captions,
            "hashtags": hashtags,
            "posting_time": posting_time,
        }
        week_plan.append(day_plan)
        used_categories.append(cat_name)

    return week_plan


def output_markdown(plan: list, output_path: Path):
    """Write plan as Markdown."""
    lines = ["# Content Calendar\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    current_week = None
    for day in plan:
        date = datetime.strptime(day["date"], "%Y-%m-%d")
        week_num = date.isocalendar()[1]

        if week_num != current_week:
            current_week = week_num
            lines.append(f"\n## Week {week_num}\n")

        lines.append(f"### {day['day']} — {day['date']}")
        lines.append(f"- **Category:** {day['category']}")
        lines.append(f"- **Scene:** {day['scene']}")
        lines.append(f"- **Outfit:** {day['outfit']}")
        lines.append(f"- **Mood:** {day['mood']}")
        lines.append(f"- **Post at:** {day['posting_time']}")
        lines.append(f"- **Captions:**")
        for i, cap in enumerate(day["captions"], 1):
            lines.append(f"  {i}. {cap}")
        lines.append(f"- **Hashtags:** {day['hashtags']}")
        lines.append("")

    output_path.write_text("\n".join(lines))
    console.print(f"[green]Markdown: {output_path}[/green]")


def output_csv(plan: list, output_path: Path):
    """Write plan as CSV."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Date", "Day", "Category", "Scene", "Outfit",
            "Mood", "Caption 1", "Caption 2", "Caption 3",
            "Hashtags", "Posting Time"
        ])
        for day in plan:
            captions = day["captions"] + [""] * (3 - len(day["captions"]))
            writer.writerow([
                day["date"], day["day"], day["category"],
                day["scene"], day["outfit"], day["mood"],
                captions[0], captions[1], captions[2],
                day["hashtags"], day["posting_time"],
            ])
    console.print(f"[green]CSV: {output_path}[/green]")


def output_json(plan: list, output_path: Path):
    """Write plan as JSON."""
    with open(output_path, "w") as f:
        json.dump({
            "generated": datetime.now().isoformat(),
            "total_days": len(plan),
            "plan": plan,
        }, f, indent=2)
    console.print(f"[green]JSON: {output_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Content calendar generator")
    parser.add_argument("--weeks", type=int, default=4, help="Number of weeks to plan")
    parser.add_argument("--output", type=str, default="./plans/", help="Output directory")
    parser.add_argument("--start-date", type=str, default=None,
                        help="Start date (YYYY-MM-DD). Default: next Monday.")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine start date (next Monday if not specified)
    if args.start_date:
        start = datetime.strptime(args.start_date, "%Y-%m-%d")
    else:
        today = datetime.now()
        days_until_monday = (7 - today.weekday()) % 7
        if days_until_monday == 0:
            days_until_monday = 7
        start = today + timedelta(days=days_until_monday)

    console.print(f"\nGenerating {args.weeks}-week content plan starting {start.strftime('%Y-%m-%d')}...")

    # Generate plan
    full_plan = []
    used_categories = []
    for week in range(args.weeks):
        week_start = start + timedelta(weeks=week)
        week_plan = generate_week(week_start, used_categories)
        full_plan.extend(week_plan)

    # Category distribution report
    cat_counts = {}
    for day in full_plan:
        cat_counts[day["category"]] = cat_counts.get(day["category"], 0) + 1

    table = Table(title="Category Distribution")
    table.add_column("Category")
    table.add_column("Days", justify="center")
    table.add_column("Percentage", justify="center")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        pct = count / len(full_plan) * 100
        table.add_row(cat, str(count), f"{pct:.0f}%")
    console.print(table)

    # Output
    timestamp = datetime.now().strftime("%Y%m%d")
    output_markdown(full_plan, output_dir / f"calendar_{timestamp}.md")
    output_csv(full_plan, output_dir / f"calendar_{timestamp}.csv")
    output_json(full_plan, output_dir / f"calendar_{timestamp}.json")

    console.print(f"\n[bold green]Content plan generated! {len(full_plan)} days of content.[/bold green]")


if __name__ == "__main__":
    main()
